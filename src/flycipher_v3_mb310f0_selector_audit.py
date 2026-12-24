#!/usr/bin/env python3
"""
MB-3.10F.0 — Non-oracle Support Selector Audit

Selection functions receive ciphertext and episode ID only.
Plaintext labels are used only AFTER selection, for evaluation.

Strategies:
A: Prefix 5%
B: Five distributed windows
F1: Ten distributed windows
F2: Deterministic stratified positions
ORACLE: Sentence-interior windows, diagnostic reference only

No training, no model optimisation, no dataset modification.
Episode-level multiprocessing; default 4 workers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

BLIND_STRATEGIES = (
    "A_prefix_05",
    "B_five_windows",
    "F1_ten_windows",
    "F2_stratified_positions",
)

ORACLE_NAME = "ORACLE_sentence_interior"

SENTENCE_END_RE = re.compile(r'[.!?](?:["\')\]]*)?(?=\s|$)')


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sentence_spans(text):
    spans = []
    start = 0

    for match in SENTENCE_END_RE.finditer(text):
        end = match.end()
        if end > start:
            spans.append((start, end))
            start = end

    if start < len(text):
        spans.append((start, len(text)))

    return spans or ([(0, len(text))] if text else [])


def allocate_sizes(budget, count):
    count = min(count, budget)
    base, remainder = divmod(budget, count)
    return [base + (i < remainder) for i in range(count)]


def disjoint_windows(length, budget, count, centres=None):
    if budget <= 0:
        return set()

    count = min(count, budget)
    sizes = allocate_sizes(budget, count)

    if centres is None:
        centres = [
            int((i + 0.5) * length / count)
            for i in range(count)
        ]

    selected = set()

    for size, desired in zip(sizes, centres):
        starts = range(max(1, length - size + 1))
        candidates = sorted(
            starts,
            key=lambda s: (abs(s + size // 2 - desired), s)
        )

        chosen = None
        for start in candidates:
            candidate = set(range(start, start + size))
            if not candidate.intersection(selected):
                chosen = candidate
                break

        if chosen is None:
            raise RuntimeError("Could not construct disjoint windows")

        selected.update(chosen)

    if len(selected) != budget:
        raise RuntimeError("Incorrect window budget")

    return selected


# All blind selectors below receive ciphertext, never plaintext.
def select_prefix(ciphertext, episode_id, budget):
    return set(range(budget))


def select_five_windows(ciphertext, episode_id, budget):
    return disjoint_windows(len(ciphertext), budget, 5)


def select_ten_windows(ciphertext, episode_id, budget):
    return disjoint_windows(len(ciphertext), budget, 10)


def select_stratified(ciphertext, episode_id, budget):
    """
    Select one position from each equal-sized region.

    The within-region offset is reproducible from the episode ID.
    No character values are inspected.
    """
    n = len(ciphertext)
    if budget <= 0:
        return set()

    seed = hashlib.sha256(episode_id.encode("utf-8")).digest()
    selected = set()

    for i in range(budget):
        left = (i * n) // budget
        right = ((i + 1) * n) // budget

        if right <= left:
            raise RuntimeError("Empty stratification bin")

        digest_index = i % len(seed)
        offset = seed[digest_index] % (right - left)
        selected.add(left + offset)

    if len(selected) != budget:
        raise RuntimeError("Stratified selector produced duplicate positions")

    return selected


def oracle_sentence_interior(plaintext, budget):
    """
    Oracle reference only. Uses plaintext sentence boundaries.
    Never passed to a blind selector.
    """
    spans = sentence_spans(plaintext)
    if not spans:
        return disjoint_windows(len(plaintext), budget, 5)

    count = min(5, len(spans))
    indices = [
        min(len(spans) - 1, int((i + 0.5) * len(spans) / count))
        for i in range(count)
    ]

    centres = [
        (spans[i][0] + spans[i][1]) // 2
        for i in indices
    ]

    return disjoint_windows(
        len(plaintext), budget, count, centres
    )


def mapping_coverage(plain, cipher, selected):
    support_cipher = [cipher[i] for i in sorted(selected)]
    support_plain = [plain[i] for i in sorted(selected)]

    mapping = {}
    reverse = {}

    for c, p in zip(support_cipher, support_plain):
        if c in mapping and mapping[c] != p:
            raise RuntimeError("Cipher mapping conflict")
        if p in reverse and reverse[p] != c:
            raise RuntimeError("Non-bijective mapping")

        mapping[c] = p
        reverse[p] = c

    query_positions = [
        i for i in range(len(cipher)) if i not in selected
    ]
    query_cipher = [cipher[i] for i in query_positions]

    query_symbols = set(query_cipher)
    known_symbols = query_symbols.intersection(mapping)
    known_chars = sum(ch in mapping for ch in query_cipher)

    return {
        "unique_support_symbols": len(mapping),
        "query_unique_symbols": len(query_symbols),
        "known_query_symbols": len(known_symbols),
        "query_character_coverage": (
            known_chars / len(query_cipher) if query_cipher else 1.0
        ),
        "query_mapping_coverage": (
            len(known_symbols) / len(query_symbols)
            if query_symbols else 1.0
        ),
        "exact_possible_from_support": len(known_symbols) == len(query_symbols),
    }


def punctuation_coverage(plaintext, selected):
    support = "".join(plaintext[i] for i in sorted(selected))
    return {
        "period": "." in support,
        "comma": "," in support,
        "newline": "\n" in support,
        "semicolon": ";" in support,
        "colon": ":" in support,
    }


def overlap_metrics(selected, oracle):
    intersection = len(selected & oracle)
    precision = intersection / len(selected) if selected else 0.0
    recall = intersection / len(oracle) if oracle else 0.0
    union = len(selected | oracle)
    jaccard = intersection / union if union else 1.0

    return {
        "overlap_positions": intersection,
        "precision_vs_oracle": precision,
        "recall_vs_oracle": recall,
        "jaccard_vs_oracle": jaccard,
    }


def evaluate_episode(task):
    episode, label, support_fraction = task

    episode_id = episode["episode_id"]
    plaintext = episode["support_plaintext"] + label["query_plaintext"]
    ciphertext = (
        episode["support_ciphertext"] + episode["query_ciphertext"]
    )

    if len(plaintext) != len(ciphertext):
        raise ValueError(f"{episode_id}: text length mismatch")

    n = len(ciphertext)
    budget = max(1, round(n * support_fraction))
    budget = min(budget, n - 1) if n > 1 else n

    # Blind selection receives ciphertext and episode ID only.
    selectors = {
        "A_prefix_05": select_prefix,
        "B_five_windows": select_five_windows,
        "F1_ten_windows": select_ten_windows,
        "F2_stratified_positions": select_stratified,
    }

    blind_results = {}
    blind_positions = {}

    for name, selector in selectors.items():
        positions = selector(ciphertext, episode_id, budget)

        if len(positions) != budget:
            raise RuntimeError(f"{episode_id}/{name}: budget mismatch")

        blind_positions[name] = positions

        blind_results[name] = {
            **mapping_coverage(plaintext, ciphertext, positions),
            **punctuation_coverage(plaintext, positions),
            **overlap_metrics(
                positions,
                oracle_sentence_interior(plaintext, budget)
            ),
        }

    oracle_positions = oracle_sentence_interior(plaintext, budget)

    oracle_result = {
        **mapping_coverage(plaintext, ciphertext, oracle_positions),
        **punctuation_coverage(plaintext, oracle_positions),
    }

    return {
        "episode_id": episode_id,
        "split": episode["split"],
        "passage_length": n,
        "support_budget": budget,
        "blind_strategies": blind_results,
        "oracle": oracle_result,
        "oracle_positions": sorted(oracle_positions),
        "blind_positions": {
            k: sorted(v) for k, v in blind_positions.items()
        },
    }


def summarise(results):
    summary = {}

    splits = sorted({r["split"] for r in results})

    for split in splits:
        episodes = [r for r in results if r["split"] == split]
        summary[split] = {}

        for strategy in BLIND_STRATEGIES:
            rows = [e["blind_strategies"][strategy] for e in episodes]
            count = len(rows)

            def mean(key):
                return (
                    sum(row[key] for row in rows) / count
                    if count else 0.0
                )

            summary[split][strategy] = {
                "episodes": count,
                "mean_unique_support_symbols": mean(
                    "unique_support_symbols"
                ),
                "mean_query_character_coverage": mean(
                    "query_character_coverage"
                ),
                "mean_query_mapping_coverage": mean(
                    "query_mapping_coverage"
                ),
                "mean_oracle_jaccard": mean("jaccard_vs_oracle"),
                "mean_oracle_precision": mean("precision_vs_oracle"),
                "mean_oracle_recall": mean("recall_vs_oracle"),
                "period_episodes": sum(r["period"] for r in rows),
                "newline_episodes": sum(r["newline"] for r in rows),
                "exact_possible_episodes": sum(
                    r["exact_possible_from_support"] for r in rows
                ),
            }

        oracle_rows = [e["oracle"] for e in episodes]
        summary[split][ORACLE_NAME] = {
            "episodes": len(oracle_rows),
            "mean_unique_support_symbols": (
                sum(r["unique_support_symbols"] for r in oracle_rows)
                / len(oracle_rows)
            ),
            "mean_query_character_coverage": (
                sum(r["query_character_coverage"] for r in oracle_rows)
                / len(oracle_rows)
            ),
            "mean_query_mapping_coverage": (
                sum(r["query_mapping_coverage"] for r in oracle_rows)
                / len(oracle_rows)
            ),
            "period_episodes": sum(r["period"] for r in oracle_rows),
            "newline_episodes": sum(r["newline"] for r in oracle_rows),
        }

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes",
        default=str(DATA / "episodes.jsonl")
    )
    parser.add_argument(
        "--labels",
        default=str(DATA / "query_labels.jsonl")
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--support-fraction", type=float, default=0.05)
    parser.add_argument(
        "--output",
        default=str(DATA / "mb310f0_selector_audit_results.json")
    )
    args = parser.parse_args()

    if not 0 < args.support_fraction < 1:
        raise ValueError("Support fraction must be between 0 and 1")

    episodes = read_jsonl(args.episodes)
    labels = read_jsonl(args.labels)
    label_map = {x["episode_id"]: x for x in labels}

    tasks = []
    for episode in episodes:
        eid = episode["episode_id"]
        if eid not in label_map:
            raise ValueError(f"Missing query label: {eid}")
        tasks.append((episode, label_map[eid], args.support_fraction))

    print("=" * 100)
    print("MB-3.10F.0 — NON-ORACLE SUPPORT SELECTOR AUDIT")
    print("=" * 100)
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Support fraction: {args.support_fraction:.1%}")
    print("Blind selection inputs: ciphertext length and episode ID only")
    print("Plaintext labels: evaluation only")
    print("Training/model optimisation/dataset modification: NONE")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate_episode, tasks))

    summary = summarise(results)

    output = {
        "experiment": "MB-3.10F.0",
        "support_fraction": args.support_fraction,
        "blind_selection_uses_plaintext": False,
        "labels_used_for_selection": False,
        "training_performed": False,
        "model_optimisation_performed": False,
        "strategies": list(BLIND_STRATEGIES),
        "oracle_reference": ORACLE_NAME,
        "summary": summary,
        "episodes": results,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=True)

    for split, strategies in summary.items():
        print(f"\n{split.upper()}")
        print("-" * 100)
        print(
            f"{'Strategy':30s} {'Unique':>8s} {'CharCov':>9s} "
            f"{'MapCov':>9s} {'Jaccard':>9s} "
            f"{'Period':>8s} {'Newline':>8s}"
        )

        for strategy in BLIND_STRATEGIES + (ORACLE_NAME,):
            row = strategies[strategy]
            jaccard = row.get("mean_oracle_jaccard", float("nan"))

            print(
                f"{strategy:30s} "
                f"{row['mean_unique_support_symbols']:8.2f} "
                f"{100*row['mean_query_character_coverage']:8.2f}% "
                f"{100*row['mean_query_mapping_coverage']:8.2f}% "
                f"{jaccard:9.3f} "
                f"{row['period_episodes']:3d}/{row['episodes']:<4d} "
                f"{row['newline_episodes']:3d}/{row['episodes']:<4d}"
            )

    print("\nJaccard measures positional overlap with the oracle selector.")
    print("Oracle rows are diagnostic references, not deployable strategies.")
    print(f"Results saved: {out.resolve()}")
    print("MB-3.10F.0 COMPLETE")


if __name__ == "__main__":
    main()
