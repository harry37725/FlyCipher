#!/usr/bin/env python3
"""
MB-3.10E.1 — Corrected Support-Strategy Experiment

Read-only. No training, no model optimisation, no dataset modification.

A: Prefix 5%
B: Five disjoint distributed windows
C: Sentence-interior windows distributed across the passage
D: Punctuation-stratified oracle-assisted support
E: Windows centred on sentence boundaries

All strategies use exactly the same support budget per episode.
Selection positions are shared by plaintext and ciphertext.

Parallelism: episode-level multiprocessing, default 4 workers.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

STRATEGIES = (
    "A_prefix_05",
    "B_distributed_05",
    "C_sentence_interior_05",
    "D_punctuation_oracle_05",
    "E_sentence_boundary_05",
)

PUNCTUATION_PRIORITY = (
    ".", "\n", ",", ";", ":", "?", "!", "-", "'",
    '"', "(", ")", "[", "]", "{", "}", "\r", "\t"
)

SENTENCE_END_RE = re.compile(r'[.!?](?:["\')\]]*)?(?=\s|$)')


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sentence_spans(text):
    """Return approximate sentence spans as half-open index intervals."""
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


def allocate_window_sizes(budget, count):
    count = min(max(1, count), budget)
    base, rem = divmod(budget, count)
    return [base + (i < rem) for i in range(count)]


def centred_window(length, centre, size):
    size = min(size, length)
    start = max(0, min(length - size, centre - size // 2))
    return set(range(start, start + size))


def disjoint_windows(length, budget, count=5, centres=None):
    """
    Select exactly budget positions in non-overlapping contiguous windows.

    If a proposed window collides with an earlier window, search for the
    nearest free interval. The final result is validated.
    """
    if budget == 0:
        return set()

    count = min(count, budget)
    sizes = allocate_window_sizes(budget, count)

    if centres is None:
        centres = [
            int((i + 0.5) * length / count)
            for i in range(count)
        ]

    selected = set()

    for size, desired in zip(sizes, centres):
        candidates = sorted(
            range(0, max(1, length - size + 1)),
            key=lambda start: (
                abs((start + size // 2) - desired),
                start
            )
        )

        chosen = None
        for start in candidates:
            positions = set(range(start, start + size))
            if not (positions & selected):
                chosen = positions
                break

        if chosen is None:
            raise RuntimeError("Unable to construct disjoint windows")

        selected.update(chosen)

    if len(selected) != budget:
        raise RuntimeError(
            f"Window budget mismatch: {len(selected)} != {budget}"
        )

    return selected


def sentence_anchor_centres(text, boundary=False):
    spans = sentence_spans(text)
    if not spans:
        return []

    count = min(5, len(spans))
    selected_indices = [
        min(len(spans) - 1,
            int((i + 0.5) * len(spans) / count))
        for i in range(count)
    ]

    centres = []
    for idx in selected_indices:
        start, end = spans[idx]

        if boundary:
            # Prefer the sentence-ending boundary. If unavailable,
            # use the sentence start.
            centres.append(max(start, end - 1))
        else:
            centres.append((start + end) // 2)

    return centres


def prefix_positions(text, budget):
    return set(range(budget))


def distributed_positions(text, budget):
    return disjoint_windows(len(text), budget, count=5)


def sentence_interior_positions(text, budget):
    centres = sentence_anchor_centres(text, boundary=False)
    if not centres:
        return distributed_positions(text, budget)

    return disjoint_windows(
        len(text), budget,
        count=len(centres),
        centres=centres
    )


def sentence_boundary_positions(text, budget):
    centres = sentence_anchor_centres(text, boundary=True)
    if not centres:
        return distributed_positions(text, budget)

    return disjoint_windows(
        len(text), budget,
        count=len(centres),
        centres=centres
    )


def punctuation_oracle_positions(text, budget):
    """
    Oracle-assisted diagnostic only.

    Select one occurrence of each available punctuation type, prioritising
    period, newline and comma. Fill remaining positions evenly.
    """
    n = len(text)
    selected = set()

    for symbol in PUNCTUATION_PRIORITY:
        if len(selected) >= budget:
            break

        candidates = [
            i for i, ch in enumerate(text)
            if ch == symbol and i not in selected
        ]

        if candidates:
            # Prefer an occurrence near the middle, avoiding concentration.
            p = min(candidates, key=lambda x: abs(x - n / 2))
            selected.add(p)

    if len(selected) < budget:
        remaining = [
            i for i in range(n)
            if i not in selected
        ]

        needed = budget - len(selected)
        fill = [
            remaining[min(len(remaining) - 1,
                          int((j + 0.5) * len(remaining) / needed))]
            for j in range(needed)
        ]

        selected.update(fill)

    if len(selected) != budget:
        raise RuntimeError("Oracle strategy budget mismatch")

    return selected


def select_positions(text, strategy, budget):
    if strategy == "A_prefix_05":
        selected = prefix_positions(text, budget)
    elif strategy == "B_distributed_05":
        selected = distributed_positions(text, budget)
    elif strategy == "C_sentence_interior_05":
        selected = sentence_interior_positions(text, budget)
    elif strategy == "D_punctuation_oracle_05":
        selected = punctuation_oracle_positions(text, budget)
    elif strategy == "E_sentence_boundary_05":
        selected = sentence_boundary_positions(text, budget)
    else:
        raise ValueError(strategy)

    if len(selected) != budget:
        raise RuntimeError(
            f"{strategy}: selected {len(selected)}, expected {budget}"
        )

    if min(selected, default=0) < 0 or max(selected, default=0) >= len(text):
        raise RuntimeError(f"{strategy}: invalid position")

    return selected


def evaluate_strategy(plain, cipher, strategy, budget):
    positions = select_positions(plain, strategy, budget)
    ordered = sorted(positions)

    support_plain = "".join(plain[i] for i in ordered)
    support_cipher = "".join(cipher[i] for i in ordered)

    query_positions = [i for i in range(len(plain)) if i not in positions]
    query_plain = "".join(plain[i] for i in query_positions)
    query_cipher = "".join(cipher[i] for i in query_positions)

    mapping = {}
    conflicts = 0

    for c, p in zip(support_cipher, support_plain):
        if c in mapping and mapping[c] != p:
            conflicts += 1
        mapping[c] = p

    query_symbols = set(query_cipher)
    known_symbols = query_symbols & set(mapping)
    unseen_symbols = query_symbols - set(mapping)

    known_chars = sum(ch in mapping for ch in query_cipher)

    punctuation_counts = Counter(
        ch for ch in support_plain
        if ch in PUNCTUATION_PRIORITY
    )

    # Confirm no plaintext or cipher symbol has conflicting mappings.
    reverse = {}
    for c, p in mapping.items():
        if p in reverse and reverse[p] != c:
            conflicts += 1
        reverse[p] = c

    # Exact recovery possible from support alone only if all query
    # ciphertext symbols have known mappings.
    return {
        "strategy": strategy,
        "support_positions": ordered,
        "support_characters": len(positions),
        "query_characters": len(query_positions),
        "support_unique_plain_symbols": len(set(support_plain)),
        "known_mapping_count": len(mapping),
        "query_unique_cipher_symbols": len(query_symbols),
        "known_query_symbols": len(known_symbols),
        "unseen_query_symbols": len(unseen_symbols),
        "query_character_coverage": (
            known_chars / len(query_cipher) if query_cipher else 1.0
        ),
        "query_mapping_coverage": (
            len(known_symbols) / len(query_symbols)
            if query_symbols else 1.0
        ),
        "exact_possible_from_support": len(unseen_symbols) == 0,
        "period_in_support": "." in support_plain,
        "newline_in_support": "\n" in support_plain,
        "comma_in_support": "," in support_plain,
        "punctuation_support_counts": dict(punctuation_counts),
        "mapping_conflicts": conflicts,
    }


def evaluate_episode(task):
    episode, label, support_fraction = task

    plain = episode["support_plaintext"] + label["query_plaintext"]
    cipher = episode["support_ciphertext"] + episode["query_ciphertext"]

    if len(plain) != len(cipher):
        raise ValueError(
            f"{episode['episode_id']}: plaintext/ciphertext mismatch"
        )

    n = len(plain)
    budget = max(1, round(n * support_fraction))
    budget = min(budget, n - 1) if n > 1 else n

    rows = [
        evaluate_strategy(plain, cipher, strategy, budget)
        for strategy in STRATEGIES
    ]

    return {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "category": episode.get("category"),
        "passage_length": n,
        "support_budget": budget,
        "strategies": rows,
    }


def summarise(results):
    output = {}

    for split in sorted({r["split"] for r in results}):
        episodes = [r for r in results if r["split"] == split]
        output[split] = {}

        for strategy in STRATEGIES:
            rows = [
                next(x for x in e["strategies"]
                     if x["strategy"] == strategy)
                for e in episodes
            ]

            n = len(rows)

            def mean(key):
                return sum(x[key] for x in rows) / n if n else 0.0

            output[split][strategy] = {
                "episodes": n,
                "mean_support_characters": mean("support_characters"),
                "mean_unique_support_symbols": mean(
                    "support_unique_plain_symbols"
                ),
                "mean_known_mappings": mean("known_mapping_count"),
                "mean_query_character_coverage": mean(
                    "query_character_coverage"
                ),
                "mean_query_mapping_coverage": mean(
                    "query_mapping_coverage"
                ),
                "period_episodes": sum(x["period_in_support"] for x in rows),
                "newline_episodes": sum(x["newline_in_support"] for x in rows),
                "comma_episodes": sum(x["comma_in_support"] for x in rows),
                "exact_possible_episodes": sum(
                    x["exact_possible_from_support"] for x in rows
                ),
                "mapping_conflicts": sum(
                    x["mapping_conflicts"] for x in rows
                ),
            }

    return output


def paired_comparison(results):
    """Per-episode differences against A, preserving episode pairing."""
    output = {}

    for split in sorted({r["split"] for r in results}):
        rows = [r for r in results if r["split"] == split]
        output[split] = {}

        for strategy in STRATEGIES[1:]:
            improved = 0
            regressed = 0
            unchanged = 0
            deltas = []

            for episode in rows:
                a = next(x for x in episode["strategies"]
                         if x["strategy"] == STRATEGIES[0])
                b = next(x for x in episode["strategies"]
                         if x["strategy"] == strategy)

                delta = (
                    b["query_mapping_coverage"]
                    - a["query_mapping_coverage"]
                )
                deltas.append(delta)

                if delta > 1e-12:
                    improved += 1
                elif delta < -1e-12:
                    regressed += 1
                else:
                    unchanged += 1

            output[split][strategy] = {
                "improved_episodes": improved,
                "regressed_episodes": regressed,
                "unchanged_episodes": unchanged,
                "mean_mapping_coverage_delta_vs_A": (
                    sum(deltas) / len(deltas) if deltas else 0.0
                ),
            }

    return output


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
        default=str(DATA / "mb310e1_support_strategy_results.json")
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
            raise ValueError(f"Missing label: {eid}")
        tasks.append((episode, label_map[eid], args.support_fraction))

    print("=" * 104)
    print("MB-3.10E.1 — CORRECTED SUPPORT-STRATEGY EXPERIMENT")
    print("=" * 104)
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Support fraction: {args.support_fraction:.1%}")
    print("Training: NONE")
    print("Dataset modification: NONE")
    print("Model optimisation: NONE")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate_episode, tasks))

    summary = summarise(results)
    paired = paired_comparison(results)

    output = {
        "experiment": "MB-3.10E.1",
        "support_fraction": args.support_fraction,
        "training_performed": False,
        "dataset_modified": False,
        "model_optimisation_performed": False,
        "strategies": list(STRATEGIES),
        "summary": summary,
        "paired_comparison_vs_prefix": paired,
        "episodes": results,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=True)

    for split, strategies in summary.items():
        print(f"\n{split.upper()}")
        print("-" * 104)
        print(
            f"{'Strategy':32s} {'Unique':>8s} {'Mappings':>9s} "
            f"{'CharCov':>9s} {'MapCov':>9s} "
            f"{'Period':>8s} {'Newline':>8s} {'Exact*':>8s}"
        )

        for strategy in STRATEGIES:
            x = strategies[strategy]
            print(
                f"{strategy:32s} "
                f"{x['mean_unique_support_symbols']:8.2f} "
                f"{x['mean_known_mappings']:9.2f} "
                f"{100*x['mean_query_character_coverage']:8.2f}% "
                f"{100*x['mean_query_mapping_coverage']:8.2f}% "
                f"{x['period_episodes']:3d}/{x['episodes']:<4d} "
                f"{x['newline_episodes']:3d}/{x['episodes']:<4d} "
                f"{x['exact_possible_episodes']:3d}/{x['episodes']:<4d}"
            )

        print("\nPaired mapping-coverage comparison vs A:")
        for strategy in STRATEGIES[1:]:
            x = paired[split][strategy]
            print(
                f"  {strategy}: "
                f"+{x['improved_episodes']} / "
                f"-{x['regressed_episodes']} / "
                f"={x['unchanged_episodes']} | "
                f"mean delta="
                f"{100*x['mean_mapping_coverage_delta_vs_A']:+.3f} pp"
            )

    print("\n*Exact possible is a support-coverage condition, not model accuracy.")
    print(f"Results saved: {out.resolve()}")
    print("MB-3.10E.1 COMPLETE")


if __name__ == "__main__":
    main()
