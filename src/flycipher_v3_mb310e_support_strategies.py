#!/usr/bin/env python3
"""
MB-3.10E — Controlled Support-Strategy Experiment

Read-only dataset experiment.
No training, optimisation, or dataset modification.

A: first 5% prefix
B: five distributed contiguous windows
C: sentence-aware windows, with remaining budget filled by distributed positions
D: punctuation-stratified support (oracle-assisted diagnostic)

All support positions are selected from the reconstructed original passage.
The same positions are used for ciphertext and plaintext.

Parallelism: episode-level, default 4 workers.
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

PUNCTUATION = (".", ",", ";", ":", "?", "!", "-", "'", '"',
               "(", ")", "[", "]", "{", "}", "\n", "\r", "\t")

STRATEGIES = (
    "A_prefix_05",
    "B_distributed_05",
    "C_sentence_aware_05",
    "D_punctuation_stratified_05",
)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evenly_spaced_positions(length, count):
    if count <= 0 or length <= 0:
        return set()
    if count >= length:
        return set(range(length))

    # Deterministic, evenly spaced positions.
    return {
        min(length - 1, int((i + 0.5) * length / count))
        for i in range(count)
    }


def distributed_windows(length, budget, windows=5):
    """Select short contiguous windows spread across the passage."""
    if budget <= 0 or length <= 0:
        return set()

    budget = min(budget, length)
    windows = min(windows, budget)

    base = budget // windows
    remainder = budget % windows
    sizes = [base + (1 if i < remainder else 0)
             for i in range(windows)]

    selected = set()
    for i, size in enumerate(sizes):
        if not size:
            continue

        centre = int((i + 0.5) * length / windows)
        start = max(0, min(length - size, centre - size // 2))
        selected.update(range(start, start + size))

    # Resolve any overlap by filling unused positions evenly.
    if len(selected) < budget:
        for p in evenly_spaced_positions(length, length):
            selected.add(p)
            if len(selected) >= budget:
                break

    return set(sorted(selected)[:budget])


def sentence_spans(text):
    """Approximate sentence spans; preserve all original character indices."""
    spans = []
    start = 0

    for match in re.finditer(r'[.!?](?:["\')\]]*)?(?:\s+|$)', text):
        end = match.end()
        if end > start:
            spans.append((start, end))
            start = end

    if start < len(text):
        spans.append((start, len(text)))

    return spans


def sentence_aware_positions(text, budget):
    """
    Select complete sentence spans where possible.
    Fill remaining budget with evenly spaced individual positions.

    The result is capped at the exact budget.
    """
    n = len(text)
    budget = min(max(0, budget), n)
    if budget == 0:
        return set()

    spans = sentence_spans(text)
    if not spans:
        return evenly_spaced_positions(n, budget)

    # Choose sentence spans distributed across the passage.
    anchors = [
        int((i + 0.5) * n / min(5, max(1, len(spans))))
        for i in range(min(5, len(spans)))
    ]

    chosen = []
    for anchor in anchors:
        span = next(
            ((a, b) for a, b in spans if a <= anchor < b),
            None
        )
        if span and span not in chosen:
            chosen.append(span)

    # Prefer short complete sentences to stay within budget.
    chosen.sort(key=lambda s: (s[1] - s[0], s[0]))

    selected = set()
    for a, b in chosen:
        positions = set(range(a, b))
        if len(selected | positions) <= budget:
            selected |= positions

    if len(selected) < budget:
        for p in sorted(evenly_spaced_positions(n, n) - selected):
            selected.add(p)
            if len(selected) == budget:
                break

    return selected


def punctuation_stratified_positions(text, budget):
    """
    Oracle-assisted diagnostic:
    reserve support positions for distinct punctuation types, then fill
    the remaining budget with evenly spaced positions.
    """
    n = len(text)
    budget = min(max(0, budget), n)
    if budget == 0:
        return set()

    selected = set()

    # Prioritise the two most important missing symbols, then other types.
    priority = (".", "\n", ",", ";", ":", "?", "!", "-", "'",
                '"', "(", ")", "[", "]", "{", "}", "\r", "\t")

    for symbol in priority:
        if len(selected) >= budget:
            break
        positions = [i for i, ch in enumerate(text) if ch == symbol]
        if positions:
            # Choose the occurrence nearest the centre of the passage.
            p = min(positions, key=lambda x: abs(x - n / 2))
            selected.add(p)

    if len(selected) < budget:
        remaining = evenly_spaced_positions(n, n) - selected
        for p in sorted(remaining):
            selected.add(p)
            if len(selected) >= budget:
                break

    return selected


def make_selection(text, strategy, budget):
    n = len(text)

    if strategy == "A_prefix_05":
        return set(range(budget))

    if strategy == "B_distributed_05":
        return distributed_windows(n, budget, windows=5)

    if strategy == "C_sentence_aware_05":
        return sentence_aware_positions(text, budget)

    if strategy == "D_punctuation_stratified_05":
        return punctuation_stratified_positions(text, budget)

    raise ValueError(strategy)


def evaluate_episode(task):
    episode, label, support_fraction = task

    # Reconstruct the original passage and encrypted passage.
    full_plain = episode["support_plaintext"] + label["query_plaintext"]
    full_cipher = episode["support_ciphertext"] + episode["query_ciphertext"]

    if len(full_plain) != len(full_cipher):
        raise ValueError(
            f"{episode['episode_id']}: plaintext/ciphertext length mismatch"
        )

    n = len(full_plain)
    budget = max(1, round(n * support_fraction))
    budget = min(budget, n - 1) if n > 1 else n

    rows = []

    for strategy in STRATEGIES:
        selected = make_selection(full_plain, strategy, budget)

        support_plain = "".join(full_plain[i] for i in sorted(selected))
        support_cipher = "".join(full_cipher[i] for i in sorted(selected))

        query_positions = [i for i in range(n) if i not in selected]
        query_plain = "".join(full_plain[i] for i in query_positions)
        query_cipher = "".join(full_cipher[i] for i in query_positions)

        # Known substitution mappings revealed by support.
        mapping = {}
        conflicts = 0
        for c, p in zip(support_cipher, support_plain):
            if c in mapping and mapping[c] != p:
                conflicts += 1
            mapping[c] = p

        query_symbols = set(query_cipher)
        known_query_symbols = query_symbols & set(mapping)
        unseen_query_symbols = query_symbols - set(mapping)

        known_query_chars = sum(ch in mapping for ch in query_cipher)
        query_char_coverage = (
            known_query_chars / len(query_cipher) if query_cipher else 0.0
        )

        # Count mapping coverage on all distinct ciphertext symbols in query.
        mapping_coverage = (
            len(known_query_symbols) / len(query_symbols)
            if query_symbols else 1.0
        )

        # Direct support lookup is correct for all covered query characters.
        # Unseen characters are deliberately not guessed.
        exact_possible = len(unseen_query_symbols) == 0

        punctuation_counts = Counter(ch for ch in support_plain
                                     if ch in PUNCTUATION)

        rows.append({
            "strategy": strategy,
            "support_characters": len(selected),
            "support_fraction_actual": len(selected) / n if n else 0,
            "query_characters": len(query_plain),
            "support_unique_plain_symbols": len(set(support_plain)),
            "support_unique_cipher_symbols": len(set(support_cipher)),
            "known_mapping_count": len(mapping),
            "query_unique_cipher_symbols": len(query_symbols),
            "known_query_symbols": len(known_query_symbols),
            "unseen_query_symbols": len(unseen_query_symbols),
            "query_character_coverage": query_char_coverage,
            "query_mapping_coverage": mapping_coverage,
            "exact_recovery_possible_from_support_alone": exact_possible,
            "mapping_conflicts": conflicts,
            "punctuation_support_counts": dict(punctuation_counts),
            "period_in_support": "." in support_plain,
            "newline_in_support": "\n" in support_plain,
            "comma_in_support": "," in support_plain,
            "support_plaintext": support_plain,
            "support_ciphertext": support_cipher,
        })

    return {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "category": episode.get("category"),
        "passage_length": n,
        "strategies": rows,
    }


def summarise(results):
    summary = {}

    for split in sorted({r["split"] for r in results}):
        split_rows = [r for r in results if r["split"] == split]
        summary[split] = {}

        for strategy in STRATEGIES:
            records = [
                next(x for x in r["strategies"]
                     if x["strategy"] == strategy)
                for r in split_rows
            ]

            count = len(records)
            avg = lambda key: (
                sum(x[key] for x in records) / count if count else 0
            )

            summary[split][strategy] = {
                "episodes": count,
                "mean_support_characters": avg("support_characters"),
                "mean_unique_support_symbols": avg(
                    "support_unique_plain_symbols"
                ),
                "mean_known_mappings": avg("known_mapping_count"),
                "mean_query_character_coverage": avg(
                    "query_character_coverage"
                ),
                "mean_query_mapping_coverage": avg(
                    "query_mapping_coverage"
                ),
                "period_episodes": sum(x["period_in_support"]
                                       for x in records),
                "newline_episodes": sum(x["newline_in_support"]
                                        for x in records),
                "comma_episodes": sum(x["comma_in_support"]
                                      for x in records),
                "exact_possible_episodes": sum(
                    x["exact_recovery_possible_from_support_alone"]
                    for x in records
                ),
                "total_mapping_conflicts": sum(
                    x["mapping_conflicts"] for x in records
                ),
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
        default=str(DATA / "mb310e_support_strategy_results.json")
    )
    args = parser.parse_args()

    if not 0 < args.support_fraction < 1:
        raise ValueError("--support-fraction must be between 0 and 1")

    episodes = read_jsonl(args.episodes)
    labels = read_jsonl(args.labels)
    label_map = {x["episode_id"]: x for x in labels}

    tasks = []
    for episode in episodes:
        episode_id = episode["episode_id"]
        if episode_id not in label_map:
            raise ValueError(f"Missing query label for {episode_id}")
        tasks.append((episode, label_map[episode_id],
                      args.support_fraction))

    print("=" * 104)
    print("MB-3.10E — CONTROLLED SUPPORT-STRATEGY EXPERIMENT")
    print("=" * 104)
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Support budget: {args.support_fraction:.1%}")
    print("Training: NONE")
    print("Dataset modification: NONE")
    print("Model optimisation: NONE")
    print()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate_episode, tasks))

    summary = summarise(results)

    output = {
        "experiment": "MB-3.10E",
        "description": "Controlled support-strategy comparison",
        "support_fraction": args.support_fraction,
        "training_performed": False,
        "dataset_modified": False,
        "strategies": list(STRATEGIES),
        "summary": summary,
        "episodes": results,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=True)

    print("=" * 104)
    print("AGGREGATE RESULTS")
    print("=" * 104)

    for split, strategies in summary.items():
        print(f"\n{split.upper()}")
        print("-" * 104)
        print(
            f"{'Strategy':34s} {'Support':>8s} {'Unique':>8s} "
            f"{'Mappings':>9s} {'CharCov':>9s} {'MapCov':>9s} "
            f"{'Period':>8s} {'Newline':>8s} {'Exact*':>8s}"
        )

        for strategy in STRATEGIES:
            x = strategies[strategy]
            print(
                f"{strategy:34s} "
                f"{x['mean_support_characters']:8.1f} "
                f"{x['mean_unique_support_symbols']:8.2f} "
                f"{x['mean_known_mappings']:9.2f} "
                f"{x['mean_query_character_coverage'] * 100:8.2f}% "
                f"{x['mean_query_mapping_coverage'] * 100:8.2f}% "
                f"{x['period_episodes']:4d}/{x['episodes']:<3d} "
                f"{x['newline_episodes']:4d}/{x['episodes']:<3d} "
                f"{x['exact_possible_episodes']:4d}/{x['episodes']:<3d}"
            )

    print("\n*Exact possible means every query ciphertext symbol has appeared")
    print(" in support. It is a coverage condition, not a model recovery result.")
    print(f"\nResults saved: {output_path.resolve()}")
    print("MB-3.10E COMPLETE")


if __name__ == "__main__":
    main()
