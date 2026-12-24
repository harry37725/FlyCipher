#!/usr/bin/env python3
"""
FlyCipher MB-3.10C — Support Strategy Simulator

Read-only comparison of:
A. Existing 5% prefix
B. Distributed 5% support
C. 10% prefix
D. 15% prefix
E. 20% prefix

Uses the original plaintext/ciphertext episode data.
No model training, no key changes, no dataset modification.

Parallelism: episode-level multiprocessing.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

EPISODES_PATH = DATA / "episodes.jsonl"
LABELS_PATH = DATA / "query_labels.jsonl"

STRATEGIES = [
    ("A_prefix_05", 0.05, "prefix"),
    ("B_distributed_05", 0.05, "distributed"),
    ("C_prefix_10", 0.10, "prefix"),
    ("D_prefix_15", 0.15, "prefix"),
    ("E_prefix_20", 0.20, "prefix"),
]

PUNCTUATION = {
    "period": ".",
    "comma": ",",
    "semicolon": ";",
    "colon": ":",
    "question": "?",
    "exclamation": "!",
    "hyphen": "-",
    "apostrophe": "'",
    "quotation": '"',
    "newline": "\n",
    "carriage_return": "\r",
    "tab": "\t",
}

CORE_STRUCTURAL = (".", ",", ";", ":", "?", "!", "-", "'", '"', "\n")


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def select_support_indices(length, fraction, strategy):
    count = round(length * fraction)
    count = max(1, min(length - 1, count))

    if strategy == "prefix":
        return set(range(count))

    if strategy == "distributed":
        # Evenly distribute support positions across the full passage.
        indices = {
            min(length - 1, int((i + 0.5) * length / count))
            for i in range(count)
        }

        if len(indices) != count:
            raise AssertionError("Distributed index selection was not unique.")

        return indices

    raise ValueError(f"Unknown strategy: {strategy}")


def measure_support(plaintext, ciphertext, indices):
    support_plain = "".join(
        plaintext[i] for i in range(len(plaintext)) if i in indices
    )
    support_cipher = "".join(
        ciphertext[i] for i in range(len(ciphertext)) if i in indices
    )

    query_plain = "".join(
        plaintext[i] for i in range(len(plaintext)) if i not in indices
    )

    unique_symbols = len(set(support_plain))
    punctuation_counts = {
        name: support_plain.count(char)
        for name, char in PUNCTUATION.items()
    }

    structural_present = sum(
        1 for char in CORE_STRUCTURAL if char in set(support_plain)
    )

    return {
        "support_characters": len(support_plain),
        "query_characters": len(query_plain),
        "unique_symbols": unique_symbols,
        "ascii_symbols_covered": unique_symbols,
        "support_symbol_coverage": unique_symbols / 128.0,
        "period_count": punctuation_counts["period"],
        "comma_count": punctuation_counts["comma"],
        "semicolon_count": punctuation_counts["semicolon"],
        "newline_count": punctuation_counts["newline"],
        "apostrophe_count": punctuation_counts["apostrophe"],
        "structural_symbols_present": structural_present,
        "period_present": "." in support_plain,
        "newline_present": "\n" in support_plain,
        "period_and_newline_present": (
            "." in support_plain and "\n" in support_plain
        ),
        "punctuation_counts": punctuation_counts,
        "known_mapping_count": unique_symbols,
    }


def inspect_episode(task):
    episode = task["episode"]
    query_plaintext = task["query_plaintext"]

    support_plaintext = episode["support_plaintext"]
    support_ciphertext = episode["support_ciphertext"]
    query_ciphertext = episode["query_ciphertext"]

    plaintext = support_plaintext + query_plaintext
    ciphertext = support_ciphertext + query_ciphertext

    if len(plaintext) != len(ciphertext):
        raise ValueError(
            f"Length mismatch in {episode['episode_id']}"
        )

    if len(plaintext) < 2:
        raise ValueError(
            f"Passage too short in {episode['episode_id']}"
        )

    if any(ord(c) >= 128 for c in plaintext):
        raise ValueError(
            f"Non-ASCII plaintext in {episode['episode_id']}"
        )

    # Confirm original stored support is the first part of the passage.
    if not plaintext.startswith(support_plaintext):
        raise AssertionError("Original support prefix mismatch.")

    output = {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "category": episode["category"],
        "source_file": episode["source_file"],
        "passage_length": len(plaintext),
        "strategies": {},
    }

    for name, fraction, strategy in STRATEGIES:
        indices = select_support_indices(
            len(plaintext), fraction, strategy
        )

        output["strategies"][name] = measure_support(
            plaintext, ciphertext, indices
        )

    return output


def aggregate(rows):
    totals = defaultdict(Counter)
    episode_counts = defaultdict(Counter)
    punctuation_totals = defaultdict(Counter)

    for row in rows:
        for strategy, values in row["strategies"].items():
            t = totals[strategy]
            e = episode_counts[strategy]

            t["episodes"] += 1
            t["support_characters"] += values["support_characters"]
            t["query_characters"] += values["query_characters"]
            t["unique_symbols"] += values["unique_symbols"]
            t["period_count"] += values["period_count"]
            t["comma_count"] += values["comma_count"]
            t["semicolon_count"] += values["semicolon_count"]
            t["newline_count"] += values["newline_count"]
            t["apostrophe_count"] += values["apostrophe_count"]
            t["structural_symbols_present"] += (
                values["structural_symbols_present"]
            )

            e["period_present"] += int(values["period_present"])
            e["newline_present"] += int(values["newline_present"])
            e["both_present"] += int(
                values["period_and_newline_present"]
            )
            e["all_128_covered"] += int(
                values["unique_symbols"] == 128
            )

            punctuation_totals[strategy].update(
                values["punctuation_counts"]
            )

    result = {}

    for strategy, t in totals.items():
        n = t["episodes"]

        result[strategy] = {
            "episodes": n,
            "total_support_characters": t["support_characters"],
            "total_query_characters": t["query_characters"],
            "mean_support_characters": t["support_characters"] / n,
            "mean_unique_symbols": t["unique_symbols"] / n,
            "mean_structural_symbols_present": (
                t["structural_symbols_present"] / n
            ),
            "period_count": t["period_count"],
            "comma_count": t["comma_count"],
            "semicolon_count": t["semicolon_count"],
            "newline_count": t["newline_count"],
            "apostrophe_count": t["apostrophe_count"],
            "episodes_with_period": episode_counts[strategy]["period_present"],
            "episodes_with_newline": episode_counts[strategy]["newline_present"],
            "episodes_with_both": episode_counts[strategy]["both_present"],
            "episodes_covering_all_128": episode_counts[strategy]["all_128_covered"],
            "punctuation_counts": dict(punctuation_totals[strategy]),
        }

    return result


def print_report(results, splits):
    print("\n" + "=" * 112)
    print("MB-3.10C — SUPPORT STRATEGY COMPARISON")
    print("=" * 112)

    for split in splits:
        rows = [r for r in results if r["split"] == split]
        if not rows:
            continue

        stats = aggregate(rows)

        print(f"\n{'SPLIT: ' + split.upper():^112}")
        print("-" * 112)

        print(
            f"{'Strategy':<22}"
            f"{'Support':>9}"
            f"{'Unique':>9}"
            f"{'Periods':>9}"
            f"{'Newlines':>10}"
            f"{'Period eps':>12}"
            f"{'Newline eps':>13}"
            f"{'Both eps':>10}"
        )

        for name, _, _ in STRATEGIES:
            s = stats[name]
            print(
                f"{name:<22}"
                f"{s['total_support_characters']:>9,}"
                f"{s['mean_unique_symbols']:>9.2f}"
                f"{s['period_count']:>9,}"
                f"{s['newline_count']:>10,}"
                f"{s['episodes_with_period']:>12}"
                f"{s['episodes_with_newline']:>13}"
                f"{s['episodes_with_both']:>10}"
            )

        print("\nMean unique plaintext symbols per episode:")
        for name, _, _ in STRATEGIES:
            s = stats[name]
            print(
                f"  {name:<22} {s['mean_unique_symbols']:.2f}/128"
            )

        print("\nEpisodes with both period AND newline:")
        for name, _, _ in STRATEGIES:
            s = stats[name]
            print(
                f"  {name:<22} "
                f"{s['episodes_with_both']}/{s['episodes']}"
            )

    print("\n" + "=" * 112)
    print("PER-EPISODE DISTRIBUTED SUPPORT CHECK")
    print("=" * 112)

    for row in results:
        if row["split"] != "train":
            continue

        a = row["strategies"]["A_prefix_05"]
        b = row["strategies"]["B_distributed_05"]

        print(
            f"{row['episode_id']:<16} "
            f"prefix: period={a['period_count']} "
            f"newline={a['newline_count']} "
            f"unique={a['unique_symbols']:>2} | "
            f"distributed: period={b['period_count']} "
            f"newline={b['newline_count']} "
            f"unique={b['unique_symbols']:>2}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test", "benchmark"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb310c_support_strategy_results.json",
    )
    args = parser.parse_args()

    episodes = read_jsonl(EPISODES_PATH)
    labels = read_jsonl(LABELS_PATH)

    label_map = {
        row["episode_id"]: row["query_plaintext"]
        for row in labels
    }

    tasks = []

    for episode in episodes:
        if episode["split"] not in args.splits:
            continue

        episode_id = episode["episode_id"]
        if episode_id not in label_map:
            raise ValueError(f"Missing query label: {episode_id}")

        tasks.append({
            "episode": episode,
            "query_plaintext": label_map[episode_id],
        })

    print("=" * 112)
    print("MB-3.10C — PARALLEL SUPPORT STRATEGY SIMULATOR")
    print("=" * 112)
    print(f"Episodes: {len(tasks)}")
    print(f"Workers:  {args.workers}")
    print("Strategies: 5")
    print("Dataset modification: NONE")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(inspect_episode, tasks))

    print_report(results, args.splits)

    output = {
        "experiment": "MB-3.10C",
        "description": "Read-only support strategy simulation",
        "strategies": [
            {
                "name": name,
                "fraction": fraction,
                "method": method,
            }
            for name, fraction, method in STRATEGIES
        ],
        "splits": {
            split: aggregate([
                r for r in results if r["split"] == split
            ])
            for split in args.splits
        },
        "episodes": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    print(f"\nResults saved: {args.output}")
    print("SIMULATION COMPLETE")


if __name__ == "__main__":
    main()
