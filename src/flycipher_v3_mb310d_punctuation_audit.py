#!/usr/bin/env python3
"""
FlyCipher MB-3.10D — Punctuation Position and Newline Structure Audit

Read-only diagnostic:
- First occurrence of each punctuation symbol.
- Cumulative punctuation counts at multiple prefix fractions.
- Minimum prefix percentage needed to encounter each symbol.
- Newline contexts and approximate structural classifications.
- Line-length statistics.

No model training and no dataset modification.
Parallel episode-level processing.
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

PREFIX_FRACTIONS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

SYMBOLS = {
    "period": ".",
    "comma": ",",
    "semicolon": ";",
    "colon": ":",
    "question": "?",
    "exclamation": "!",
    "hyphen": "-",
    "apostrophe": "'",
    "double_quote": '"',
    "open_paren": "(",
    "close_paren": ")",
    "open_bracket": "[",
    "close_bracket": "]",
    "open_brace": "{",
    "close_brace": "}",
    "newline": "\n",
    "carriage_return": "\r",
    "tab": "\t",
}


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prefix_length(length, fraction):
    return max(0, min(length, round(length * fraction)))


def first_position(text, symbol):
    try:
        return text.index(symbol)
    except ValueError:
        return None


def count_in_prefix(text, symbol, fraction):
    end = prefix_length(len(text), fraction)
    return text[:end].count(symbol)


def minimum_prefix_fraction(position, length):
    if position is None or length == 0:
        return None
    return (position + 1) / length


def nearest_non_whitespace_before(text, position):
    i = position - 1
    while i >= 0 and text[i].isspace():
        i -= 1
    return text[i] if i >= 0 else None


def nearest_non_whitespace_after(text, position):
    i = position + 1
    while i < len(text) and text[i].isspace():
        i += 1
    return text[i] if i < len(text) else None


def newline_context(text, position):
    before = nearest_non_whitespace_before(text, position)
    after = nearest_non_whitespace_after(text, position)

    previous_char = text[position - 1] if position > 0 else None
    next_char = text[position + 1] if position + 1 < len(text) else None

    # Detect blank-line / paragraph-like boundaries.
    left_gap = position - 1
    while left_gap >= 0 and text[left_gap] in " \t\r":
        left_gap -= 1

    right_gap = position + 1
    while right_gap < len(text) and text[right_gap] in " \t\r":
        right_gap += 1

    adjacent_newline_before = (
        left_gap >= 0 and text[left_gap] == "\n"
    )
    adjacent_newline_after = (
        right_gap < len(text) and text[right_gap] == "\n"
    )

    blank_line = adjacent_newline_before or adjacent_newline_after

    sentence_end = before in {".", "?", "!"}

    next_upper = after is not None and after.isalpha() and after.isupper()
    next_lower = after is not None and after.isalpha() and after.islower()

    if blank_line:
        classification = "blank_line_or_paragraph_gap"
    elif sentence_end and next_upper:
        classification = "sentence_boundary_candidate"
    elif sentence_end:
        classification = "sentence_end_or_line_boundary"
    elif next_lower and before is not None:
        classification = "hard_wrap_candidate"
    elif before is None or after is None:
        classification = "passage_edge"
    else:
        classification = "ambiguous_single_newline"

    return {
        "position": position,
        "previous_immediate": repr(previous_char),
        "next_immediate": repr(next_char),
        "previous_non_whitespace": repr(before),
        "next_non_whitespace": repr(after),
        "previous_is_sentence_end": sentence_end,
        "next_is_uppercase": next_upper,
        "next_is_lowercase": next_lower,
        "classification": classification,
    }


def line_statistics(text):
    # splitlines() omits the newline characters themselves.
    lines = text.splitlines()

    if not lines:
        return {
            "line_count": 0,
            "mean_line_length": 0.0,
            "median_line_length": 0.0,
            "min_line_length": 0,
            "max_line_length": 0,
            "blank_lines": 0,
            "line_lengths": [],
        }

    lengths = [len(line) for line in lines]
    ordered = sorted(lengths)
    middle = len(ordered) // 2

    if len(ordered) % 2:
        median = float(ordered[middle])
    else:
        median = (ordered[middle - 1] + ordered[middle]) / 2.0

    return {
        "line_count": len(lines),
        "mean_line_length": sum(lengths) / len(lengths),
        "median_line_length": median,
        "min_line_length": min(lengths),
        "max_line_length": max(lengths),
        "blank_lines": sum(length == 0 for length in lengths),
        "line_lengths": lengths,
    }


def analyse_episode(task):
    episode = task["episode"]
    query_plaintext = task["query_plaintext"]

    plaintext = episode["support_plaintext"] + query_plaintext

    if len(plaintext) < 2:
        raise ValueError(f"Passage too short: {episode['episode_id']}")

    if any(ord(c) >= 128 for c in plaintext):
        raise ValueError(f"Non-ASCII passage: {episode['episode_id']}")

    if not plaintext.startswith(episode["support_plaintext"]):
        raise AssertionError(
            f"Support prefix mismatch: {episode['episode_id']}"
        )

    first_positions = {}
    minimum_prefixes = {}
    cumulative = {}

    for name, symbol in SYMBOLS.items():
        position = first_position(plaintext, symbol)
        first_positions[name] = position
        minimum_prefixes[name] = minimum_prefix_fraction(
            position, len(plaintext)
        )
        cumulative[name] = {
            f"{int(fraction * 100)}%": count_in_prefix(
                plaintext, symbol, fraction
            )
            for fraction in PREFIX_FRACTIONS
        }

    newline_positions = [
        i for i, char in enumerate(plaintext) if char == "\n"
    ]

    newline_events = [
        newline_context(plaintext, position)
        for position in newline_positions
    ]

    newline_classes = Counter(
        event["classification"] for event in newline_events
    )

    lines = line_statistics(plaintext)

    return {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "category": episode["category"],
        "source_file": episode["source_file"],
        "passage_length": len(plaintext),
        "first_positions": first_positions,
        "minimum_prefix_fraction": minimum_prefixes,
        "cumulative_counts": cumulative,
        "total_symbol_counts": {
            name: plaintext.count(symbol)
            for name, symbol in SYMBOLS.items()
        },
        "newline_count": len(newline_positions),
        "newline_classifications": dict(newline_classes),
        "newline_events": newline_events,
        "line_statistics": lines,
    }


def aggregate(rows):
    result = {
        "episodes": len(rows),
        "symbol_totals": Counter(),
        "first_occurrence_episodes": Counter(),
        "prefix_coverage": {},
        "newline_classifications": Counter(),
        "line_statistics": {
            "line_count": 0,
            "blank_lines": 0,
            "passages_with_newlines": 0,
            "mean_line_length_sum": 0.0,
        },
    }

    for row in rows:
        for name, count in row["total_symbol_counts"].items():
            result["symbol_totals"][name] += count

        for name, position in row["first_positions"].items():
            if position is not None:
                result["first_occurrence_episodes"][name] += 1

        for name, classes in row["newline_classifications"].items():
            result["newline_classifications"][name] += classes

        ls = row["line_statistics"]
        result["line_statistics"]["line_count"] += ls["line_count"]
        result["line_statistics"]["blank_lines"] += ls["blank_lines"]
        result["line_statistics"]["mean_line_length_sum"] += (
            ls["mean_line_length"]
        )

        if row["newline_count"]:
            result["line_statistics"]["passages_with_newlines"] += 1

    n = len(rows)

    for fraction in PREFIX_FRACTIONS:
        key = f"{int(fraction * 100)}%"
        result["prefix_coverage"][key] = {}

        for name, symbol in SYMBOLS.items():
            count = sum(
                row["cumulative_counts"][name][key] > 0
                for row in rows
            )
            total = sum(
                row["cumulative_counts"][name][key]
                for row in rows
            )
            result["prefix_coverage"][key][name] = {
                "episodes_with_symbol": count,
                "episode_count": n,
                "coverage_percent": 100.0 * count / n if n else 0.0,
                "total_occurrences": total,
            }

    result["symbol_totals"] = dict(result["symbol_totals"])
    result["first_occurrence_episodes"] = dict(
        result["first_occurrence_episodes"]
    )
    result["newline_classifications"] = dict(
        result["newline_classifications"]
    )

    if n:
        result["line_statistics"]["mean_of_episode_mean_line_lengths"] = (
            result["line_statistics"]["mean_line_length_sum"] / n
        )
    del result["line_statistics"]["mean_line_length_sum"]

    return result


def print_report(results, splits):
    print("\n" + "=" * 112)
    print("MB-3.10D — PUNCTUATION POSITION AND NEWLINE STRUCTURE")
    print("=" * 112)

    important = [
        "period", "comma", "semicolon", "colon",
        "question", "exclamation", "hyphen",
        "apostrophe", "newline",
    ]

    for split in splits:
        rows = [r for r in results if r["split"] == split]
        if not rows:
            continue

        stats = aggregate(rows)

        print(f"\nSPLIT: {split.upper()} ({len(rows)} episodes)")
        print("-" * 112)

        print(
            f"{'Symbol':<18}"
            f"{'Total':>10}"
            f"{'Episodes':>12}"
            f"{'5%':>9}"
            f"{'10%':>9}"
            f"{'15%':>9}"
            f"{'20%':>9}"
            f"{'40%':>9}"
        )

        for name in important:
            total = stats["symbol_totals"].get(name, 0)
            episodes = stats["first_occurrence_episodes"].get(name, 0)

            coverages = [
                stats["prefix_coverage"][f"{p}%"][name][
                    "episodes_with_symbol"
                ]
                for p in [5, 10, 15, 20, 40]
            ]

            print(
                f"{name:<18}"
                f"{total:>10,}"
                f"{episodes:>12}"
                + "".join(f"{value:>9}" for value in coverages)
            )

        print("\nNewline classification totals:")
        if stats["newline_classifications"]:
            for name, count in sorted(
                stats["newline_classifications"].items()
            ):
                print(f"  {name:<38} {count:>6}")
        else:
            print("  No newline events.")

        ls = stats["line_statistics"]
        print("\nLine structure:")
        print(f"  Passages containing newline: {ls['passages_with_newlines']}/{len(rows)}")
        print(f"  Total lines:                 {ls['line_count']}")
        print(f"  Blank lines:                 {ls['blank_lines']}")
        print(
            "  Mean of passage mean line lengths: "
            f"{ls.get('mean_of_episode_mean_line_lengths', 0):.2f}"
        )

    print("\n" + "=" * 112)
    print("FIRST OCCURRENCE — TRAINING EPISODES")
    print("=" * 112)

    for row in results:
        if row["split"] != "train":
            continue

        print(f"\n{row['episode_id']} | {row['category']} | {row['passage_length']} chars")

        for name in important:
            position = row["first_positions"][name]
            fraction = row["minimum_prefix_fraction"][name]

            if position is None:
                print(f"  {name:<16} not present")
            else:
                print(
                    f"  {name:<16} position={position:>5} "
                    f"minimum_prefix={fraction * 100:>6.2f}%"
                )

        if row["newline_events"]:
            print("  Newline events:")
            for event in row["newline_events"]:
                print(
                    f"    pos={event['position']:>5} "
                    f"{event['classification']:<34} "
                    f"before={event['previous_non_whitespace']} "
                    f"after={event['next_non_whitespace']}"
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
        default=DATA / "mb310d_punctuation_audit_results.json",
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
    print("MB-3.10D — PARALLEL PUNCTUATION AUDIT")
    print("=" * 112)
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print("Training: NONE")
    print("Dataset modification: NONE")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(analyse_episode, tasks))

    print_report(results, args.splits)

    output = {
        "experiment": "MB-3.10D",
        "description": "Read-only punctuation position and newline audit",
        "prefix_fractions": PREFIX_FRACTIONS,
        "splits": {
            split: aggregate([
                row for row in results if row["split"] == split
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
    print("MB-3.10D AUDIT COMPLETE")


if __name__ == "__main__":
    main()
