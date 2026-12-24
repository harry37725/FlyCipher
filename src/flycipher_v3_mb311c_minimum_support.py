#!/usr/bin/env python3
"""
MB-3.11C — Minimum Distributed Known-Plaintext Support

Question
--------
Can MB-3.11B's 100% exact recovery be retained while revealing only the
mathematically necessary number of plaintext anchors?

Methods
-------
1. minimum_one_per_symbol:
   Reveal the plaintext at the first occurrence of every distinct ciphertext
   symbol. This uses exactly K support positions for K active ciphertext
   symbols. The selector inspects ciphertext only.

2. fixed_fraction_distributed:
   Reproduce MB-3.11B's frequency-ranked first-occurrence anchors plus its
   deterministic filler positions at a fixed support fraction (default 7%).

Protocol and leakage
-------------------
- Support positions are selected from complete ciphertext only.
- Parent process reveals plaintext only at selected positions.
- Workers receive full ciphertext and selected support pairs only.
- Hidden plaintext remains in the parent process and is used only after
  predictions return, for evaluation.
- This is distributed known-plaintext support across the full passage. It is
  not comparable to the original prefix-only 5% protocol.
- One correct anchor per active ciphertext symbol is sufficient for exact
  monoalphabetic substitution recovery; K anchors are also necessary when no
  other key information is available.

Parallelism
-----------
Episode-level ProcessPoolExecutor; default 4 workers, configurable --workers.
No nested parallelism. macOS-safe top-level worker and main guard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def join_episode_text(episode: Mapping, labels: Mapping[str, str]) -> Tuple[str, str]:
    eid = episode["episode_id"]
    if eid not in labels:
        raise ValueError(f"Missing query plaintext label for {eid}")
    ciphertext = episode["support_ciphertext"] + episode["query_ciphertext"]
    plaintext = episode["support_plaintext"] + labels[eid]
    if len(ciphertext) != len(plaintext):
        raise ValueError(
            f"{eid}: ciphertext/plaintext length mismatch "
            f"({len(ciphertext)} != {len(plaintext)})"
        )
    if any(ord(char) > 127 for char in ciphertext + plaintext):
        raise ValueError(f"{eid}: expected 7-bit ASCII V3 data")
    return ciphertext, plaintext


def budget_for(length: int, fraction: float) -> int:
    if length <= 1:
        return length
    return min(max(1, round(length * fraction)), length - 1)


def minimum_anchor_positions(ciphertext: str) -> Set[int]:
    """First occurrence of every active ciphertext symbol; ciphertext only."""
    first: Dict[str, int] = {}
    for index, char in enumerate(ciphertext):
        first.setdefault(char, index)
    return set(first.values())


def exact_key_support_positions(
    ciphertext: str, episode_id: str, budget: int
) -> Tuple[Set[int], List[int], List[str]]:
    """Reproduce MB-3.11B's ciphertext-only anchors and deterministic fillers."""
    n = len(ciphertext)
    if n == 0 or budget <= 0:
        return set(), [], []
    budget = min(budget, n)
    counts = Counter(ciphertext)
    first_position: Dict[str, int] = {}
    for index, char in enumerate(ciphertext):
        first_position.setdefault(char, index)

    ranked_symbols = sorted(counts, key=lambda char: (-counts[char], ord(char)))
    anchor_symbols = ranked_symbols[:budget]
    anchor_positions = [first_position[char] for char in anchor_symbols]
    selected = set(anchor_positions)

    needed = budget - len(selected)
    if needed > 0:
        digest = hashlib.sha256(episode_id.encode("utf-8")).digest()
        offset = int.from_bytes(digest[:8], "big") % n
        step = (int.from_bytes(digest[8:16], "big") % n) or 1
        while math.gcd(step, n) != 1:
            step = (step + 1) % n or 1
        for i in range(n):
            pos = (offset + i * step) % n
            if pos not in selected:
                selected.add(pos)
                needed -= 1
                if needed == 0:
                    break

    if len(selected) != budget:
        raise RuntimeError(f"Could not fill support budget for {episode_id}")
    return selected, anchor_positions, anchor_symbols


def make_task(
    episode: Mapping,
    ciphertext: str,
    plaintext: str,
    method: str,
    support_positions: Iterable[int],
    anchor_positions: Sequence[int],
    anchor_symbols: Sequence[str],
) -> Tuple[dict, dict]:
    ordered = sorted(set(support_positions))
    support_ciphertext = "".join(ciphertext[pos] for pos in ordered)
    support_plaintext = "".join(plaintext[pos] for pos in ordered)
    hidden_positions = [pos for pos in range(len(ciphertext)) if pos not in set(ordered)]

    task = {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "method": method,
        "ciphertext": ciphertext,
        "support_ciphertext": support_ciphertext,
        "support_plaintext": support_plaintext,
        "support_positions": ordered,
        "hidden_positions": hidden_positions,
        "anchor_positions": list(anchor_positions),
        "anchor_symbols": [ord(char) for char in anchor_symbols],
    }
    truth = {
        "plaintext": plaintext,
        "ciphertext": ciphertext,
        "hidden_positions": hidden_positions,
    }
    return task, truth


def predict_episode(task: Mapping) -> dict:
    """Worker sees only ciphertext and revealed support pairs, never hidden truth."""
    started = time.perf_counter()
    support_cipher = task["support_ciphertext"]
    support_plain = task["support_plaintext"]
    if len(support_cipher) != len(support_plain):
        raise ValueError(f"{task['episode_id']}: support lengths differ")

    mapping: Dict[str, str] = {}
    reverse: Dict[str, str] = {}
    for cipher_char, plain_char in zip(support_cipher, support_plain):
        if cipher_char in mapping and mapping[cipher_char] != plain_char:
            raise ValueError(f"{task['episode_id']}: inconsistent support mapping")
        if plain_char in reverse and reverse[plain_char] != cipher_char:
            raise ValueError(f"{task['episode_id']}: support is not bijective")
        mapping[cipher_char] = plain_char
        reverse[plain_char] = cipher_char

    uncovered = sorted(set(task["ciphertext"]) - set(mapping), key=ord)
    if uncovered:
        # Return a visibly incomplete decoding rather than guessing mappings.
        prediction = "".join(mapping.get(char, "\uFFFD") for char in task["ciphertext"])
    else:
        prediction = "".join(mapping[char] for char in task["ciphertext"])

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "method": task["method"],
        "prediction": prediction,
        "mapping": {str(ord(c)): ord(p) for c, p in mapping.items()},
        "known_symbols": len(mapping),
        "distinct_cipher_symbols": len(set(task["ciphertext"])),
        "uncovered_symbols": [ord(char) for char in uncovered],
        "support_characters": len(task["support_positions"]),
        "hidden_characters": len(task["hidden_positions"]),
        "support_positions": task["support_positions"],
        "anchor_positions": task["anchor_positions"],
        "anchor_symbols": task["anchor_symbols"],
        "runtime_seconds": time.perf_counter() - started,
    }


def evaluate_split(
    split: str,
    results: Sequence[Mapping],
    truths: Mapping[str, Mapping],
) -> dict:
    rows = []
    total_hidden = 0
    total_correct = 0
    total_support = 0
    total_chars = 0
    complete_keys = 0
    exact_episodes = 0
    for result in results:
        eid = result["episode_id"]
        truth = truths[eid]
        hidden = truth["hidden_positions"]
        plaintext = truth["plaintext"]
        prediction = result["prediction"]
        correct = sum(prediction[pos] == plaintext[pos] for pos in hidden)
        hidden_count = len(hidden)
        accuracy = correct / hidden_count if hidden_count else 1.0
        complete = not result["uncovered_symbols"]
        exact = correct == hidden_count
        total_hidden += hidden_count
        total_correct += correct
        total_support += result["support_characters"]
        total_chars += len(truth["ciphertext"])
        complete_keys += int(complete)
        exact_episodes += int(exact)
        rows.append({
            "episode_id": eid,
            "characters": len(truth["ciphertext"]),
            "distinct_cipher_symbols": result["distinct_cipher_symbols"],
            "support_characters": result["support_characters"],
            "support_fraction": result["support_characters"] / len(truth["ciphertext"]),
            "hidden_characters": hidden_count,
            "hidden_character_accuracy": accuracy,
            "complete_key_from_support": complete,
            "exact_hidden_plaintext": exact,
            "uncovered_symbols": result["uncovered_symbols"],
        })
    episode_count = len(results)
    fractions = [row["support_fraction"] for row in rows]
    return {
        "episodes": episode_count,
        "hidden_characters": total_hidden,
        "hidden_character_accuracy": total_correct / total_hidden if total_hidden else 1.0,
        "complete_key_episodes": complete_keys,
        "complete_key_rate": complete_keys / episode_count if episode_count else 0.0,
        "exact_hidden_plaintext_episodes": exact_episodes,
        "mean_support_characters": total_support / episode_count if episode_count else 0.0,
        "mean_support_fraction": sum(fractions) / len(fractions) if fractions else 0.0,
        "min_support_fraction": min(fractions) if fractions else 0.0,
        "max_support_fraction": max(fractions) if fractions else 0.0,
        "episode_metrics": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MB-3.11C minimum distributed support audit")
    parser.add_argument("--episodes", default=str(DATA / "episodes.jsonl"))
    parser.add_argument("--labels", default=str(DATA / "query_labels.jsonl"))
    parser.add_argument("--split", choices=("validation", "test", "benchmark", "all"), default="all")
    parser.add_argument("--fixed-fraction", type=float, default=0.07)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if not 0 < args.fixed_fraction < 1:
        raise ValueError("--fixed-fraction must be between 0 and 1")

    episodes_path = Path(args.episodes).expanduser().resolve()
    labels_path = Path(args.labels).expanduser().resolve()
    episodes = read_jsonl(episodes_path)
    label_rows = read_jsonl(labels_path)
    labels = {row["episode_id"]: row["query_plaintext"] for row in label_rows}
    if len(labels) != len(label_rows):
        raise ValueError("Duplicate episode IDs in query labels")

    if args.split == "all":
        selected_splits = [s for s in ("validation", "test", "benchmark")
                           if any(row["split"] == s for row in episodes)]
    else:
        selected_splits = [args.split]
    selected = [row for row in episodes if row["split"] in selected_splits]
    if not selected:
        raise RuntimeError(f"No episodes found for split selection: {selected_splits}")
    missing = {row["episode_id"] for row in selected} - set(labels)
    if missing:
        raise ValueError(f"Missing labels: {sorted(missing)[:8]}")

    print("=" * 108)
    print("MB-3.11C — MINIMUM DISTRIBUTED KNOWN-PLAINTEXT SUPPORT")
    print("=" * 108)
    print(f"Splits: {', '.join(selected_splits)}")
    print(f"Episodes: {len(selected)} | Workers: {args.workers}")
    print(f"Reference fixed support fraction: {args.fixed_fraction:.2%}")
    print("Minimum method: exactly one first-occurrence anchor per ciphertext symbol")
    print("Support selection reads ciphertext only: YES")
    print("Hidden plaintext passed to workers: NO")

    tasks_by_method = {
        "minimum_one_per_symbol": [],
        "fixed_fraction_distributed": [],
    }
    truths_by_method = {name: {} for name in tasks_by_method}

    for episode in selected:
        eid = episode["episode_id"]
        ciphertext, plaintext = join_episode_text(episode, labels)

        min_positions = minimum_anchor_positions(ciphertext)
        min_task, min_truth = make_task(
            episode, ciphertext, plaintext, "minimum_one_per_symbol",
            min_positions, sorted(min_positions),
            [ciphertext[pos] for pos in sorted(min_positions)],
        )

        budget = budget_for(len(ciphertext), args.fixed_fraction)
        fixed_positions, fixed_anchor_positions, fixed_anchor_symbols = exact_key_support_positions(
            ciphertext, eid, budget
        )
        fixed_task, fixed_truth = make_task(
            episode, ciphertext, plaintext, "fixed_fraction_distributed",
            fixed_positions, fixed_anchor_positions, fixed_anchor_symbols,
        )

        if not min_positions.issubset(fixed_positions):
            # The fixed strategy anchors every active symbol whenever its
            # budget is at least the active alphabet size. Fail loudly if not.
            raise RuntimeError(
                f"{eid}: fixed fraction {args.fixed_fraction:.2%} cannot cover all symbols; "
                f"needs {len(min_positions)} anchors for length {len(ciphertext)}"
            )
        tasks_by_method["minimum_one_per_symbol"].append(min_task)
        tasks_by_method["fixed_fraction_distributed"].append(fixed_task)
        truths_by_method["minimum_one_per_symbol"][eid] = min_truth
        truths_by_method["fixed_fraction_distributed"][eid] = fixed_truth

    all_tasks = (
        tasks_by_method["minimum_one_per_symbol"]
        + tasks_by_method["fixed_fraction_distributed"]
    )
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        all_results = list(pool.map(predict_episode, all_tasks))
    elapsed = time.perf_counter() - started

    results_by_method = {
        name: [] for name in tasks_by_method
    }
    for result in all_results:
        results_by_method[result["method"]].append(result)

    split_summaries = {}
    for split in selected_splits:
        split_summaries[split] = {}
        print(f"\n{split.upper()}")
        print(f"{'Method':34s} {'Hidden char':>12s} {'Complete key':>14s} {'Exact':>10s} {'Mean support':>14s} {'Max support':>12s}")
        for method in tasks_by_method:
            split_results = [r for r in results_by_method[method] if r["split"] == split]
            metrics = evaluate_split(split, split_results, truths_by_method[method])
            split_summaries[split][method] = metrics
            print(
                f"{method:34s} "
                f"{metrics['hidden_character_accuracy'] * 100:11.3f}% "
                f"{metrics['complete_key_episodes']:>5d}/{metrics['episodes']:<8d} "
                f"{metrics['exact_hidden_plaintext_episodes']:>4d}/{metrics['episodes']:<5d} "
                f"{metrics['mean_support_fraction'] * 100:13.3f}% "
                f"{metrics['max_support_fraction'] * 100:11.3f}%"
            )

    minimal_support_total = sum(r["support_characters"] for r in results_by_method["minimum_one_per_symbol"])
    fixed_support_total = sum(r["support_characters"] for r in results_by_method["fixed_fraction_distributed"])
    support_saved = fixed_support_total - minimal_support_total
    savings_fraction = support_saved / fixed_support_total if fixed_support_total else 0.0

    output = {
        "experiment": "MB-3.11C",
        "purpose": "test minimum distributed known-plaintext anchors against fixed-fraction MB-3.11B support",
        "split": args.split,
        "selected_splits": selected_splits,
        "fixed_fraction": args.fixed_fraction,
        "workers": args.workers,
        "support_selection_uses_plaintext": False,
        "hidden_plaintext_passed_to_workers": False,
        "protocol": "distributed_known_plaintext_across_full_ciphertext",
        "methods": list(tasks_by_method),
        "support_savings": {
            "minimum_anchor_positions_total": minimal_support_total,
            "fixed_fraction_positions_total": fixed_support_total,
            "positions_saved": support_saved,
            "fraction_of_fixed_support_saved": savings_fraction,
        },
        "summary": split_summaries,
        "episode_results": {
            method: results_by_method[method] for method in results_by_method
        },
        "runtime_seconds": elapsed,
    }

    output_path = Path(args.output).expanduser().resolve() if args.output else DATA / "mb311c_minimum_support_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=True)

    print("\n" + "=" * 108)
    print("MB-3.11C SUMMARY")
    print("=" * 108)
    print(f"Total anchor positions saved vs fixed {args.fixed_fraction:.2%}: {support_saved}")
    print(f"Support reduction: {savings_fraction * 100:.2f}%")
    print(f"Runtime: {elapsed:.2f}s")
    print(f"Results: {output_path}")
    print("MB-3.11C COMPLETE")


if __name__ == "__main__":
    main()
