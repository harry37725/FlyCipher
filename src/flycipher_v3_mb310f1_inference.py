#!/usr/bin/env python3
"""
MB-3.10F.1 — Controlled Support-Strategy Inference

Arms:
  A   Original 5% prefix
  B   Five distributed windows
  F2  Deterministic stratified positions

For each selector:
  1. Train MB-2.5 scoring model on that selector's TRAIN support samples.
  2. Train MB-3.3 boundary model on the same training support samples.
  3. Run one frozen MB-2.5 optimisation per evaluation episode.
  4. Run MB-3.4 global Hungarian assignment with boundary weight 0.0 and 0.08.
  5. Keep the complete ciphertext in original position order.
  6. Evaluate only positions not revealed as support.

Only selected support plaintext is passed to prediction workers.
Hidden plaintext remains in the parent process for post-prediction evaluation.

No query plaintext is used to choose support positions.
No nested parallelism. Default 4 workers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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
SRC = Path(__file__).resolve().parent

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from scipy.optimize import linear_sum_assignment

import flycipher_v3_mb25_punctuation as mb25
import flycipher_v3_mb33_structural_learning as mb33


STRATEGIES = (
    "A_prefix_05",
    "B_five_windows",
    "F2_stratified_positions",
)

BOUNDARY_ARMS = {
    "boundary_off": 0.0,
    "boundary_on": 0.08,
}

PUNCTUATION = (".", ",", ";", ":", "?", "!", "-", "'", "\n")

_WORKER_BASE = None
_WORKER_SCORERS = None


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}:{line_no}"
                    ) from exc
    return rows


def decode(ciphertext, mapping):
    try:
        return "".join(mapping[c] for c in ciphertext)
    except KeyError as exc:
        raise ValueError(
            f"Mapping does not cover ciphertext symbol {exc.args[0]!r}"
        ) from exc


def contiguous_training_runs(text, positions):
    """Return contiguous original-text segments; never join across gaps."""
    positions = sorted(positions)
    if not positions:
        return []

    runs = []
    start = previous = positions[0]

    for pos in positions[1:]:
        if pos != previous + 1:
            runs.append(text[start:previous + 1])
            start = pos
        previous = pos

    runs.append(text[start:previous + 1])
    return [run for run in runs if run]


def allocate_sizes(budget, count):
    count = min(count, budget)
    base, remainder = divmod(budget, count)
    return [base + (i < remainder) for i in range(count)]


def disjoint_windows(length, budget, count):
    """Construct exactly budget positions in disjoint contiguous windows."""
    if budget <= 0:
        return set()

    count = min(count, budget)
    sizes = allocate_sizes(budget, count)
    centres = [
        int((i + 0.5) * length / count)
        for i in range(count)
    ]

    selected = set()

    for size, desired in zip(sizes, centres):
        starts = range(max(1, length - size + 1))
        candidates = sorted(
            starts,
            key=lambda start: (abs(start + size // 2 - desired), start),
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
        raise RuntimeError(
            f"Window budget mismatch: {len(selected)} != {budget}"
        )

    return selected


def select_support(ciphertext, episode_id, strategy, budget):
    """
    Select positions using ciphertext length and episode ID only.

    No ciphertext character values, plaintext characters, labels,
    punctuation identities, or sentence boundaries are inspected.
    """
    n = len(ciphertext)

    if strategy == "A_prefix_05":
        positions = set(range(budget))

    elif strategy == "B_five_windows":
        positions = disjoint_windows(n, budget, 5)

    elif strategy == "F2_stratified_positions":
        digest = hashlib.sha256(
            episode_id.encode("utf-8")
        ).digest()

        positions = set()

        for i in range(budget):
            left = (i * n) // budget
            right = ((i + 1) * n) // budget

            if right <= left:
                raise RuntimeError("Empty stratification bin")

            offset = digest[i % len(digest)] % (right - left)
            positions.add(left + offset)

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    if len(positions) != budget:
        raise RuntimeError(
            f"{strategy}: selected {len(positions)}, expected {budget}"
        )

    if min(positions) < 0 or max(positions) >= n:
        raise RuntimeError(f"{strategy}: invalid support position")

    return positions


def prepare_episode(episode, query_plaintext, strategy, support_fraction):
    """
    Prepare the support/query split.

    query_plaintext is used here only to reveal the selected support labels.
    Hidden plaintext is not included in the returned prediction task.
    """
    episode_id = episode["episode_id"]

    ciphertext = (
        episode["support_ciphertext"]
        + episode["query_ciphertext"]
    )
    plaintext = (
        episode["support_plaintext"]
        + query_plaintext
    )

    if len(ciphertext) != len(plaintext):
        raise ValueError(f"{episode_id}: full text length mismatch")

    n = len(ciphertext)
    budget = max(1, round(n * support_fraction))
    budget = min(budget, n - 1) if n > 1 else n

    positions = select_support(
        ciphertext, episode_id, strategy, budget
    )
    ordered = sorted(positions)

    support_ciphertext = "".join(ciphertext[i] for i in ordered)
    support_plaintext = "".join(plaintext[i] for i in ordered)

    hidden_positions = [
        i for i in range(n) if i not in positions
    ]

    # Truth is kept separately in the parent process.
    evaluation_truth = {
        "plaintext": plaintext,
        "ciphertext": ciphertext,
        "hidden_positions": hidden_positions,
        "support_positions": ordered,
    }

    # Workers receive only revealed support plaintext and full ciphertext.
    task = {
        "episode_id": episode_id,
        "split": episode["split"],
        "ciphertext": ciphertext,
        "support_ciphertext": support_ciphertext,
        "support_plaintext": support_plaintext,
        "support_positions": ordered,
        "hidden_positions": hidden_positions,
    }

    return task, evaluation_truth


def build_training_texts(train_episodes, labels, strategy, support_fraction):
    """
    Build language-model training material from selected training support only.

    Scattered positions are split into contiguous original-text runs so
    characters separated by hidden gaps are not treated as adjacent.
    """
    training_texts = []
    selected_characters = 0
    selected_runs = 0

    for episode in train_episodes:
        eid = episode["episode_id"]
        if eid not in labels:
            raise ValueError(f"Missing training label: {eid}")

        ciphertext = (
            episode["support_ciphertext"]
            + episode["query_ciphertext"]
        )
        plaintext = (
            episode["support_plaintext"]
            + labels[eid]
        )

        if len(ciphertext) != len(plaintext):
            raise ValueError(f"{eid}: training length mismatch")

        n = len(ciphertext)
        budget = max(1, round(n * support_fraction))
        budget = min(budget, n - 1) if n > 1 else n

        positions = select_support(
            ciphertext, eid, strategy, budget
        )

        runs = contiguous_training_runs(plaintext, positions)
        training_texts.extend(runs)
        selected_characters += len(positions)
        selected_runs += len(runs)

    if not training_texts:
        raise RuntimeError("No training support text was generated")

    return training_texts, {
        "training_episodes": len(train_episodes),
        "training_support_characters": selected_characters,
        "training_contiguous_runs": selected_runs,
        "training_text_characters": sum(map(len, training_texts)),
    }


def initialise_worker(training_texts, boundary_alpha):
    global _WORKER_BASE, _WORKER_SCORERS

    _WORKER_BASE = mb25.StructuralConstraintModel(
        training_texts, alpha=0.15
    )

    boundary = mb33.StructuralBoundaryModel(
        training_texts, alpha=boundary_alpha
    )

    _WORKER_SCORERS = {
        name: mb33.MB33ScoringModel(
            _WORKER_BASE,
            boundary,
            weight,
        )
        for name, weight in BOUNDARY_ARMS.items()
    }


def valid_bijection(mapping, known):
    return (
        all(mapping.get(k) == v for k, v in known.items())
        and len(mapping) == len(set(mapping.values()))
    )


def build_assignment(ciphertext, known, baseline_mapping, scorer):
    """
    MB-3.0/3.4-style rectangular Hungarian assignment.

    Each matrix entry is the full-text score change from assigning one
    unknown cipher symbol to one currently unused plaintext symbol.
    """
    unknown = sorted(
        set(ciphertext) - set(known),
        key=ord,
    )
    available = sorted(
        set(mb25.ALPHABET) - set(known.values()),
        key=ord,
    )

    if len(unknown) > len(available):
        raise RuntimeError("Insufficient unused plaintext symbols")

    if not valid_bijection(baseline_mapping, known):
        raise RuntimeError("Baseline mapping violates fixed support/bijection")

    baseline_decoded = decode(ciphertext, baseline_mapping)
    baseline_score, _ = scorer.score(baseline_decoded)

    if not unknown:
        return dict(baseline_mapping), {
            "accepted": False,
            "reason": "no_unknown_symbols",
            "score_delta": 0.0,
            "changed_symbols": 0,
            "assignment_rows": 0,
        }

    matrix = np.zeros((len(unknown), len(available)), dtype=np.float64)

    positions_by_symbol = {
        symbol: [
            i for i, char in enumerate(ciphertext)
            if char == symbol
        ]
        for symbol in unknown
    }

    for row, cipher_symbol in enumerate(unknown):
        positions = positions_by_symbol[cipher_symbol]

        for col, plain_symbol in enumerate(available):
            trial = list(baseline_decoded)

            for pos in positions:
                trial[pos] = plain_symbol

            trial_score, _ = scorer.score("".join(trial))
            matrix[row, col] = trial_score - baseline_score

    row_indices, col_indices = linear_sum_assignment(-matrix)

    proposed = dict(baseline_mapping)

    for row, col in zip(row_indices, col_indices):
        proposed[unknown[row]] = available[col]

    if not valid_bijection(proposed, known):
        raise RuntimeError("Hungarian assignment broke bijection")

    proposed_decoded = decode(ciphertext, proposed)
    proposed_score, _ = scorer.score(proposed_decoded)

    accepted = proposed_score > baseline_score + 1e-12
    final_mapping = proposed if accepted else dict(baseline_mapping)
    final_score = proposed_score if accepted else baseline_score

    changed = sum(
        proposed.get(symbol) != baseline_mapping.get(symbol)
        for symbol in unknown
    )

    return final_mapping, {
        "accepted": accepted,
        "reason": "higher_full_text_score" if accepted else "regression_guard",
        "baseline_score": baseline_score,
        "assignment_score": proposed_score,
        "final_score": final_score,
        "score_delta": final_score - baseline_score,
        "changed_symbols": changed,
        "assignment_rows": len(row_indices),
        "unknown_symbols": len(unknown),
        "bijection_valid": valid_bijection(final_mapping, known),
    }


def predict_episode(task):
    if _WORKER_BASE is None or _WORKER_SCORERS is None:
        raise RuntimeError("Worker models were not initialised")

    started = time.perf_counter()

    known = mb25.build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    if len(known) != len(set(task["support_ciphertext"])):
        raise RuntimeError(
            f"{task['episode_id']}: support mapping inconsistency"
        )

    # Full ciphertext is scored in its original order. Known support mappings
    # are fixed, even though their positions are interspersed.
    baseline_mapping, baseline_score, baseline_parts = mb25.optimise(
        task["ciphertext"],
        known,
        _WORKER_BASE,
        task["iterations"],
        task["restarts"],
        task["seed"],
    )

    if not valid_bijection(baseline_mapping, known):
        raise RuntimeError("MB-2.5 baseline mapping is invalid")

    predictions = {
        "mb25_baseline": decode(task["ciphertext"], baseline_mapping)
    }

    mappings = {
        "mb25_baseline": {
            str(ord(k)): ord(v)
            for k, v in baseline_mapping.items()
        }
    }

    diagnostics = {
        "mb25_baseline": {
            "score": baseline_score,
            "score_components": baseline_parts,
            "bijection_valid": valid_bijection(baseline_mapping, known),
        }
    }

    for arm_name, scorer in _WORKER_SCORERS.items():
        final_mapping, assignment_info = build_assignment(
            task["ciphertext"],
            known,
            baseline_mapping,
            scorer,
        )

        if not valid_bijection(final_mapping, known):
            raise RuntimeError(f"{arm_name}: invalid final mapping")

        predictions[arm_name] = decode(
            task["ciphertext"], final_mapping
        )
        mappings[arm_name] = {
            str(ord(k)): ord(v)
            for k, v in final_mapping.items()
        }
        diagnostics[arm_name] = assignment_info

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "known_mapping": {
            str(ord(k)): ord(v) for k, v in known.items()
        },
        "known_symbol_count": len(known),
        "support_characters": len(task["support_positions"]),
        "hidden_characters": len(task["hidden_positions"]),
        "predictions": predictions,
        "mappings": mappings,
        "diagnostics": diagnostics,
        "runtime_seconds": time.perf_counter() - started,
    }


def decode_mapping(raw):
    return {chr(int(k)): chr(int(v)) for k, v in raw.items()}


def true_mapping(ciphertext, plaintext, episode_id):
    mapping = {}
    reverse = {}

    for c, p in zip(ciphertext, plaintext):
        if c in mapping and mapping[c] != p:
            raise ValueError(f"{episode_id}: inconsistent cipher mapping")
        if p in reverse and reverse[p] != c:
            raise ValueError(f"{episode_id}: truth is not bijective")

        mapping[c] = p
        reverse[p] = c

    return mapping


def evaluate_arm(predictions, truths, arm_name):
    total_chars = correct_chars = 0
    unseen_chars = unseen_correct_chars = 0
    unseen_symbols = unseen_correct_symbols = 0
    exact_episodes = 0
    punctuation = Counter()
    punctuation_correct = Counter()
    episode_rows = []

    for result in predictions:
        eid = result["episode_id"]
        truth_data = truths[eid]

        plaintext = truth_data["plaintext"]
        ciphertext = truth_data["ciphertext"]
        hidden = truth_data["hidden_positions"]

        prediction = result["predictions"][arm_name]
        mapping = decode_mapping(result["mappings"][arm_name])
        known = decode_mapping(result["known_mapping"])

        if len(prediction) != len(plaintext):
            raise ValueError(f"{eid}: prediction length mismatch")

        actual_mapping = true_mapping(ciphertext, plaintext, eid)

        hidden_correct = 0
        unseen_position_count = 0
        unseen_position_correct = 0

        for pos in hidden:
            correct = prediction[pos] == plaintext[pos]
            hidden_correct += int(correct)

            if ciphertext[pos] not in known:
                unseen_position_count += 1
                unseen_position_correct += int(correct)

        hidden_count = len(hidden)
        hidden_accuracy = (
            hidden_correct / hidden_count if hidden_count else 1.0
        )
        unseen_character_accuracy = (
            unseen_position_correct / unseen_position_count
            if unseen_position_count else 1.0
        )

        unknown_cipher_symbols = set(ciphertext) - set(known)
        correct_symbol_count = 0

        for cipher_symbol in unknown_cipher_symbols:
            is_correct = mapping.get(cipher_symbol) == actual_mapping[cipher_symbol]
            correct_symbol_count += int(is_correct)

        mapping_accuracy = (
            correct_symbol_count / len(unknown_cipher_symbols)
            if unknown_cipher_symbols else 1.0
        )

        for cipher_symbol in unknown_cipher_symbols:
            true_plain = actual_mapping[cipher_symbol]
            if true_plain in PUNCTUATION:
                punctuation[true_plain] += 1
                if mapping.get(cipher_symbol) == true_plain:
                    punctuation_correct[true_plain] += 1

        exact = all(
            prediction[pos] == plaintext[pos]
            for pos in hidden
        )

        total_chars += hidden_count
        correct_chars += hidden_correct
        unseen_chars += unseen_position_count
        unseen_correct_chars += unseen_position_correct
        unseen_symbols += len(unknown_cipher_symbols)
        unseen_correct_symbols += correct_symbol_count
        exact_episodes += int(exact)

        episode_rows.append({
            "episode_id": eid,
            "hidden_character_accuracy": hidden_accuracy,
            "unseen_character_accuracy": unseen_character_accuracy,
            "unseen_mapping_accuracy": mapping_accuracy,
            "hidden_characters": hidden_count,
            "unseen_characters": unseen_position_count,
            "unseen_symbols": len(unknown_cipher_symbols),
            "correct_unseen_symbols": correct_symbol_count,
            "exact_hidden_plaintext": exact,
        })

    return {
        "episodes": len(predictions),
        "hidden_characters": total_chars,
        "hidden_character_accuracy": (
            correct_chars / total_chars if total_chars else 0.0
        ),
        "unseen_characters": unseen_chars,
        "unseen_character_accuracy": (
            unseen_correct_chars / unseen_chars if unseen_chars else 0.0
        ),
        "unseen_symbols": unseen_symbols,
        "unseen_mapping_accuracy": (
            unseen_correct_symbols / unseen_symbols
            if unseen_symbols else 0.0
        ),
        "exact_hidden_plaintext_episodes": exact_episodes,
        "punctuation_mapping": {
            repr(symbol): {
                "correct": punctuation_correct[symbol],
                "total": punctuation[symbol],
                "accuracy": (
                    punctuation_correct[symbol] / punctuation[symbol]
                    if punctuation[symbol] else None
                ),
            }
            for symbol in PUNCTUATION
            if punctuation[symbol]
        },
        "episode_metrics": episode_rows,
    }


def paired_comparison(strategy_metrics, baseline_strategy="A_prefix_05"):
    output = {}

    for strategy, arms in strategy_metrics.items():
        if strategy == baseline_strategy:
            continue

        output[strategy] = {}

        for arm_name, metrics in arms.items():
            base_rows = {
                row["episode_id"]: row
                for row in strategy_metrics[baseline_strategy][arm_name][
                    "episode_metrics"
                ]
            }

            improved = regressed = unchanged = 0
            deltas = []

            for row in metrics["episode_metrics"]:
                base = base_rows[row["episode_id"]]
                delta = (
                    row["unseen_mapping_accuracy"]
                    - base["unseen_mapping_accuracy"]
                )
                deltas.append(delta)

                if delta > 1e-12:
                    improved += 1
                elif delta < -1e-12:
                    regressed += 1
                else:
                    unchanged += 1

            output[strategy][arm_name] = {
                "improved_episodes": improved,
                "regressed_episodes": regressed,
                "unchanged_episodes": unchanged,
                "mean_unseen_mapping_delta": (
                    sum(deltas) / len(deltas) if deltas else 0.0
                ),
            }

    return output


def run_strategy(
    strategy,
    train_episodes,
    train_labels,
    eval_episodes,
    eval_labels,
    workers,
    support_fraction,
    iterations,
    restarts,
    seed,
    boundary_alpha,
):
    training_texts, training_info = build_training_texts(
        train_episodes,
        train_labels,
        strategy,
        support_fraction,
    )

    tasks = []
    truths = {}

    for index, episode in enumerate(eval_episodes):
        eid = episode["episode_id"]
        task, truth = prepare_episode(
            episode,
            eval_labels[eid],
            strategy,
            support_fraction,
        )

        task["iterations"] = iterations
        task["restarts"] = restarts
        task["seed"] = seed + index * 1009

        tasks.append(task)
        truths[eid] = truth

    print(f"\n{'=' * 96}")
    print(f"STRATEGY: {strategy}")
    print("=" * 96)
    print(f"Training support characters: {training_info['training_support_characters']}")
    print(f"Training contiguous runs: {training_info['training_contiguous_runs']}")
    print(f"Evaluation episodes: {len(tasks)}")
    print(f"Workers: {workers}")
    print(f"Iterations/restarts: {iterations}/{restarts}")

    started = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialise_worker,
        initargs=(training_texts, boundary_alpha),
    ) as pool:
        predictions = list(pool.map(predict_episode, tasks))

    elapsed = time.perf_counter() - started

    arms = ["mb25_baseline", "boundary_off", "boundary_on"]
    metrics = {
        arm: evaluate_arm(predictions, truths, arm)
        for arm in arms
    }

    return {
        "strategy": strategy,
        "training": training_info,
        "metrics": metrics,
        "predictions": predictions,
        "runtime_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        default=str(DATA / "episodes.jsonl"),
    )
    parser.add_argument(
        "--labels",
        default=str(DATA / "query_labels.jsonl"),
    )
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--support-fraction", type=float, default=0.05)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--boundary-alpha", type=float, default=0.5)
    parser.add_argument("--boundary-weight", type=float, default=0.08)
    parser.add_argument(
        "--output",
        default=None,
    )
    args = parser.parse_args()

    if not 0 < args.support_fraction < 1:
        raise ValueError("Support fraction must be between 0 and 1")

    # The frozen MB-3.4 boundary arm uses weight 0.08.
    if abs(args.boundary_weight - 0.08) > 1e-12:
        raise ValueError(
            "Primary MB-3.10F.1 freezes MB-3.4 boundary weight at 0.08"
        )

    episodes = read_jsonl(args.episodes)
    labels = read_jsonl(args.labels)
    label_map = {row["episode_id"]: row["query_plaintext"] for row in labels}

    train_episodes = [
        row for row in episodes if row["split"] == "train"
    ]
    eval_episodes = [
        row for row in episodes if row["split"] == args.split
    ]

    if not train_episodes or not eval_episodes:
        raise RuntimeError("Training or evaluation split is empty")

    required_ids = {
        row["episode_id"] for row in train_episodes + eval_episodes
    }
    missing = required_ids - set(label_map)
    if missing:
        raise ValueError(f"Missing query labels: {sorted(missing)[:5]}")

    print("=" * 104)
    print("MB-3.10F.1 — CONTROLLED SUPPORT-STRATEGY INFERENCE")
    print("=" * 104)
    print(f"Evaluation split: {args.split}")
    print(f"Training episodes: {len(train_episodes)}")
    print(f"Evaluation episodes: {len(eval_episodes)}")
    print(f"Workers: {args.workers}")
    print(f"Support fraction: {args.support_fraction:.1%}")
    print(f"MB-2.5 iterations/restarts: {args.iterations}/{args.restarts}")
    print(f"MB-3.3 boundary alpha: {args.boundary_alpha}")
    print(f"MB-3.4 boundary weight: {args.boundary_weight}")
    print("Training text: selected TRAIN support positions only")
    print("Prediction input: complete ciphertext, original order")
    print("Evaluation: hidden positions only")
    print("Hidden query plaintext passed to workers: NO")
    print("Dataset modification: NONE")

    all_results = {}

    for strategy in STRATEGIES:
        all_results[strategy] = run_strategy(
            strategy=strategy,
            train_episodes=train_episodes,
            train_labels=label_map,
            eval_episodes=eval_episodes,
            eval_labels=label_map,
            workers=args.workers,
            support_fraction=args.support_fraction,
            iterations=args.iterations,
            restarts=args.restarts,
            seed=args.seed,
            boundary_alpha=args.boundary_alpha,
        )

    strategy_metrics = {
        strategy: result["metrics"]
        for strategy, result in all_results.items()
    }

    paired = {}
    for arm in ("mb25_baseline", "boundary_off", "boundary_on"):
        arm_metrics = {
            strategy: {arm: metrics[arm]}
            for strategy, metrics in strategy_metrics.items()
        }
        paired[arm] = paired_comparison(arm_metrics)

    output = {
        "experiment": "MB-3.10F.1",
        "split": args.split,
        "support_fraction": args.support_fraction,
        "strategies": list(STRATEGIES),
        "boundary_weights": BOUNDARY_ARMS,
        "baseline_iterations": args.iterations,
        "baseline_restarts": args.restarts,
        "seed": args.seed,
        "boundary_alpha": args.boundary_alpha,
        "training_uses_selected_support_only": True,
        "hidden_plaintext_passed_to_workers": False,
        "full_ciphertext_order_preserved": True,
        "hidden_positions_only_evaluation": True,
        "dataset_modified": False,
        "strategies_results": all_results,
        "paired_comparison_vs_prefix": paired,
    }

    if args.output:
        out = Path(args.output)
    else:
        out = DATA / f"mb310f1_inference_{args.split}.json"

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=True)

    print("\n" + "=" * 104)
    print(f"MB-3.10F.1 SUMMARY — {args.split.upper()}")
    print("=" * 104)

    print(
        f"{'Strategy':27s} {'Model arm':17s} "
        f"{'Hidden char':>12s} {'Unseen char':>12s} "
        f"{'Unseen map':>12s} {'Exact':>9s}"
    )

    for strategy in STRATEGIES:
        for arm in ("mb25_baseline", "boundary_off", "boundary_on"):
            m = all_results[strategy]["metrics"][arm]
            print(
                f"{strategy:27s} {arm:17s} "
                f"{100*m['hidden_character_accuracy']:11.3f}% "
                f"{100*m['unseen_character_accuracy']:11.3f}% "
                f"{100*m['unseen_mapping_accuracy']:11.3f}% "
                f"{m['exact_hidden_plaintext_episodes']:3d}/"
                f"{m['episodes']:<5d}"
            )

    print("\nPaired unseen-mapping comparison vs A:")
    for arm, comparisons in paired.items():
        print(f"\n{arm}")
        for strategy, values in comparisons.items():
            for _, stats in values.items():
                print(
                    f"  {strategy}: "
                    f"+{stats['improved_episodes']} / "
                    f"-{stats['regressed_episodes']} / "
                    f"={stats['unchanged_episodes']} | "
                    f"mean delta="
                    f"{100*stats['mean_unseen_mapping_delta']:+.3f} pp"
                )

    print(f"\nResults saved: {out.resolve()}")
    print("MB-3.10F.1 COMPLETE")


if __name__ == "__main__":
    main()
