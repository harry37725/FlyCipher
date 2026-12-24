#!/usr/bin/env python3
"""
FlyCipher MB-3.4 — Controlled Boundary Ablation and Candidate Diagnostics

A: MB-3.0-style assignment, boundary weight 0.
B: MB-3.3-style assignment, boundary weight configurable (default 0.08).

Both variants use exactly the same MB-2.5 baseline mapping per episode.
Full candidate matrices are retained for post-prediction diagnostics.
Query labels are loaded only after all predictions finish.

Episode-level multiprocessing; default four workers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment

import flycipher_v3_mb25_punctuation as mb25
import flycipher_v3_mb30_global_assignment as mb30
import flycipher_v3_mb33_structural_learning as mb33


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

_WORKER_BASE_MODEL = None
_WORKER_OFF_MODEL = None
_WORKER_ON_MODEL = None


# ============================================================
# WORKER INITIALISATION
# ============================================================

def initialise_worker(training_texts, boundary_weight, boundary_alpha):
    global _WORKER_BASE_MODEL
    global _WORKER_OFF_MODEL
    global _WORKER_ON_MODEL

    _WORKER_BASE_MODEL = mb25.StructuralConstraintModel(training_texts)

    boundary_model = mb33.StructuralBoundaryModel(
        training_texts,
        alpha=boundary_alpha,
    )

    _WORKER_OFF_MODEL = mb33.MB33ScoringModel(
        _WORKER_BASE_MODEL,
        boundary_model,
        0.0,
    )

    _WORKER_ON_MODEL = mb33.MB33ScoringModel(
        _WORKER_BASE_MODEL,
        boundary_model,
        boundary_weight,
    )


# ============================================================
# CANDIDATE MATRIX WITH FORENSIC RETENTION
# ============================================================

def build_assignment_with_matrix(query, known, baseline_mapping, model):
    """
    Construct the same unary candidate matrix used by MB-3.0.

    Additionally retain every candidate score delta so that the
    true candidate can be ranked after predictions are complete.
    """

    unknown = sorted(set(query) - set(known))
    used_plain = set(known.values())

    available = [
        p for p in mb25.ALPHABET
        if p not in used_plain
    ]

    if len(unknown) > len(available):
        raise ValueError(
            "More unknown ciphertext symbols than available plaintext candidates."
        )

    baseline = dict(baseline_mapping)
    baseline_plaintext = mb30.decode(query, baseline)
    baseline_score, baseline_components = model.score(baseline_plaintext)

    if not unknown:
        return dict(known), {
            "matrix_shape": [0, len(available)],
            "candidate_evaluations": 0,
            "assignment_score": baseline_score,
            "assignment_score_delta": 0.0,
            "assignment_components": baseline_components,
            "unknown_cipher_ordinals": [],
            "candidate_plain_ordinals": [ord(p) for p in available],
            "candidate_score_deltas": [],
        }

    matrix = np.empty(
        (len(unknown), len(available)),
        dtype=np.float64,
    )

    evaluations = 0

    for i, cipher_symbol in enumerate(unknown):
        original = baseline[cipher_symbol]

        for j, plain_symbol in enumerate(available):
            if plain_symbol == original:
                candidate_score = baseline_score
            else:
                candidate = dict(baseline)
                candidate[cipher_symbol] = plain_symbol

                candidate_score, _ = model.score(
                    mb30.decode(query, candidate)
                )
                evaluations += 1

            matrix[i, j] = candidate_score - baseline_score

    rows, cols = linear_sum_assignment(-matrix)

    assigned = dict(known)

    for row, col in zip(rows.tolist(), cols.tolist()):
        assigned[unknown[row]] = available[col]

    if len(set(assigned.values())) != len(assigned):
        raise RuntimeError("Hungarian assignment is not bijective.")

    assigned_score, assigned_components = model.score(
        mb30.decode(query, assigned)
    )

    info = {
        "matrix_shape": [len(unknown), len(available)],
        "candidate_evaluations": evaluations,
        "assignment_score": assigned_score,
        "assignment_score_delta": assigned_score - baseline_score,
        "assignment_components": assigned_components,

        # Rows and columns correspond exactly to the stored matrix.
        "unknown_cipher_ordinals": [ord(c) for c in unknown],
        "candidate_plain_ordinals": [ord(p) for p in available],
        "candidate_score_deltas": matrix.tolist(),
    }

    return assigned, info


# ============================================================
# EPISODE PREDICTION
# ============================================================

def predict_episode(task):
    if (
        _WORKER_BASE_MODEL is None
        or _WORKER_OFF_MODEL is None
        or _WORKER_ON_MODEL is None
    ):
        raise RuntimeError("Worker models were not initialised.")

    started = time.perf_counter()

    query = task["query_ciphertext"]

    known = mb25.build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    # One baseline optimisation, shared by both experimental arms.
    (
        baseline_mapping,
        baseline_base_score,
        baseline_base_parts,
    ) = mb25.optimise(
        query,
        known,
        _WORKER_BASE_MODEL,
        task["baseline_iterations"],
        task["baseline_restarts"],
        task["seed"],
    )

    results = {}

    for arm, model in (
        ("A", _WORKER_OFF_MODEL),
        ("B", _WORKER_ON_MODEL),
    ):
        baseline_score, baseline_parts = model.score(
            mb30.decode(query, baseline_mapping)
        )

        assigned_mapping, assignment_info = (
            build_assignment_with_matrix(
                query,
                known,
                baseline_mapping,
                model,
            )
        )

        assigned_score, assigned_parts = model.score(
            mb30.decode(query, assigned_mapping)
        )

        # Same regression protection as MB-3.3.
        if assigned_score > baseline_score:
            chosen_mapping = dict(assigned_mapping)
            chosen_score = assigned_score
            chosen_parts = assigned_parts
            chosen_method = "global_assignment"
        else:
            chosen_mapping = dict(baseline_mapping)
            chosen_score = baseline_score
            chosen_parts = baseline_parts
            chosen_method = "baseline_retained"

        if len(set(chosen_mapping.values())) != len(chosen_mapping):
            raise RuntimeError(
                f"{task['episode_id']}: arm {arm} mapping is not bijective."
            )

        for cipher_symbol, plain_symbol in known.items():
            if chosen_mapping.get(cipher_symbol) != plain_symbol:
                raise RuntimeError(
                    f"{task['episode_id']}: arm {arm} changed support mapping."
                )

        results[arm] = {
            "baseline_prediction": mb30.decode(
                query,
                baseline_mapping,
            ),
            "prediction": mb30.decode(
                query,
                chosen_mapping,
            ),
            "baseline_mapping": {
                str(ord(c)): ord(p)
                for c, p in baseline_mapping.items()
            },
            "assignment_mapping": {
                str(ord(c)): ord(p)
                for c, p in assigned_mapping.items()
            },
            "mapping": {
                str(ord(c)): ord(p)
                for c, p in chosen_mapping.items()
            },
            "baseline_score": baseline_score,
            "assignment_score": assigned_score,
            "score": chosen_score,
            "score_components": chosen_parts,
            "assignment": assignment_info,
            "chosen_method": chosen_method,
        }

    return {
        "episode_id": task["episode_id"],
        "query_ciphertext": query,
        "known_mapping": {
            str(ord(c)): ord(p)
            for c, p in known.items()
        },
        "unseen_mask": [
            c not in known for c in query
        ],
        "baseline_base_score": baseline_base_score,
        "baseline_base_components": baseline_base_parts,
        "arms": results,
        "runtime_seconds": time.perf_counter() - started,
    }


# ============================================================
# POST-PREDICTION FORENSICS
# ============================================================

def candidate_rank_for_symbol(assignment_info, cipher_symbol, true_plain):
    cipher_ord = ord(cipher_symbol)
    true_ord = ord(true_plain)

    row_ordinals = assignment_info["unknown_cipher_ordinals"]
    candidate_ordinals = assignment_info["candidate_plain_ordinals"]
    matrix = assignment_info["candidate_score_deltas"]

    if cipher_ord not in row_ordinals or true_ord not in candidate_ordinals:
        return None

    row_index = row_ordinals.index(cipher_ord)
    true_index = candidate_ordinals.index(true_ord)

    scores = matrix[row_index]
    true_score = scores[true_index]

    # Competition rank: one plus the number of strictly higher scores.
    rank = 1 + sum(score > true_score for score in scores)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda j: (-scores[j], candidate_ordinals[j]),
    )

    top_candidates = [
        {
            "plaintext": repr(chr(candidate_ordinals[j])),
            "plaintext_ordinal": candidate_ordinals[j],
            "score_delta": scores[j],
        }
        for j in ranked_indices[:5]
    ]

    return {
        "true_candidate_rank": rank,
        "true_candidate_score_delta": true_score,
        "top_candidates": top_candidates,
    }


def attach_forensics(predictions, labels):
    symbol_summary = Counter()
    episode_summary = {
        "A_correct": 0,
        "B_correct": 0,
        "A_to_B_improved": 0,
        "A_to_B_damaged": 0,
        "unchanged": 0,
    }

    detailed = []

    for item in predictions:
        eid = item["episode_id"]
        query = item["query_ciphertext"]
        truth = labels[eid]

        truth_mapping = mb30.make_truth_mapping(query, truth)

        arm_a = item["arms"]["A"]
        arm_b = item["arms"]["B"]

        mapping_a = arm_a["mapping"]
        mapping_b = arm_b["mapping"]

        unseen_symbols = sorted(set(query) - {
            chr(int(k)) for k in item["known_mapping"]
        })

        episode_a = 0
        episode_b = 0

        symbol_rows = []

        for cipher_symbol in unseen_symbols:
            true_plain = truth_mapping[cipher_symbol]
            key = str(ord(cipher_symbol))

            correct_a = mapping_a.get(key) == ord(true_plain)
            correct_b = mapping_b.get(key) == ord(true_plain)

            episode_a += int(correct_a)
            episode_b += int(correct_b)

            symbol_summary[(true_plain, "A")] += int(correct_a)
            symbol_summary[(true_plain, "B")] += int(correct_b)

            rank_a = candidate_rank_for_symbol(
                arm_a["assignment"],
                cipher_symbol,
                true_plain,
            )
            rank_b = candidate_rank_for_symbol(
                arm_b["assignment"],
                cipher_symbol,
                true_plain,
            )

            symbol_rows.append({
                "ciphertext_symbol": repr(cipher_symbol),
                "ciphertext_ordinal": ord(cipher_symbol),
                "true_plaintext_symbol": repr(true_plain),
                "true_plaintext_ordinal": ord(true_plain),
                "A_correct": correct_a,
                "B_correct": correct_b,
                "A_selected": repr(chr(mapping_a[key])),
                "B_selected": repr(chr(mapping_b[key])),
                "A_candidate": rank_a,
                "B_candidate": rank_b,
            })

        if episode_a > episode_b:
            episode_summary["A_correct"] += episode_a
            episode_summary["B_correct"] += episode_b
            episode_summary["A_to_B_damaged"] += 1
        elif episode_b > episode_a:
            episode_summary["A_correct"] += episode_a
            episode_summary["B_correct"] += episode_b
            episode_summary["A_to_B_improved"] += 1
        else:
            episode_summary["A_correct"] += episode_a
            episode_summary["B_correct"] += episode_b
            episode_summary["unchanged"] += 1

        detailed.append({
            "episode_id": eid,
            "A_correct_unseen_mappings": episode_a,
            "B_correct_unseen_mappings": episode_b,
            "net_change": episode_b - episode_a,
            "symbols": symbol_rows,
        })

    per_symbol = []

    all_symbols = sorted(
        {symbol for symbol, arm in symbol_summary},
        key=ord,
    )

    for symbol in all_symbols:
        a = symbol_summary[(symbol, "A")]
        b = symbol_summary[(symbol, "B")]

        per_symbol.append({
            "plaintext_symbol": repr(symbol),
            "plaintext_ordinal": ord(symbol),
            "A_correct": a,
            "B_correct": b,
            "change": b - a,
        })

    return {
        "episode_comparison": episode_summary,
        "per_symbol_correct_mapping_counts": per_symbol,
        "episode_details": detailed,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "benchmark"),
        default="train",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--baseline-iterations", type=int, default=1200)
    parser.add_argument("--baseline-restarts", type=int, default=2)
    parser.add_argument("--boundary-weight", type=float, default=0.08)
    parser.add_argument("--boundary-alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb34_boundary_ablation_results.json",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.baseline_iterations < 1:
        parser.error("--baseline-iterations must be positive")
    if args.baseline_restarts < 1:
        parser.error("--baseline-restarts must be positive")
    if args.boundary_weight < 0:
        parser.error("--boundary-weight cannot be negative")
    if args.boundary_alpha <= 0:
        parser.error("--boundary-alpha must be positive")

    episodes = mb25.read_jsonl(args.episodes)

    # The learned models use training support plaintext only.
    training_texts = [
        row["support_plaintext"]
        for row in episodes
        if row["split"] == "train"
    ]

    selected = [
        row for row in episodes
        if row["split"] == args.split
    ]

    if args.limit:
        selected = selected[:args.limit]

    if not training_texts:
        raise ValueError("No training support plaintext found.")
    if not selected:
        raise ValueError(f"No episodes found for split={args.split}")

    tasks = []

    for index, row in enumerate(selected):
        for field in (
            "support_ciphertext",
            "support_plaintext",
            "query_ciphertext",
        ):
            mb25.validate_ascii(row[field], field)

        tasks.append({
            "episode_id": row["episode_id"],
            "support_ciphertext": row["support_ciphertext"],
            "support_plaintext": row["support_plaintext"],
            "query_ciphertext": row["query_ciphertext"],
            "baseline_iterations": args.baseline_iterations,
            "baseline_restarts": args.baseline_restarts,
            "seed": args.seed + index * 1009,
        })

    print("=" * 76)
    print("FLYCIPHER MB-3.4 — CONTROLLED BOUNDARY ABLATION")
    print("=" * 76)
    print(f"Split: {args.split}")
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Arm A boundary weight: 0.0")
    print(f"Arm B boundary weight: {args.boundary_weight}")
    print(f"Boundary alpha: {args.boundary_alpha}")
    print("Shared baseline optimiser: yes")
    print("Query labels available during prediction: no")
    print()

    predictions = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(
            training_texts,
            args.boundary_weight,
            args.boundary_alpha,
        ),
    ) as pool:
        futures = {
            pool.submit(predict_episode, task): task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):
            item = future.result()
            predictions.append(item)

            a = item["arms"]["A"]
            b = item["arms"]["B"]

            print(
                f"{item['episode_id']} | "
                f"A={a['chosen_method']} "
                f"B={b['chosen_method']} | "
                f"A score={a['score']:.5f} "
                f"B score={b['score']:.5f} | "
                f"{item['runtime_seconds']:.1f}s"
            )

    predictions.sort(key=lambda x: x["episode_id"])

    # --------------------------------------------------------
    # Query labels are loaded only after all predictions finish.
    # --------------------------------------------------------

    print("\nPhase 2: predictions complete.")
    print("Loading query labels for post-prediction evaluation.")

    label_rows = mb25.read_jsonl(args.labels)
    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    missing = [
        item["episode_id"]
        for item in predictions
        if item["episode_id"] not in labels
    ]

    if missing:
        raise ValueError(
            f"Missing query labels for {len(missing)} episodes: {missing[:5]}"
        )

    eval_a = []
    eval_b = []

    for item in predictions:
        for arm_name, target in (("A", eval_a), ("B", eval_b)):
            arm = item["arms"][arm_name]

            target.append({
                "episode_id": item["episode_id"],
                "query_ciphertext": item["query_ciphertext"],
                "unseen_mask": item["unseen_mask"],
                "known_mapping": item["known_mapping"],
                "prediction": arm["prediction"],
                "mapping": arm["mapping"],
            })

    metrics_a = mb30.evaluate(
        eval_a,
        labels,
        "prediction",
        "mapping",
    )

    metrics_b = mb30.evaluate(
        eval_b,
        labels,
        "prediction",
        "mapping",
    )

    print("\n" + "=" * 76)
    print("MB-3.4 CONTROLLED COMPARISON")
    print("=" * 76)

    for name, metrics in (("A: BOUNDARY OFF", metrics_a),
                          ("B: BOUNDARY ON", metrics_b)):
        print(f"\n{name}")
        print(f"  Character accuracy:       {metrics['micro_character_accuracy']:.3%}")
        print(f"  Known character accuracy: {metrics['known_character_accuracy']:.3%}")
        print(f"  Unseen character accuracy:{metrics['unseen_character_accuracy']:.3%}")
        print(f"  Unseen mapping accuracy:  {metrics['unseen_mapping_accuracy']:.3%}")
        print(f"  Exact plaintext:          {metrics['exact_plaintext_episodes']}/{metrics['episodes']}")

    print("\nCHANGE: B minus A")
    print(
        f"  Character accuracy: "
        f"{(metrics_b['micro_character_accuracy'] - metrics_a['micro_character_accuracy']) * 100:+.4f} pp"
    )
    print(
        f"  Unseen mapping accuracy: "
        f"{(metrics_b['unseen_mapping_accuracy'] - metrics_a['unseen_mapping_accuracy']) * 100:+.4f} pp"
    )

    print("\nPhase 3: candidate and symbol forensics.")
    forensics = attach_forensics(predictions, labels)

    comparison = forensics["episode_comparison"]

    print(
        f"  Episodes improved: {comparison['A_to_B_improved']}"
    )
    print(
        f"  Episodes damaged:  {comparison['A_to_B_damaged']}"
    )
    print(
        f"  Episodes unchanged:{comparison['unchanged']}"
    )

    print("\nPER-SYMBOL MAPPING CHANGE")
    for row in sorted(
        forensics["per_symbol_correct_mapping_counts"],
        key=lambda x: (-abs(x["change"]), x["plaintext_ordinal"]),
    )[:20]:
        print(
            f"  {row['plaintext_symbol']:>8} | "
            f"A={row['A_correct']:>3} "
            f"B={row['B_correct']:>3} "
            f"change={row['change']:+d}"
        )

    output = {
        "model": "MB-3.4",
        "split": args.split,
        "episodes": len(predictions),
        "workers": args.workers,
        "baseline_iterations": args.baseline_iterations,
        "baseline_restarts": args.baseline_restarts,
        "boundary_weight_B": args.boundary_weight,
        "boundary_alpha": args.boundary_alpha,
        "seed": args.seed,

        "shared_baseline_mapping": True,
        "query_labels_loaded_after_prediction": True,
        "episode_level_parallelism": True,
        "nested_parallelism": False,

        "arm_A": {
            "name": "boundary_off",
            "boundary_weight": 0.0,
            "metrics": metrics_a,
        },
        "arm_B": {
            "name": "boundary_on",
            "boundary_weight": args.boundary_weight,
            "metrics": metrics_b,
        },

        "forensics": forensics,
        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\nSaved:", args.output)
    print("=" * 76)


if __name__ == "__main__":
    main()
