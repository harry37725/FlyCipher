#!/usr/bin/env python3
"""
FlyCipher V3 MB-3.0 — Global Associative Assignment

1. Runs the frozen MB-2.5 optimiser.
2. Builds a candidate-evidence matrix for unseen cipher symbols.
3. Uses Hungarian assignment to enforce globally unique plaintext mappings.
4. Refines the assignment using full-text score-guided swaps.
5. Retains the MB-2.5 mapping if the new mapping scores worse.

Query labels are loaded only after all predictions are complete.

Parallelism:
- Episode-level multiprocessing.
- Default 4 workers.
- One model instance per worker.
- Numerical-library threads limited to one per worker.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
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


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

_WORKER_MODEL = None


# ============================================================
# WORKER INITIALISATION
# ============================================================

def initialise_worker(training_texts):
    global _WORKER_MODEL

    _WORKER_MODEL = mb25.StructuralConstraintModel(
        training_texts
    )


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def decode(query, mapping):
    return "".join(mapping[c] for c in query)


def full_score(query, mapping, model):
    plaintext = decode(query, mapping)
    return model.score(plaintext)


# ============================================================
# MB-3.0 GLOBAL ASSIGNMENT
# ============================================================

def build_global_assignment(
    query,
    known,
    baseline_mapping,
    baseline_score,
    model,
):
    """
    Construct a candidate score matrix.

    Rows:
        Unknown ciphertext symbols.

    Columns:
        Available plaintext symbols.

    Each matrix cell represents the change in full-text model
    score when one ciphertext symbol is assigned a candidate
    plaintext symbol while other assignments remain unchanged.

    Hungarian assignment selects a globally unique mapping.

    Note:
        The matrix is a unary approximation. Language-model
        evidence contains interactions between assignments.
        Full-text refinement follows this assignment.
    """

    unknown = sorted(set(query) - set(known))

    used_plain = set(known.values())

    available = [
        p for p in mb25.ALPHABET
        if p not in used_plain
    ]

    if len(unknown) > len(available):
        raise ValueError(
            "More unknown ciphertext symbols than available "
            "plaintext candidates."
        )

    if not unknown:
        return dict(known), {
            "matrix_shape": [0, len(available)],
            "candidate_evaluations": 0,
            "assignment_score": baseline_score,
            "assignment_score_delta": 0.0,
        }

    matrix = np.empty(
        (len(unknown), len(available)),
        dtype=np.float64,
    )

    base = dict(baseline_mapping)

    evaluations = 0

    for i, cipher_symbol in enumerate(unknown):

        original = base[cipher_symbol]

        for j, plain_symbol in enumerate(available):

            if plain_symbol == original:

                candidate_score = baseline_score

            else:

                candidate = dict(base)

                candidate[cipher_symbol] = plain_symbol

                candidate_score, _ = full_score(
                    query,
                    candidate,
                    model,
                )

                evaluations += 1

            matrix[i, j] = (
                candidate_score - baseline_score
            )

    # SciPy minimises cost.
    # Negating scores converts this into maximum-weight assignment.

    rows, cols = linear_sum_assignment(-matrix)

    assigned = dict(known)

    for row, col in zip(rows.tolist(), cols.tolist()):

        assigned[unknown[row]] = available[col]

    if len(assigned) != len(set(assigned.values())):
        raise RuntimeError(
            "Global assignment produced a non-bijective mapping."
        )

    assigned_score, assigned_parts = full_score(
        query,
        assigned,
        model,
    )

    return assigned, {
        "matrix_shape": [
            len(unknown),
            len(available),
        ],
        "candidate_evaluations": evaluations,
        "assignment_score": assigned_score,
        "assignment_score_delta": (
            assigned_score - baseline_score
        ),
        "assignment_components": assigned_parts,
    }


# ============================================================
# GLOBAL SWAP REFINEMENT
# ============================================================

def refine_global_mapping(
    query,
    known,
    mapping,
    model,
    iterations,
    seed,
):

    rng = random.Random(seed)

    unknown = sorted(set(query) - set(known))

    current = dict(mapping)

    current_score, current_parts = full_score(
        query,
        current,
        model,
    )

    best = dict(current)

    best_score = current_score

    best_parts = dict(current_parts)

    accepted = 0
    evaluations = 0

    if len(unknown) < 2 or iterations == 0:

        return best, best_score, best_parts, {
            "iterations": 0,
            "score_evaluations": 0,
            "accepted_swaps": 0,
        }

    start_temp = 0.035
    end_temp = 0.0005

    for step in range(iterations):

        fraction = step / max(1, iterations - 1)

        temperature = (
            start_temp *
            (end_temp / start_temp) ** fraction
        )

        a, b = rng.sample(unknown, 2)

        # Swap two unknown assignments.
        current[a], current[b] = (
            current[b],
            current[a],
        )

        candidate_score, candidate_parts = full_score(
            query,
            current,
            model,
        )

        evaluations += 1

        delta = candidate_score - current_score

        accept = (
            delta >= 0
            or rng.random() < math.exp(
                max(
                    -700.0,
                    delta / max(temperature, 1e-12),
                )
            )
        )

        if accept:

            current_score = candidate_score

            current_parts = candidate_parts

            accepted += 1

            if candidate_score > best_score:

                best = dict(current)

                best_score = candidate_score

                best_parts = dict(candidate_parts)

        else:

            # Undo rejected swap.
            current[a], current[b] = (
                current[b],
                current[a],
            )

    return best, best_score, best_parts, {
        "iterations": iterations,
        "score_evaluations": evaluations,
        "accepted_swaps": accepted,
    }


# ============================================================
# EPISODE PREDICTION
# ============================================================

def predict_episode(task):

    if _WORKER_MODEL is None:
        raise RuntimeError(
            "Worker model was not initialised."
        )

    started = time.perf_counter()

    query = task["query_ciphertext"]

    known = mb25.build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    # --------------------------------------------------------
    # Step 1: Frozen MB-2.5 baseline
    # --------------------------------------------------------

    (
        baseline_mapping,
        baseline_score,
        baseline_parts,
    ) = mb25.optimise(
        query,
        known,
        _WORKER_MODEL,
        task["baseline_iterations"],
        task["baseline_restarts"],
        task["seed"],
    )

    # --------------------------------------------------------
    # Step 2: Hungarian global assignment
    # --------------------------------------------------------

    assigned_mapping, assignment_info = (
        build_global_assignment(
            query,
            known,
            baseline_mapping,
            baseline_score,
            _WORKER_MODEL,
        )
    )

    # --------------------------------------------------------
    # Step 3: Full-text global refinement
    # --------------------------------------------------------

    (
        refined_mapping,
        refined_score,
        refined_parts,
        refinement_info,
    ) = refine_global_mapping(
        query,
        known,
        assigned_mapping,
        _WORKER_MODEL,
        task["refine_iterations"],
        task["seed"] + 99173,
    )

    # --------------------------------------------------------
    # Step 4: Regression protection
    # --------------------------------------------------------

    if refined_score > baseline_score:

        chosen_mapping = refined_mapping

        chosen_score = refined_score

        chosen_parts = refined_parts

        chosen_method = (
            "global_assignment_plus_refinement"
        )

    else:

        chosen_mapping = baseline_mapping

        chosen_score = baseline_score

        chosen_parts = baseline_parts

        chosen_method = "mb25_baseline_retained"

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if len(set(chosen_mapping.values())) != len(chosen_mapping):

        raise RuntimeError(
            f"{task['episode_id']}: mapping is not bijective."
        )

    for cipher_symbol, plain_symbol in known.items():

        if chosen_mapping.get(cipher_symbol) != plain_symbol:

            raise RuntimeError(
                f"{task['episode_id']}: support mapping changed."
            )

    return {
        "episode_id": task["episode_id"],

        "query_ciphertext": query,

        "baseline_prediction": decode(
            query,
            baseline_mapping,
        ),

        "prediction": decode(
            query,
            chosen_mapping,
        ),

        "baseline_mapping": {
            str(ord(c)): ord(p)
            for c, p in baseline_mapping.items()
        },

        "mapping": {
            str(ord(c)): ord(p)
            for c, p in chosen_mapping.items()
        },

        "known_mapping": {
            str(ord(c)): ord(p)
            for c, p in known.items()
        },

        "unseen_mask": [
            c not in known for c in query
        ],

        "baseline_score": baseline_score,

        "score": chosen_score,

        "score_components": chosen_parts,

        "chosen_method": chosen_method,

        "assignment": assignment_info,

        "refinement": refinement_info,

        "bijection_valid": True,

        "support_mappings_fixed": True,

        "runtime_seconds": (
            time.perf_counter() - started
        ),
    }


# ============================================================
# EVALUATION
# ============================================================

def make_truth_mapping(ciphertext, plaintext):

    if len(ciphertext) != len(plaintext):
        raise ValueError(
            "Query ciphertext/plaintext length mismatch."
        )

    forward = {}
    reverse = {}

    for c, p in zip(ciphertext, plaintext):

        if c in forward and forward[c] != p:
            raise ValueError(
                "Ground-truth mapping is inconsistent."
            )

        if p in reverse and reverse[p] != c:
            raise ValueError(
                "Ground-truth mapping is not bijective."
            )

        forward[c] = p
        reverse[p] = c

    return forward


def evaluate(
    predictions,
    labels,
    prediction_field,
    mapping_field,
):

    total = 0
    correct = 0

    known_total = 0
    known_correct = 0

    unseen_total = 0
    unseen_correct = 0

    mapping_total = 0
    mapping_correct = 0

    exact_plaintext = 0
    exact_mapping = 0

    episode_metrics = []

    for item in predictions:

        eid = item["episode_id"]

        truth = labels[eid]

        predicted = item[prediction_field]

        if len(predicted) != len(truth):

            raise ValueError(
                f"{eid}: prediction/truth length mismatch."
            )

        unseen_mask = item["unseen_mask"]

        n_correct = sum(
            a == b
            for a, b in zip(predicted, truth)
        )

        u_total = sum(unseen_mask)

        u_correct = sum(
            int(a == b)
            for a, b, unseen in zip(
                predicted,
                truth,
                unseen_mask,
            )
            if unseen
        )

        k_total = len(truth) - u_total

        k_correct = n_correct - u_correct

        truth_map = make_truth_mapping(
            item["query_ciphertext"],
            truth,
        )

        predicted_map = item[mapping_field]

        unseen_symbols = sorted(
            set(item["query_ciphertext"])
            - {
                chr(int(k))
                for k in item["known_mapping"]
            }
        )

        m_correct = sum(
            predicted_map.get(str(ord(c)))
            == ord(truth_map[c])
            for c in unseen_symbols
        )

        m_total = len(unseen_symbols)

        total += len(truth)
        correct += n_correct

        known_total += k_total
        known_correct += k_correct

        unseen_total += u_total
        unseen_correct += u_correct

        mapping_total += m_total
        mapping_correct += m_correct

        exact_plaintext += int(predicted == truth)

        exact_mapping += int(
            m_correct == m_total
        )

        episode_metrics.append({
            "episode_id": eid,

            "character_accuracy": (
                n_correct / max(1, len(truth))
            ),

            "known_character_accuracy": (
                k_correct / max(1, k_total)
            ),

            "unseen_character_accuracy": (
                u_correct / max(1, u_total)
            ),

            "unseen_mapping_accuracy": (
                m_correct / max(1, m_total)
            ),

            "exact_plaintext": predicted == truth,

            "exact_unseen_mapping": (
                m_correct == m_total
            ),
        })

    return {
        "micro_character_accuracy": (
            correct / max(1, total)
        ),

        "known_character_accuracy": (
            known_correct / max(1, known_total)
        ),

        "unseen_character_accuracy": (
            unseen_correct / max(1, unseen_total)
        ),

        "unseen_mapping_accuracy": (
            mapping_correct / max(1, mapping_total)
        ),

        "exact_plaintext_episodes": exact_plaintext,

        "exact_mapping_episodes": exact_mapping,

        "episodes": len(predictions),

        "characters": total,

        "unseen_characters": unseen_total,

        "unseen_symbols": mapping_total,

        "episode_metrics": episode_metrics,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--episodes",
        type=Path,
        default=DATA / "episodes.jsonl",
    )

    parser.add_argument(
        "--labels",
        type=Path,
        default=DATA / "query_labels.jsonl",
    )

    parser.add_argument(
        "--split",
        choices=(
            "train",
            "validation",
            "test",
            "benchmark",
        ),
        default="train",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--baseline-iterations",
        type=int,
        default=1200,
    )

    parser.add_argument(
        "--baseline-restarts",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--refine-iterations",
        type=int,
        default=1600,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb30_global_assignment_results.json",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")

    if args.baseline_iterations < 1:
        parser.error("--baseline-iterations must be positive")

    if args.baseline_restarts < 1:
        parser.error("--baseline-restarts must be positive")

    if args.refine_iterations < 0 or args.limit < 0:
        parser.error(
            "--refine-iterations and --limit cannot be negative"
        )

    episodes = mb25.read_jsonl(args.episodes)

    training_texts = [
        row["support_plaintext"]
        for row in episodes
        if row["split"] == "train"
    ]

    selected = [
        row
        for row in episodes
        if row["split"] == args.split
    ]

    if args.limit:
        selected = selected[:args.limit]

    if not training_texts:
        raise ValueError(
            "No training support plaintext found."
        )

    if not selected:
        raise ValueError(
            f"No episodes found for split={args.split}"
        )

    tasks = []

    for index, row in enumerate(selected):

        for field in (
            "support_ciphertext",
            "support_plaintext",
            "query_ciphertext",
        ):

            mb25.validate_ascii(
                row[field],
                field,
            )

        tasks.append({
            "episode_id": row["episode_id"],

            "support_ciphertext": (
                row["support_ciphertext"]
            ),

            "support_plaintext": (
                row["support_plaintext"]
            ),

            "query_ciphertext": (
                row["query_ciphertext"]
            ),

            "baseline_iterations": (
                args.baseline_iterations
            ),

            "baseline_restarts": (
                args.baseline_restarts
            ),

            "refine_iterations": (
                args.refine_iterations
            ),

            "seed": args.seed + index * 1009,
        })

    print("=" * 76)
    print("FLYCIPHER MB-3.0 — GLOBAL ASSOCIATIVE ASSIGNMENT")
    print("=" * 76)

    print(f"Split: {args.split}")
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")

    print("\nMB-2.5 baseline: unchanged")
    print("Phase 1: predictions only.")
    print("Query labels remain unloaded.")

    predictions = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(training_texts,),
    ) as pool:

        futures = {
            pool.submit(predict_episode, task):
            task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):

            item = future.result()

            predictions.append(item)

            print(
                f"{item['episode_id']} | "
                f"{item['chosen_method']} | "
                f"{item['baseline_score']:.5f} -> "
                f"{item['score']:.5f} | "
                f"matrix={item['assignment']['matrix_shape']} | "
                f"{item['runtime_seconds']:.1f}s"
            )

    predictions.sort(
        key=lambda x: x["episode_id"]
    )

    # --------------------------------------------------------
    # Labels are loaded only after all predictions finish.
    # --------------------------------------------------------

    print(
        "\nPhase 2: predictions complete. "
        "Loading query labels for evaluation."
    )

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
        raise KeyError(
            f"Missing labels for episodes: {missing[:5]}"
        )

    baseline_metrics = evaluate(
        predictions,
        labels,
        "baseline_prediction",
        "baseline_mapping",
    )

    mb30_metrics = evaluate(
        predictions,
        labels,
        "prediction",
        "mapping",
    )

    output = {
        "model": (
            "FlyCipher MB-3.0 Global Associative Assignment"
        ),

        "baseline": (
            "MB-2.5 unchanged scoring model and optimiser"
        ),

        "split": args.split,

        "workers": args.workers,

        "baseline_iterations": (
            args.baseline_iterations
        ),

        "baseline_restarts": (
            args.baseline_restarts
        ),

        "refine_iterations": (
            args.refine_iterations
        ),

        "seed": args.seed,

        "support_mappings_fixed": True,

        "global_bijection_preserved": True,

        "query_labels_loaded_after_prediction": True,

        "episode_level_parallelism": True,

        "nested_parallelism": False,

        "assignment": (
            "Rectangular Hungarian maximum-weight assignment "
            "over unary full-text score deltas"
        ),

        "refinement": (
            "Full-text score-guided simulated-annealing swaps"
        ),

        "regression_guard": (
            "Retain MB-2.5 mapping unless MB-3.0 "
            "has a higher full-text model score"
        ),

        "baseline_metrics": baseline_metrics,

        "mb30_metrics": mb30_metrics,

        "predictions": predictions,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("BENCHMARK SUMMARY")
    print("=" * 76)

    for title, metrics in (
        ("MB-2.5 BASELINE", baseline_metrics),
        ("MB-3.0", mb30_metrics),
    ):

        print(f"\n{title}")

        print(
            f"  Character accuracy:        "
            f"{metrics['micro_character_accuracy']:.2%}"
        )

        print(
            f"  Known character accuracy:  "
            f"{metrics['known_character_accuracy']:.2%}"
        )

        print(
            f"  Unseen character accuracy: "
            f"{metrics['unseen_character_accuracy']:.2%}"
        )

        print(
            f"  Unseen mapping accuracy:   "
            f"{metrics['unseen_mapping_accuracy']:.2%}"
        )

        print(
            f"  Exact plaintext:           "
            f"{metrics['exact_plaintext_episodes']}/"
            f"{metrics['episodes']}"
        )

        print(
            f"  Exact unseen mapping:      "
            f"{metrics['exact_mapping_episodes']}/"
            f"{metrics['episodes']}"
        )

    print(f"\nSaved results: {args.output}")


if __name__ == "__main__":
    main()
