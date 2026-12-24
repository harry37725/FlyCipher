#!/usr/bin/env python3
"""
FlyCipher MB-3.0.1 — Assignment Forensics

Investigates:
  1. MB-2.5 baseline mapping.
  2. Hungarian assignment before refinement.
  3. Final mapping after refinement.
  4. Candidate ranking for every unseen cipher symbol.
  5. Refinement swaps and their score changes.
  6. Error categories and affected query characters.

Prediction phase does not load query labels.
Labels are loaded only after all predictions finish.

Requires:
  flycipher_v3_mb25_punctuation.py
  flycipher_v3_mb30_global_assignment.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import string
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


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

_WORKER_MODEL = None
PUNCTUATION = set(string.punctuation)


def initialise_worker(training_texts):
    global _WORKER_MODEL
    _WORKER_MODEL = mb25.StructuralConstraintModel(training_texts)


def decode(query, mapping):
    return "".join(mapping[c] for c in query)


def category(c):
    if c == "\n":
        return "NEWLINE"
    if c == "\r":
        return "CARRIAGE_RETURN"
    if c == "\t":
        return "TAB"
    if c == " ":
        return "SPACE"
    if c in PUNCTUATION:
        return "PUNCTUATION"
    if c.isalpha() and c.isupper():
        return "UPPERCASE"
    if c.isalpha() and c.islower():
        return "LOWERCASE"
    if c.isdigit():
        return "DIGIT"
    if ord(c) < 32 or ord(c) == 127:
        return "CONTROL"
    return "OTHER"


def make_candidate_matrix(query, known, baseline, baseline_score, model):
    """
    Reconstruct the MB-3.0 unary candidate matrix.

    Rows are unknown ciphertext symbols.
    Columns are unused plaintext symbols.

    Store every candidate score delta so that the true candidate
    can be ranked later, after labels are loaded.
    """

    unknown = sorted(set(query) - set(known))
    used = set(known.values())

    available = [
        p for p in mb25.ALPHABET
        if p not in used
    ]

    matrix = np.empty(
        (len(unknown), len(available)),
        dtype=np.float64,
    )

    base = dict(baseline)
    evaluations = 0

    for i, cipher_symbol in enumerate(unknown):

        original = base[cipher_symbol]

        for j, plain_symbol in enumerate(available):

            if plain_symbol == original:
                score = baseline_score
            else:
                candidate = dict(base)
                candidate[cipher_symbol] = plain_symbol
                score, _ = mb30.full_score(
                    query, candidate, model
                )
                evaluations += 1

            matrix[i, j] = score - baseline_score

    rows, cols = linear_sum_assignment(-matrix)

    assigned = dict(known)

    for row, col in zip(rows.tolist(), cols.tolist()):
        assigned[unknown[row]] = available[col]

    if len(set(assigned.values())) != len(assigned):
        raise RuntimeError("Hungarian assignment is not bijective.")

    # Store candidates in descending unary score order.
    candidate_rows = []

    for i, cipher_symbol in enumerate(unknown):

        order = np.argsort(-matrix[i])

        ranked = [
            {
                "plaintext_candidate": available[int(j)],
                "score_delta": float(matrix[i, j]),
                "rank": rank + 1,
            }
            for rank, j in enumerate(order)
        ]

        candidate_rows.append({
            "cipher_symbol": cipher_symbol,
            "baseline_candidate": base[cipher_symbol],
            "hungarian_candidate": assigned[cipher_symbol],
            "candidates": ranked,
        })

    return assigned, candidate_rows, evaluations


def traced_refinement(
    query,
    known,
    mapping,
    model,
    iterations,
    seed,
):
    """
    Same simulated-annealing structure as MB-3.0,
    but records every accepted swap.
    """

    rng = random.Random(seed)

    unknown = sorted(set(query) - set(known))
    current = dict(mapping)

    current_score, current_parts = mb30.full_score(
        query, current, model
    )

    best = dict(current)
    best_score = current_score
    best_parts = dict(current_parts)

    accepted_swaps = []
    evaluations = 0

    if len(unknown) < 2 or iterations == 0:
        return best, best_score, best_parts, accepted_swaps

    start_temp = 0.035
    end_temp = 0.0005

    for step in range(iterations):

        fraction = step / max(1, iterations - 1)

        temperature = (
            start_temp *
            (end_temp / start_temp) ** fraction
        )

        a, b = rng.sample(unknown, 2)

        old_a = current[a]
        old_b = current[b]

        current[a], current[b] = old_b, old_a

        candidate_score, candidate_parts = mb30.full_score(
            query, current, model
        )

        evaluations += 1
        delta = candidate_score - current_score

        accept = (
            delta >= 0
            or rng.random() < math.exp(
                max(-700.0, delta / max(temperature, 1e-12))
            )
        )

        if accept:

            current_score = candidate_score
            current_parts = candidate_parts

            accepted_swaps.append({
                "iteration": step + 1,
                "cipher_a": a,
                "old_plain_a": old_a,
                "new_plain_a": old_b,
                "cipher_b": b,
                "old_plain_b": old_b,
                "new_plain_b": old_a,
                "score_delta": float(delta),
                "score_after": float(candidate_score),
            })

            if candidate_score > best_score:
                best = dict(current)
                best_score = candidate_score
                best_parts = dict(candidate_parts)

        else:
            current[a], current[b] = old_a, old_b

    return best, best_score, best_parts, accepted_swaps


def predict_episode(task):

    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model not initialised.")

    started = time.perf_counter()

    query = task["query_ciphertext"]

    known = mb25.build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    # Stage 1: MB-2.5 baseline.
    baseline, baseline_score, baseline_parts = mb25.optimise(
        query,
        known,
        _WORKER_MODEL,
        task["baseline_iterations"],
        task["baseline_restarts"],
        task["seed"],
    )

    # Stage 2: reconstruct Hungarian matrix and assignment.
    hungarian, candidate_rows, candidate_evaluations = (
        make_candidate_matrix(
            query,
            known,
            baseline,
            baseline_score,
            _WORKER_MODEL,
        )
    )

    hungarian_score, hungarian_parts = mb30.full_score(
        query, hungarian, _WORKER_MODEL
    )

    # Stage 3: refinement with accepted-swap trace.
    final, final_score, final_parts, swaps = traced_refinement(
        query,
        known,
        hungarian,
        _WORKER_MODEL,
        task["refine_iterations"],
        task["seed"] + 99173,
    )

    # Apply MB-3.0 regression guard.
    if final_score > baseline_score:
        chosen = final
        chosen_score = final_score
        chosen_stage = "refined"
    else:
        chosen = baseline
        chosen_score = baseline_score
        chosen_stage = "baseline_retained"

    for c, p in known.items():
        if chosen.get(c) != p:
            raise RuntimeError("Known support mapping changed.")

    if len(set(chosen.values())) != len(chosen):
        raise RuntimeError("Final mapping is not bijective.")

    return {
        "episode_id": task["episode_id"],
        "query_ciphertext": query,

        "baseline_mapping": baseline,
        "hungarian_mapping": hungarian,
        "final_mapping_before_guard": final,
        "chosen_mapping": chosen,

        "baseline_prediction": decode(query, baseline),
        "hungarian_prediction": decode(query, hungarian),
        "final_prediction": decode(query, chosen),

        "baseline_score": float(baseline_score),
        "hungarian_score": float(hungarian_score),
        "refined_score": float(final_score),
        "chosen_score": float(chosen_score),
        "chosen_stage": chosen_stage,

        "baseline_components": baseline_parts,
        "hungarian_components": hungarian_parts,
        "refined_components": final_parts,

        "known_mapping": known,
        "candidate_rows": candidate_rows,
        "candidate_evaluations": candidate_evaluations,
        "accepted_swaps": swaps,

        "runtime_seconds": time.perf_counter() - started,
    }


def true_mapping(query, plaintext):

    if len(query) != len(plaintext):
        raise ValueError("Query and truth lengths differ.")

    mapping = {}

    for c, p in zip(query, plaintext):
        if c in mapping and mapping[c] != p:
            raise ValueError("Ground-truth substitution is inconsistent.")
        mapping[c] = p

    return mapping


def mapping_metrics(stage_mapping, truth_mapping, known, query):

    unseen = sorted(set(query) - set(known))

    correct = sum(
        stage_mapping.get(c) == truth_mapping[c]
        for c in unseen
    )

    affected = sum(
        query.count(c)
        for c in unseen
        if stage_mapping.get(c) != truth_mapping[c]
    )

    return {
        "correct": correct,
        "total": len(unseen),
        "accuracy": correct / max(1, len(unseen)),
        "wrong_symbols": len(unseen) - correct,
        "affected_characters": affected,
    }


def character_accuracy(prediction, truth):
    if len(prediction) != len(truth):
        raise ValueError("Prediction/truth length mismatch.")
    return sum(a == b for a, b in zip(prediction, truth)) / max(1, len(truth))


def evaluate(predictions, labels):

    stage_names = (
        "baseline",
        "hungarian",
        "final",
    )

    stage_totals = {
        s: Counter() for s in stage_names
    }

    symbol_errors = Counter()
    category_errors = Counter()
    confusion = Counter()
    symbol_episode_errors = Counter()

    candidate_rank_values = []
    top3 = top5 = top10 = rank_total = 0

    refinement_improved = 0
    refinement_damaged = 0
    refinement_unchanged = 0

    episode_reports = []
    symbol_reports = []

    for item in predictions:

        eid = item["episode_id"]
        query = item["query_ciphertext"]
        truth = labels[eid]

        if len(query) != len(truth):
            raise ValueError(f"{eid}: query/truth mismatch.")

        truth_map = true_mapping(query, truth)
        known = item["known_mapping"]

        mappings = {
            "baseline": item["baseline_mapping"],
            "hungarian": item["hungarian_mapping"],
            "final": item["chosen_mapping"],
        }

        predictions_by_stage = {
            "baseline": item["baseline_prediction"],
            "hungarian": item["hungarian_prediction"],
            "final": item["final_prediction"],
        }

        episode_stage = {}

        for stage in stage_names:

            mm = mapping_metrics(
                mappings[stage], truth_map, known, query
            )

            acc = character_accuracy(
                predictions_by_stage[stage], truth
            )

            stage_totals[stage]["correct"] += mm["correct"]
            stage_totals[stage]["total"] += mm["total"]
            stage_totals[stage]["affected"] += mm["affected_characters"]
            stage_totals[stage]["character_accuracy_sum"] += acc

            episode_stage[stage] = {
                **mm,
                "character_accuracy": acc,
            }

        h_correct = episode_stage["hungarian"]["correct"]
        f_correct = episode_stage["final"]["correct"]

        if f_correct > h_correct:
            refinement_improved += 1
        elif f_correct < h_correct:
            refinement_damaged += 1
        else:
            refinement_unchanged += 1

        episode_reports.append({
            "episode_id": eid,
            "stages": episode_stage,
            "accepted_swaps": len(item["accepted_swaps"]),
            "score_baseline": item["baseline_score"],
            "score_hungarian": item["hungarian_score"],
            "score_refined": item["refined_score"],
            "chosen_stage": item["chosen_stage"],
        })

        # Candidate ranking: true plaintext candidate versus all
        # available candidates in each cipher-symbol row.
        for row in item["candidate_rows"]:

            c = row["cipher_symbol"]
            actual = truth_map[c]

            ranked = row["candidates"]

            actual_rank = next(
                (
                    x["rank"]
                    for x in ranked
                    if x["plaintext_candidate"] == actual
                ),
                None,
            )

            if actual_rank is not None:
                candidate_rank_values.append(actual_rank)
                rank_total += 1
                top3 += int(actual_rank <= 3)
                top5 += int(actual_rank <= 5)
                top10 += int(actual_rank <= 10)

            baseline_p = item["baseline_mapping"][c]
            hungarian_p = item["hungarian_mapping"][c]
            final_p = item["chosen_mapping"][c]

            correct_baseline = baseline_p == actual
            correct_hungarian = hungarian_p == actual
            correct_final = final_p == actual

            occurrences = query.count(c)

            if not correct_final:

                symbol_errors[actual] += 1
                category_errors[category(actual)] += 1
                confusion[(actual, final_p)] += 1
                symbol_episode_errors[(actual, final_p)] += 1

            symbol_reports.append({
                "episode_id": eid,
                "cipher_symbol": c,
                "true_plaintext": actual,
                "baseline_plaintext": baseline_p,
                "hungarian_plaintext": hungarian_p,
                "final_plaintext": final_p,
                "baseline_correct": correct_baseline,
                "hungarian_correct": correct_hungarian,
                "final_correct": correct_final,
                "query_occurrences": occurrences,
                "true_candidate_rank": actual_rank,
                "top_candidates": ranked[:10],
            })

    summary = {}

    for stage in stage_names:

        x = stage_totals[stage]

        summary[stage] = {
            "unseen_mapping_accuracy": (
                x["correct"] / max(1, x["total"])
            ),
            "correct_mappings": x["correct"],
            "total_mappings": x["total"],
            "wrong_mappings": x["total"] - x["correct"],
            "affected_query_characters": x["affected"],
            "mean_episode_character_accuracy": (
                x["character_accuracy_sum"] /
                max(1, len(predictions))
            ),
        }

    wrong_pairs = [
        {
            "true_plaintext": a,
            "predicted_plaintext": b,
            "episodes": count,
        }
        for (a, b), count in confusion.most_common()
    ]

    return {
        "stage_summary": summary,

        "candidate_ranking": {
            "symbols_ranked": rank_total,
            "mean_true_candidate_rank": (
                sum(candidate_rank_values) /
                max(1, len(candidate_rank_values))
            ),
            "true_candidate_top1": sum(
                r == 1 for r in candidate_rank_values
            ),
            "true_candidate_top3": top3,
            "true_candidate_top5": top5,
            "true_candidate_top10": top10,
        },

        "refinement_effect": {
            "episodes_improved": refinement_improved,
            "episodes_damaged": refinement_damaged,
            "episodes_unchanged": refinement_unchanged,
        },

        "errors_by_true_character": dict(
            symbol_errors.most_common()
        ),

        "errors_by_category": dict(
            category_errors.most_common()
        ),

        "most_common_wrong_mappings": wrong_pairs,

        "episode_reports": episode_reports,
        "symbol_reports": symbol_reports,
    }


def main():

    parser = argparse.ArgumentParser(description=__doc__)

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
        choices=("train", "validation", "test", "benchmark"),
        default="train",
    )

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--baseline-iterations", type=int, default=1200)
    parser.add_argument("--baseline-restarts", type=int, default=2)
    parser.add_argument("--refine-iterations", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb301_assignment_forensics.json",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    episodes = mb25.read_jsonl(args.episodes)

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

    if not selected:
        raise ValueError("No episodes selected.")

    tasks = []

    for index, row in enumerate(selected):

        tasks.append({
            "episode_id": row["episode_id"],
            "support_ciphertext": row["support_ciphertext"],
            "support_plaintext": row["support_plaintext"],
            "query_ciphertext": row["query_ciphertext"],
            "baseline_iterations": args.baseline_iterations,
            "baseline_restarts": args.baseline_restarts,
            "refine_iterations": args.refine_iterations,
            "seed": args.seed + index * 1009,
        })

    print("=" * 76)
    print("FLYCIPHER MB-3.0.1 — ASSIGNMENT FORENSICS")
    print("=" * 76)
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print("\nPHASE 1 — PREDICTION AND INSTRUMENTATION")
    print("Query labels are not loaded.")

    predictions = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(training_texts,),
    ) as pool:

        futures = {
            pool.submit(predict_episode, task): task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):

            result = future.result()
            predictions.append(result)

            print(
                f"{result['episode_id']} | "
                f"baseline={result['baseline_score']:.5f} | "
                f"Hungarian={result['hungarian_score']:.5f} | "
                f"refined={result['refined_score']:.5f} | "
                f"swaps={len(result['accepted_swaps'])} | "
                f"{result['runtime_seconds']:.1f}s"
            )

    predictions.sort(key=lambda x: x["episode_id"])

    print("\nAll predictions complete.")
    print("PHASE 2 — POST-PREDICTION EVALUATION")
    print("Loading query labels now.")

    label_rows = mb25.read_jsonl(args.labels)

    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    missing = [
        x["episode_id"]
        for x in predictions
        if x["episode_id"] not in labels
    ]

    if missing:
        raise KeyError(f"Missing query labels: {missing[:5]}")

    report = evaluate(predictions, labels)

    output = {
        "model": "FlyCipher MB-3.0.1 Assignment Forensics",
        "split": args.split,
        "workers": args.workers,
        "baseline_iterations": args.baseline_iterations,
        "baseline_restarts": args.baseline_restarts,
        "refine_iterations": args.refine_iterations,
        "query_labels_loaded_after_prediction": True,
        "stage_summary": report["stage_summary"],
        "candidate_ranking": report["candidate_ranking"],
        "refinement_effect": report["refinement_effect"],
        "errors_by_true_character": report["errors_by_true_character"],
        "errors_by_category": report["errors_by_category"],
        "most_common_wrong_mappings": report[
            "most_common_wrong_mappings"
        ],
        "episode_reports": report["episode_reports"],
        "symbol_reports": report["symbol_reports"],
        "predictions": [
            {
                **{
                    k: v for k, v in item.items()
                    if k != "candidate_rows"
                },
                "candidate_rows": item["candidate_rows"],
            }
            for item in predictions
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("ASSIGNMENT FORENSICS SUMMARY")
    print("=" * 76)

    for stage, values in report["stage_summary"].items():

        print(f"\n{stage.upper()}")

        print(
            f"  Unseen mapping accuracy: "
            f"{values['unseen_mapping_accuracy']:.2%}"
        )

        print(
            f"  Correct mappings: "
            f"{values['correct_mappings']}/"
            f"{values['total_mappings']}"
        )

        print(
            f"  Query characters affected: "
            f"{values['affected_query_characters']}"
        )

    print("\nTRUE CANDIDATE RANKING")

    ranking = report["candidate_ranking"]

    print(
        f"  Mean true candidate rank: "
        f"{ranking['mean_true_candidate_rank']:.2f}"
    )

    print(
        f"  Top 1: {ranking['true_candidate_top1']}/"
        f"{ranking['symbols_ranked']}"
    )

    print(
        f"  Top 3: {ranking['true_candidate_top3']}/"
        f"{ranking['symbols_ranked']}"
    )

    print(
        f"  Top 5: {ranking['true_candidate_top5']}/"
        f"{ranking['symbols_ranked']}"
    )

    print(
        f"  Top 10: {ranking['true_candidate_top10']}/"
        f"{ranking['symbols_ranked']}"
    )

    print("\nREFINEMENT EFFECT")

    for key, value in report["refinement_effect"].items():
        print(f"  {key}: {value}")

    print("\nERRORS BY TRUE CHARACTER")

    for char, count in report["errors_by_true_character"].items():

        print(
            f"  {repr(char):12s} "
            f"{count:4d} incorrect episode mappings"
        )

    print("\nMOST COMMON WRONG MAPPINGS")

    for item in report["most_common_wrong_mappings"][:15]:

        print(
            f"  {repr(item['true_plaintext']):8s} -> "
            f"{repr(item['predicted_plaintext']):8s} "
            f"{item['episodes']} episodes"
        )

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
