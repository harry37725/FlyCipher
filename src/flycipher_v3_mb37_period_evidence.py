#!/usr/bin/env python3
"""
FlyCipher MB-3.7 — Period Evidence and Assignment Counterfactuals

Reads frozen MB-3.4 predictions and candidate-score matrices.
Does not retrain, optimise, or modify MB-3.4.

Query labels are used only for post-prediction forensic analysis.

Analyses:
  1. True period candidate rank and score.
  2. Competing candidates for the true period ciphertext symbol.
  3. Competing ciphertext symbols for the plaintext period column.
  4. Unconstrained versus oracle-constrained Hungarian assignment.
  5. Mapping changes required by the forced period assignment.
  6. Occurrence-level ciphertext context around true periods.

The oracle-constrained assignment is diagnostic only.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Avoid BLAS/OpenMP oversubscription across episode workers.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

DEFAULT_RESULTS = DATA / "mb34_test_results.json"
DEFAULT_LABELS = DATA / "query_labels.jsonl"
DEFAULT_OUTPUT = DATA / "mb37_period_evidence_results.json"


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc
    return rows


def load_labels(path):
    labels = {}
    for row in read_jsonl(path):
        labels[row["episode_id"]] = row["query_plaintext"]
    return labels


def printable(value):
    """Readable representation that safely exposes control characters."""
    if value is None:
        return None
    return repr(chr(int(value)))


def char_repr(char):
    return repr(char)


def apply_mapping(ciphertext, mapping):
    result = []
    for char in ciphertext:
        ordinal = ord(char)
        mapped = mapping.get(str(ordinal))
        result.append(chr(int(mapped)) if mapped is not None else char)
    return "".join(result)


def find_period_cipher_symbol(ciphertext, plaintext):
    if len(ciphertext) != len(plaintext):
        raise ValueError(
            "Ciphertext/plaintext length mismatch: "
            f"{len(ciphertext)} != {len(plaintext)}"
        )

    symbols = {
        ord(cipher_char)
        for cipher_char, plain_char in zip(ciphertext, plaintext)
        if plain_char == "."
    }

    if not symbols:
        return None

    if len(symbols) != 1:
        raise ValueError(
            "A monoalphabetic substitution should map all periods "
            f"to one ciphertext symbol; found {sorted(symbols)}"
        )

    return next(iter(symbols))


def assignment_solution(matrix, forced_pair=None):
    """
    Solve maximum-weight rectangular assignment.

    matrix rows = unknown ciphertext symbols
    matrix cols = available plaintext symbols

    forced_pair = (row_index, column_index), if supplied.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    scores = np.asarray(matrix, dtype=np.float64)

    if scores.ndim != 2:
        raise ValueError(f"Expected 2D candidate matrix, got {scores.shape}")

    rows, cols = scores.shape

    if rows > cols:
        raise ValueError(
            f"Invalid assignment matrix: {rows} rows but only {cols} columns"
        )

    if not np.isfinite(scores).all():
        raise ValueError("Candidate matrix contains NaN or infinite values")

    if forced_pair is None:
        row_indices, col_indices = linear_sum_assignment(
            scores, maximize=True
        )
        pairs = list(zip(row_indices.tolist(), col_indices.tolist()))
        return {
            "objective": float(scores[row_indices, col_indices].sum()),
            "pairs": pairs,
        }

    forced_row, forced_col = forced_pair

    if not (0 <= forced_row < rows and 0 <= forced_col < cols):
        raise IndexError("Forced assignment index is outside the matrix")

    remaining_rows = [r for r in range(rows) if r != forced_row]
    remaining_cols = [c for c in range(cols) if c != forced_col]

    reduced = scores[np.ix_(remaining_rows, remaining_cols)]

    if reduced.size:
        sub_rows, sub_cols = linear_sum_assignment(
            reduced, maximize=True
        )
        pairs = [
            (remaining_rows[int(r)], remaining_cols[int(c)])
            for r, c in zip(sub_rows, sub_cols)
        ]
    else:
        pairs = []

    pairs.append((forced_row, forced_col))

    objective = sum(scores[r, c] for r, c in pairs)

    return {
        "objective": float(objective),
        "pairs": pairs,
    }


def mapping_from_pairs(unknown_ordinals, candidate_ordinals, pairs):
    return {
        str(int(unknown_ordinals[row])): int(candidate_ordinals[col])
        for row, col in pairs
    }


def analyse_arm(arm, arm_name, true_cipher_ordinal):
    assignment = arm["assignment"]

    unknown = [int(x) for x in assignment["unknown_cipher_ordinals"]]
    candidates = [int(x) for x in assignment["candidate_plain_ordinals"]]
    matrix = assignment["candidate_score_deltas"]

    if len(matrix) != len(unknown):
        raise ValueError(
            f"{arm_name}: matrix row count does not match unknown symbols"
        )

    if any(len(row) != len(candidates) for row in matrix):
        raise ValueError(
            f"{arm_name}: candidate matrix column count is inconsistent"
        )

    if true_cipher_ordinal not in unknown:
        return {
            "arm": arm_name,
            "available": False,
            "reason": (
                "The true period ciphertext symbol is not an unknown "
                "assignment row. It may already be fixed by support."
            ),
        }

    period_row = unknown.index(true_cipher_ordinal)

    if ord(".") not in candidates:
        return {
            "arm": arm_name,
            "available": False,
            "reason": (
                "Plaintext period is not an available candidate column. "
                "It may already be consumed by a known mapping."
            ),
        }

    period_col = candidates.index(ord("."))

    row_scores = matrix[period_row]

    # Competition rank: 1 + number of strictly greater scores.
    true_score = float(row_scores[period_col])
    true_rank = 1 + sum(float(x) > true_score for x in row_scores)

    ranked_row = sorted(
        [
            {
                "plaintext_ordinal": candidates[col],
                "plaintext": printable(candidates[col]),
                "score_delta": float(row_scores[col]),
            }
            for col in range(len(candidates))
        ],
        key=lambda item: (-item["score_delta"], item["plaintext_ordinal"]),
    )

    # Who has the strongest unary evidence for plaintext period?
    period_column_competitors = sorted(
        [
            {
                "ciphertext_ordinal": unknown[row],
                "ciphertext": printable(unknown[row]),
                "score_delta": float(matrix[row][period_col]),
                "is_true_period_symbol": row == period_row,
            }
            for row in range(len(unknown))
        ],
        key=lambda item: (-item["score_delta"], item["ciphertext_ordinal"]),
    )

    unconstrained = assignment_solution(matrix)
    forced = assignment_solution(
        matrix,
        forced_pair=(period_row, period_col),
    )

    unconstrained_mapping = mapping_from_pairs(
        unknown, candidates, unconstrained["pairs"]
    )
    forced_mapping = mapping_from_pairs(
        unknown, candidates, forced["pairs"]
    )

    final_mapping = {
        str(k): int(v) for k, v in arm["mapping"].items()
    }
    raw_mapping = {
        str(k): int(v) for k, v in arm["assignment_mapping"].items()
    }

    changed_by_force = []
    for cipher_ordinal in unknown:
        key = str(cipher_ordinal)
        before = unconstrained_mapping.get(key)
        after = forced_mapping.get(key)

        if before != after:
            changed_by_force.append({
                "ciphertext_ordinal": cipher_ordinal,
                "ciphertext": printable(cipher_ordinal),
                "unconstrained_plaintext_ordinal": before,
                "unconstrained_plaintext": printable(before),
                "forced_plaintext_ordinal": after,
                "forced_plaintext": printable(after),
                "is_period_symbol": cipher_ordinal == true_cipher_ordinal,
            })

    selected = final_mapping.get(str(true_cipher_ordinal))
    raw_selected = raw_mapping.get(str(true_cipher_ordinal))

    return {
        "arm": arm_name,
        "available": True,
        "period_ciphertext_ordinal": true_cipher_ordinal,
        "period_ciphertext": printable(true_cipher_ordinal),
        "true_plaintext": repr("."),
        "true_candidate_score_delta": true_score,
        "true_candidate_rank": true_rank,
        "candidate_count": len(candidates),
        "top_candidates_for_period_symbol": ranked_row[:10],
        "top_cipher_symbols_for_period_column": period_column_competitors[:10],
        "selected_final_plaintext_ordinal": selected,
        "selected_final_plaintext": printable(selected),
        "selected_raw_assignment_plaintext_ordinal": raw_selected,
        "selected_raw_assignment_plaintext": printable(raw_selected),
        "unconstrained_assignment_objective": unconstrained["objective"],
        "forced_assignment_objective": forced["objective"],
        "forced_objective_minus_unconstrained": (
            forced["objective"] - unconstrained["objective"]
        ),
        "unconstrained_assignment_mapping": unconstrained_mapping,
        "forced_assignment_mapping": forced_mapping,
        "mapping_changes_required_by_force": changed_by_force,
        "number_of_mapping_changes_required": len(changed_by_force),
        "final_score_components": arm.get("score_components", {}),
        "stored_assignment_score": assignment.get("assignment_score"),
        "stored_assignment_score_delta": assignment.get(
            "assignment_score_delta"
        ),
    }


def analyse_episode(task):
    episode = task["episode"]
    plaintext = task["plaintext"]
    episode_id = episode["episode_id"]
    ciphertext = episode["query_ciphertext"]

    true_cipher_ordinal = find_period_cipher_symbol(ciphertext, plaintext)

    if true_cipher_ordinal is None:
        return {
            "episode_id": episode_id,
            "available": False,
            "reason": "No plaintext period occurs in this query.",
        }

    positions = [
        i for i, char in enumerate(plaintext) if char == "."
    ]

    contexts = []
    for position in positions:
        contexts.append({
            "position": position,
            "ciphertext_context": ciphertext[
                max(0, position - 8): min(len(ciphertext), position + 9)
            ],
            "plaintext_context": plaintext[
                max(0, position - 8): min(len(plaintext), position + 9)
            ],
        })

    arms = episode["arms"]

    arm_a = analyse_arm(arms["A"], "A", true_cipher_ordinal)
    arm_b = analyse_arm(arms["B"], "B", true_cipher_ordinal)

    return {
        "episode_id": episode_id,
        "available": True,
        "period_ciphertext_ordinal": true_cipher_ordinal,
        "period_ciphertext": printable(true_cipher_ordinal),
        "period_occurrences": len(positions),
        "period_positions": positions,
        "occurrence_contexts": contexts,
        "arm_A": arm_a,
        "arm_B": arm_b,
        "A_vs_B": {
            "both_available": arm_a.get("available") and arm_b.get("available"),
            "A_rank": arm_a.get("true_candidate_rank"),
            "B_rank": arm_b.get("true_candidate_rank"),
            "A_score": arm_a.get("true_candidate_score_delta"),
            "B_score": arm_b.get("true_candidate_score_delta"),
            "A_forced_penalty": (
                arm_a.get("forced_objective_minus_unconstrained")
            ),
            "B_forced_penalty": (
                arm_b.get("forced_objective_minus_unconstrained")
            ),
        },
    }


def summarise(results):
    valid = [x for x in results if x.get("available")]

    summary = {
        "episodes_with_period": len(valid),
        "arms": {},
    }

    for arm_name in ("arm_A", "arm_B"):
        arm_rows = [
            x[arm_name]
            for x in valid
            if x.get(arm_name, {}).get("available")
        ]

        ranks = [x["true_candidate_rank"] for x in arm_rows]
        penalties = [
            x["forced_objective_minus_unconstrained"]
            for x in arm_rows
        ]

        summary["arms"][arm_name] = {
            "episodes_analysed": len(arm_rows),
            "period_candidate_top1": sum(r == 1 for r in ranks),
            "period_candidate_top3": sum(r <= 3 for r in ranks),
            "period_candidate_top5": sum(r <= 5 for r in ranks),
            "mean_period_candidate_rank": (
                sum(ranks) / len(ranks) if ranks else None
            ),
            "mean_forced_assignment_objective_difference": (
                sum(penalties) / len(penalties) if penalties else None
            ),
            "forced_assignment_objective_differences": penalties,
        }

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="MB-3.7 period evidence and assignment counterfactuals"
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    start = time.perf_counter()

    print("=" * 78)
    print("MB-3.7 — PERIOD EVIDENCE AND ASSIGNMENT COUNTERFACTUALS")
    print("=" * 78)
    print(f"Results: {args.results}")
    print(f"Labels:  {args.labels}")
    print(f"Workers: {args.workers}")
    print("\nLoading frozen MB-3.4 predictions...")

    data = json.loads(args.results.read_text(encoding="utf-8"))
    predictions = data["predictions"]

    print(f"Loaded {len(predictions)} frozen predictions.")
    print("Loading query labels for post-prediction forensics...")

    labels = load_labels(args.labels)

    tasks = []
    for episode in predictions:
        episode_id = episode["episode_id"]
        if episode_id not in labels:
            raise KeyError(f"Missing query label for {episode_id}")

        tasks.append({
            "episode": episode,
            "plaintext": labels[episode_id],
        })

    print("Analysing episodes...")

    if args.workers == 1:
        results = [analyse_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(analyse_episode, tasks))

    summary = summarise(results)

    output = {
        "model": "FlyCipher MB-3.7 Period Evidence Diagnostic",
        "source_model": data.get("model"),
        "source_split": data.get("split"),
        "source_results": str(args.results),
        "query_labels_used_after_predictions": True,
        "oracle_constrained_assignment_is_diagnostic_only": True,
        "workers": args.workers,
        "episodes": len(results),
        "summary": summary,
        "episode_results": results,
        "runtime_seconds": time.perf_counter() - start,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("MB-3.7 SUMMARY")
    print("=" * 78)
    print(f"Episodes analysed: {summary['episodes_with_period']}")

    for arm_name, label in (
        ("arm_A", "ARM A — boundary off"),
        ("arm_B", "ARM B — boundary on"),
    ):
        stats = summary["arms"][arm_name]
        print(f"\n{label}")
        print(
            "  True period candidate rank: "
            f"top-1 {stats['period_candidate_top1']}/"
            f"{stats['episodes_analysed']}, "
            f"top-3 {stats['period_candidate_top3']}/"
            f"{stats['episodes_analysed']}, "
            f"top-5 {stats['period_candidate_top5']}/"
            f"{stats['episodes_analysed']}"
        )
        print(
            "  Mean candidate rank: "
            f"{stats['mean_period_candidate_rank']}"
        )
        print(
            "  Mean forced-minus-unconstrained objective: "
            f"{stats['mean_forced_assignment_objective_difference']}"
        )

    print("\nPER-EPISODE PERIOD ASSIGNMENT")
    print("-" * 78)
    print(
        f"{'Episode':<13} {'Cipher':<10} "
        f"{'A rank':>7} {'A forced Δ':>13} "
        f"{'B rank':>7} {'B forced Δ':>13}"
    )

    for row in results:
        if not row.get("available"):
            print(f"{row['episode_id']:<13} unavailable")
            continue

        a = row["arm_A"]
        b = row["arm_B"]

        print(
            f"{row['episode_id']:<13} "
            f"{row['period_ciphertext']:<10} "
            f"{str(a.get('true_candidate_rank')):>7} "
            f"{a.get('forced_objective_minus_unconstrained', float('nan')):>13.6f} "
            f"{str(b.get('true_candidate_rank')):>7} "
            f"{b.get('forced_objective_minus_unconstrained', float('nan')):>13.6f}"
        )

    print("\n" + "=" * 78)
    print(f"Saved: {args.output}")
    print(f"Runtime: {output['runtime_seconds']:.2f} seconds")
    print("=" * 78)


if __name__ == "__main__":
    main()
