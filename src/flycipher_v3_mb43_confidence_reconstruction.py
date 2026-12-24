#!/usr/bin/env python3
"""
MB-4.3 — Confidence-Aware Candidate Reconstruction

Reads a frozen MB-4.2 artifact and compares four new reconstruction methods.

A_fixed_arm_consensus:
    Rank-weighted consensus using fixed_char_context and frequency_seed.

B_confidence_aware:
    All-candidate votes, with uncertain symbol rows down-weighted.

C_candidate_medoid:
    Selects the complete candidate key that best agrees with the candidate pool.

D_hybrid:
    Confidence-aware assignment plus a prior for the candidate medoid key.

The three original MB-4.2 mappings are retained as controls.

Protocol:
    1. Read frozen MB-4.2 predictions.
    2. Reconstruct all blind predictions.
    3. Save blind predictions to disk.
    4. Only then load target plaintext and query labels for evaluation.

Parallelism:
    Episode-level ProcessPoolExecutor.
    Default 4 workers; configurable with --workers.
"""

from __future__ import annotations

import os

# Prevent numerical-library oversubscription in worker processes.
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = "1"

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "flycipher_v3"

DEFAULT_RESULTS = DATA_DIR / "mb42_validation.json"
DEFAULT_EPISODES = DATA_DIR / "episodes.jsonl"
DEFAULT_LABELS = DATA_DIR / "query_labels.jsonl"
DEFAULT_OUTPUT = DATA_DIR / "mb43_validation_reconstruction.json"

ASCII_SIZE = 128


# ============================================================
# FILE LOADING
# ============================================================

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                rows.append(json.loads(line))

    return rows


# ============================================================
# MAPPING UTILITIES
# ============================================================

def int_mapping(raw: Any) -> dict[int, int]:
    """Convert JSON string-keyed mappings into integer ASCII mappings."""

    if not isinstance(raw, dict):
        return {}

    result = {}

    for key, value in raw.items():
        try:
            cipher_symbol = int(key)
            plain_symbol = int(value)
        except (TypeError, ValueError):
            continue

        if 0 <= cipher_symbol < ASCII_SIZE:
            if 0 <= plain_symbol < ASCII_SIZE:
                result[cipher_symbol] = plain_symbol

    return result


def extract_mapping(candidate: dict[str, Any]) -> dict[int, int]:
    raw = candidate.get("mapping", candidate.get("key", {}))

    if isinstance(raw, dict):
        if "mapping" in raw and isinstance(raw["mapping"], dict):
            raw = raw["mapping"]

    return int_mapping(raw)


def mapping_to_json(mapping: dict[int, int]) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in sorted(mapping.items())
    }


def decode(ciphertext: str, mapping: dict[int, int]) -> str:
    return "".join(
        chr(mapping.get(ord(char), ord(char)))
        for char in ciphertext
    )


def observed_symbols(ciphertext: str) -> list[int]:
    return sorted({
        ord(char)
        for char in ciphertext
        if 0 <= ord(char) < ASCII_SIZE
    })


def get_control_mapping(
    row: dict[str, Any],
    field: str,
) -> dict[int, int]:

    value = row.get(field, {})

    if isinstance(value, dict) and "mapping" in value:
        value = value["mapping"]

    return int_mapping(value)


# ============================================================
# CANDIDATE RANKING
# ============================================================

def candidate_score(candidate: dict[str, Any]) -> float:

    for field in (
        "character_context_score",
        "score",
        "objective_score",
    ):
        value = candidate.get(field)

        if isinstance(value, (int, float)):
            if math.isfinite(float(value)):
                return float(value)

    return float("-inf")


def candidate_arm(candidate: dict[str, Any]) -> str:

    return str(
        candidate.get(
            "arm",
            candidate.get("profile", "unknown"),
        )
    )


def rank_candidates(
    candidates: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], float]]:
    """
    Rank candidates using the common character-context score.

    Rank weight:
        1 / sqrt(rank + 1)
    """

    ordered = sorted(
        candidates,
        key=lambda candidate: (
            candidate_score(candidate),
            str(candidate.get("candidate_id", "")),
        ),
        reverse=True,
    )

    return [
        (candidate, 1.0 / math.sqrt(rank + 1.0))
        for rank, candidate in enumerate(ordered)
    ]


# ============================================================
# WEIGHTED VOTING
# ============================================================

def vote_matrix(
    candidates: list[dict[str, Any]],
    symbols: list[int],
    allowed_arms: set[str] | None = None,
    confidence_scale: bool = False,
    medoid: dict[int, int] | None = None,
    medoid_prior: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build a matrix:

        rows    = observed ciphertext symbols
        columns = possible plaintext ASCII symbols

    Each candidate contributes a rank-weighted vote.
    """

    matrix = np.zeros(
        (len(symbols), ASCII_SIZE),
        dtype=np.float64,
    )

    symbol_to_row = {
        symbol: index
        for index, symbol in enumerate(symbols)
    }

    ranked = rank_candidates(candidates)

    included = 0

    for candidate, rank_weight in ranked:

        if allowed_arms is not None:
            if candidate_arm(candidate) not in allowed_arms:
                continue

        mapping = extract_mapping(candidate)

        if not mapping:
            continue

        included += 1

        for cipher_symbol in symbols:

            plain_symbol = mapping.get(cipher_symbol)

            if plain_symbol is None:
                continue

            matrix[
                symbol_to_row[cipher_symbol],
                plain_symbol,
            ] += rank_weight

    confidence = np.ones(
        len(symbols),
        dtype=np.float64,
    )

    if confidence_scale:

        for row_index in range(len(symbols)):

            row = matrix[row_index]
            total = float(row.sum())

            if total <= 0:
                confidence[row_index] = 0.0
                continue

            probabilities = row[row > 0] / total

            if len(probabilities) <= 1:
                concentration = 1.0

            else:
                entropy = -float(
                    np.sum(
                        probabilities * np.log(probabilities)
                    )
                )

                maximum_entropy = math.log(
                    len(probabilities)
                )

                concentration = max(
                    0.0,
                    1.0 - entropy / maximum_entropy,
                )

            confidence[row_index] = concentration

            # Keep a floor so uncertain rows still participate.
            row_weight = 0.25 + 0.75 * concentration

            matrix[row_index] *= row_weight

    # Add a small complete-key prior from the candidate medoid.
    if medoid is not None and medoid_prior > 0:

        for row_index, cipher_symbol in enumerate(symbols):

            plain_symbol = medoid.get(cipher_symbol)

            if plain_symbol is not None:
                matrix[row_index, plain_symbol] += medoid_prior

    diagnostics = {
        "candidate_count": included,
        "confidence_mean": (
            float(np.mean(confidence))
            if len(confidence)
            else 0.0
        ),
        "confidence_min": (
            float(np.min(confidence))
            if len(confidence)
            else 0.0
        ),
    }

    return matrix, diagnostics


# ============================================================
# INJECTIVE GLOBAL ASSIGNMENT
# ============================================================

def injective_assignment(
    matrix: np.ndarray,
    symbols: list[int],
) -> dict[int, int]:

    if matrix.size == 0:
        return {}

    # Hungarian assignment maximizes total vote weight.
    rows, columns = linear_sum_assignment(-matrix)

    result = {}

    for row_index, column_index in zip(rows, columns):

        cipher_symbol = symbols[int(row_index)]
        plain_symbol = int(column_index)

        result[cipher_symbol] = plain_symbol

    return result


# ============================================================
# WHOLE-CANDIDATE MEDOID
# ============================================================

def weighted_candidate_medoid(
    candidates: list[dict[str, Any]],
    symbols: list[int],
) -> tuple[dict[int, int], dict[str, Any]]:
    """
    Select one complete candidate mapping.

    A candidate receives a high score when its assignments agree with
    other high-ranked candidates.

    Unlike independent symbol voting, this preserves the complete
    mapping structure of an existing candidate.
    """

    ranked = rank_candidates(candidates)

    usable = []

    for candidate, weight in ranked:

        mapping = extract_mapping(candidate)

        if mapping:
            usable.append(
                (mapping, weight, candidate)
            )

    if not usable:

        return {}, {
            "candidate_count": 0,
            "medoid_id": None,
            "agreement": 0.0,
        }

    best_mapping = {}
    best_id = None
    best_score = float("-inf")
    best_agreement = 0.0

    for proposed, _, metadata in usable:

        score = 0.0
        denominator = 0.0

        for other, other_weight, _ in usable:

            for symbol in symbols:

                if symbol not in proposed:
                    continue

                if symbol not in other:
                    continue

                denominator += other_weight

                if proposed[symbol] == other[symbol]:
                    score += other_weight

        if score > best_score:

            best_score = score
            best_mapping = proposed
            best_id = metadata.get("candidate_id")

            best_agreement = (
                score / denominator
                if denominator
                else 0.0
            )

    return best_mapping, {
        "candidate_count": len(usable),
        "medoid_id": best_id,
        "agreement": float(best_agreement),
    }


# ============================================================
# ONE EPISODE: ALL MB-4.3 VARIANTS
# ============================================================

def reconstruct_one(task: dict[str, Any]) -> dict[str, Any]:

    row = task["row"]
    hybrid_prior = float(task["hybrid_prior"])

    ciphertext = row.get(
        "query_ciphertext",
        row.get("ciphertext", ""),
    )

    symbols = observed_symbols(ciphertext)

    candidates = row.get("candidate_pool", [])

    if not isinstance(candidates, list):
        candidates = []

    # --------------------------------------------------------
    # A — FIXED-ARM CONSENSUS
    # --------------------------------------------------------

    fixed_arms = {
        "fixed_char_context",
        "frequency_seed",
    }

    fixed_matrix, fixed_info = vote_matrix(
        candidates,
        symbols,
        allowed_arms=fixed_arms,
    )

    fixed_mapping = injective_assignment(
        fixed_matrix,
        symbols,
    )

    # --------------------------------------------------------
    # B — CONFIDENCE-AWARE ASSIGNMENT
    # --------------------------------------------------------

    confidence_matrix, confidence_info = vote_matrix(
        candidates,
        symbols,
        confidence_scale=True,
    )

    confidence_mapping = injective_assignment(
        confidence_matrix,
        symbols,
    )

    # --------------------------------------------------------
    # C — COMPLETE CANDIDATE MEDOID
    # --------------------------------------------------------

    medoid_mapping, medoid_info = weighted_candidate_medoid(
        candidates,
        symbols,
    )

    # --------------------------------------------------------
    # D — HYBRID
    # --------------------------------------------------------

    hybrid_matrix, hybrid_info = vote_matrix(
        candidates,
        symbols,
        confidence_scale=True,
        medoid=medoid_mapping,
        medoid_prior=hybrid_prior,
    )

    hybrid_mapping = injective_assignment(
        hybrid_matrix,
        symbols,
    )

    # --------------------------------------------------------
    # ORIGINAL MB-4.2 CONTROLS
    # --------------------------------------------------------

    controls = {
        "mb42_combined_consensus": get_control_mapping(
            row,
            "ensemble_consensus",
        ),

        "mb42_refined_consensus": get_control_mapping(
            row,
            "ensemble_refined",
        ),

        "mb42_selected": get_control_mapping(
            row,
            "mapping",
        ),
    }

    variants = {
        "A_fixed_arm_consensus": fixed_mapping,
        "B_confidence_aware": confidence_mapping,
        "C_candidate_medoid": medoid_mapping,
        "D_hybrid": hybrid_mapping,
        **controls,
    }

    return {
        "episode_id": row.get("episode_id"),
        "ciphertext": ciphertext,
        "observed_symbols": symbols,

        "variants": {
            name: mapping_to_json(mapping)
            for name, mapping in variants.items()
        },

        "diagnostics": {
            "fixed_arm": fixed_info,
            "confidence": confidence_info,
            "hybrid": hybrid_info,
            "medoid": medoid_info,
            "hybrid_prior": hybrid_prior,
            "candidate_pool_size": len(candidates),
        },
    }


# ============================================================
# POST-PREDICTION EVALUATION
# ============================================================

def truth_mapping_for_episode(
    episode: dict[str, Any],
    query_plaintext: str,
) -> dict[int, int]:

    ciphertext = (
        episode.get("support_ciphertext", "")
        + episode.get("query_ciphertext", "")
    )

    plaintext = (
        episode.get("support_plaintext", "")
        + query_plaintext
    )

    if len(ciphertext) != len(plaintext):

        raise ValueError(
            f"{episode.get('episode_id')}: "
            f"cipher/plain lengths differ "
            f"({len(ciphertext)} vs {len(plaintext)})"
        )

    mapping = {}

    for cipher_char, plain_char in zip(
        ciphertext,
        plaintext,
    ):

        cipher_symbol = ord(cipher_char)
        plain_symbol = ord(plain_char)

        if cipher_symbol in mapping:

            if mapping[cipher_symbol] != plain_symbol:

                raise ValueError(
                    f"{episode.get('episode_id')}: "
                    "inconsistent true substitution mapping"
                )

        mapping[cipher_symbol] = plain_symbol

    return mapping


def score_predictions(
    blind_rows: list[dict[str, Any]],
    episodes_path: Path,
    labels_path: Path,
) -> dict[str, Any]:

    # IMPORTANT:
    # These files are opened only after blind predictions have been saved.

    episodes = {
        row["episode_id"]: row
        for row in load_jsonl(episodes_path)
    }

    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in load_jsonl(labels_path)
    }

    totals = defaultdict(
        lambda: {
            "correct_chars": 0,
            "total_chars": 0,
            "correct_maps": 0,
            "total_maps": 0,
            "exact_episodes": 0,
            "episodes": 0,
        }
    )

    per_episode = []

    for blind in blind_rows:

        episode_id = blind["episode_id"]

        episode = episodes[episode_id]
        truth = labels[episode_id]

        ciphertext = blind["ciphertext"]
        support_cipher = episode.get("support_ciphertext", "")
        query_cipher = episode.get("query_ciphertext", "")

        if len(ciphertext) == len(truth):
            eval_ciphertext = ciphertext
            eval_truth = truth
        elif (
            support_cipher
            and query_cipher
            and len(ciphertext) == len(support_cipher) + len(query_cipher)
            and len(query_cipher) == len(truth)
        ):
            # MB-4.2 stores full support+query ciphertext in `ciphertext`;
            # evaluate query accuracy against the matching query slice.
            eval_ciphertext = ciphertext[len(support_cipher):]
            eval_truth = truth
        else:
            raise ValueError(
                f"{episode_id}: query lengths differ "
                f"(cipher={len(ciphertext)}, query_cipher={len(query_cipher)}, "
                f"truth={len(truth)})"
            )

        true_mapping = truth_mapping_for_episode(
            episode,
            truth,
        )

        query_symbols = sorted({
            ord(char)
            for char in eval_ciphertext
        })

        episode_result = {
            "episode_id": episode_id,
            "variants": {},
        }

        for name, raw_mapping in blind["variants"].items():

            mapping = int_mapping(raw_mapping)

            prediction = decode(
                eval_ciphertext,
                mapping,
            )

            char_correct = sum(
                predicted == actual
                for predicted, actual in zip(
                    prediction,
                    eval_truth,
                )
            )

            map_correct = sum(
                mapping.get(symbol) == true_mapping.get(symbol)
                for symbol in query_symbols
            )

            exact = prediction == eval_truth

            bucket = totals[name]

            bucket["correct_chars"] += char_correct
            bucket["total_chars"] += len(eval_truth)

            bucket["correct_maps"] += map_correct
            bucket["total_maps"] += len(query_symbols)

            bucket["exact_episodes"] += int(exact)
            bucket["episodes"] += 1

            wrong_symbols = []

            for symbol in query_symbols:

                if mapping.get(symbol) == true_mapping.get(symbol):
                    continue

                wrong_symbols.append({
                    "cipher": symbol,
                    "predicted_plain": mapping.get(symbol),
                    "true_plain": true_mapping.get(symbol),
                    "query_occurrences": eval_ciphertext.count(
                        chr(symbol)
                    ),
                })

            episode_result["variants"][name] = {
                "character_accuracy": (
                    char_correct / len(eval_truth)
                    if eval_truth
                    else 0.0
                ),

                "mapping_accuracy": (
                    map_correct / len(query_symbols)
                    if query_symbols
                    else 0.0
                ),

                "exact_plaintext": exact,
                "wrong_symbols": wrong_symbols,
            }

        per_episode.append(episode_result)

    summary = {}

    for name, values in totals.items():

        summary[name] = {
            "character_accuracy": (
                values["correct_chars"] / values["total_chars"]
                if values["total_chars"]
                else 0.0
            ),

            "mapping_accuracy": (
                values["correct_maps"] / values["total_maps"]
                if values["total_maps"]
                else 0.0
            ),

            "exact_plaintext_episodes": int(
                values["exact_episodes"]
            ),

            "episodes": int(values["episodes"]),

            "correct_characters": int(
                values["correct_chars"]
            ),

            "total_characters": int(
                values["total_chars"]
            ),

            "correct_mappings": int(
                values["correct_maps"]
            ),

            "total_mappings": int(
                values["total_maps"]
            ),
        }

    return {
        "summary": summary,
        "per_episode": per_episode,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
    )

    parser.add_argument(
        "--episodes",
        type=Path,
        default=DEFAULT_EPISODES,
    )

    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS,
    )

    parser.add_argument(
        "--split",
        default="validation",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--hybrid-prior",
        type=float,
        default=0.20,
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    if args.hybrid_prior < 0:
        parser.error("--hybrid-prior must be nonnegative")

    started = time.time()

    # --------------------------------------------------------
    # LOAD FROZEN MB-4.2 PREDICTIONS
    # --------------------------------------------------------

    print("Loading frozen MB-4.2 artifact...")

    artifact = load_json(args.results)

    artifact_split = artifact.get("split")

    if artifact_split and artifact_split != args.split:

        raise ValueError(
            f"Artifact split is {artifact_split!r}, "
            f"not requested split {args.split!r}"
        )

    metadata = artifact.get("metadata", {})

    if metadata.get(
        "target_plaintext_support_used_for_prediction"
    ) is True:

        raise ValueError(
            "Refusing artifact: target plaintext support "
            "was used during prediction."
        )

    if metadata.get(
        "target_query_labels_loaded_before_prediction"
    ) is True:

        raise ValueError(
            "Refusing artifact: query labels were loaded "
            "before prediction."
        )

    source_rows = artifact.get("predictions", [])

    if not source_rows:
        raise ValueError("No predictions found in MB-4.2 artifact")

    print(f"Loaded {len(source_rows)} MB-4.2 prediction rows.")

    # --------------------------------------------------------
    # BLIND RECONSTRUCTION
    # --------------------------------------------------------

    tasks = [
        {
            "row": row,
            "hybrid_prior": args.hybrid_prior,
        }
        for row in source_rows
    ]

    blind_rows = []

    print()
    print("Running MB-4.3 reconstruction...")
    print(f"Workers: {args.workers}")

    if args.workers == 1:

        for task in tasks:
            blind_rows.append(reconstruct_one(task))

    else:

        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as pool:

            futures = [
                pool.submit(reconstruct_one, task)
                for task in tasks
            ]

            for future in as_completed(futures):
                blind_rows.append(future.result())

        blind_rows.sort(
            key=lambda row: str(row["episode_id"])
        )

    prediction_runtime = time.time() - started

    # --------------------------------------------------------
    # SAVE BLIND PREDICTIONS BEFORE LOADING LABELS
    # --------------------------------------------------------

    output_path = (
        args.output
        if args.output is not None
        else DATA_DIR / f"mb43_{args.split}_reconstruction.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    blind_artifact = {
        "experiment": (
            "MB-4.3 confidence-aware candidate reconstruction"
        ),

        "split": args.split,

        "source_mb42_results": str(args.results),

        "prediction_protocol": {
            "target_plaintext_support_characters": 0,
            "target_plaintext_support_used_for_prediction": False,
            "target_query_labels_loaded_before_prediction": False,
            "candidate_pool_source": "frozen MB-4.2 artifact",
            "workers": args.workers,
            "hybrid_prior": args.hybrid_prior,
        },

        "predictions": blind_rows,

        "prediction_runtime_seconds": prediction_runtime,

        "evaluation": None,
    }

    output_path.write_text(
        json.dumps(
            blind_artifact,
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("Blind predictions saved.")
    print("Now loading validation labels for post-prediction evaluation.")

    # --------------------------------------------------------
    # POST-PREDICTION EVALUATION
    # --------------------------------------------------------

    evaluation = score_predictions(
        blind_rows,
        args.episodes,
        args.labels,
    )

    blind_artifact["evaluation"] = evaluation

    blind_artifact["evaluation_runtime_seconds"] = (
        time.time() - started
    )

    output_path.write_text(
        json.dumps(
            blind_artifact,
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print(
        f"MB-4.3 — CONFIDENCE-AWARE CANDIDATE RECONSTRUCTION "
        f"| {args.split.upper()}"
    )
    print("=" * 100)

    print(
        f"{'Variant':32s}"
        f"{'Character':>13s}"
        f"{'Mapping':>13s}"
        f"{'Exact':>12s}"
    )

    print("-" * 100)

    for name, metrics in evaluation["summary"].items():

        print(
            f"{name:32s}"
            f"{metrics['character_accuracy'] * 100:12.3f}%"
            f"{metrics['mapping_accuracy'] * 100:12.3f}%"
            f"{metrics['exact_plaintext_episodes']:>5d}/"
            f"{metrics['episodes']:<5d}"
        )

    print("-" * 100)

    print(
        f"Prediction runtime : "
        f"{prediction_runtime:.2f} seconds"
    )

    print(
        f"Total runtime      : "
        f"{blind_artifact['evaluation_runtime_seconds']:.2f} seconds"
    )

    print(f"Workers            : {args.workers}")
    print(f"Hybrid prior       : {args.hybrid_prior}")
    print(f"Output             : {output_path}")

    print("=" * 100)


if __name__ == "__main__":
    main()
