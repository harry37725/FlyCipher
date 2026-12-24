#!/usr/bin/env python3
"""
FlyCipher V3 — MB-1.8 Multi-Episode Validation (Parallel)

Evaluates KC and MBON ciphertext-centre-symbol representations across
multiple training episodes.

Protocol:
    - Training episodes only.
    - Five contiguous outer test folds per episode.
    - Four-position guard bands.
    - Three-fold blocked CV for ridge alpha selection.
    - Majority, centroid and ridge readouts.
    - Per-episode and per-character metrics.
    - Query plaintext, query labels and substitution keys are never loaded.

Parallelism:
    - Independent episodes are evaluated in separate processes.
    - FlyWire model is loaded once by the parent process.
    - Each worker receives its own model copy.
    - BLAS/OpenMP threads are limited to one per process.
    - Results are collected and written by the parent process.

Results are saved as JSON. Existing files are not modified.
"""

from __future__ import annotations

import os

# Set before importing NumPy or modules that may import NumPy.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import argparse
import json
import pickle
import time

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from flycipher_v3_mb import (
    DEFAULT_EDGES,
    DEFAULT_ANNOTATIONS,
    DEFAULT_DATASET,
    FlyWireMushroomBody,
    load_biology,
)

from flycipher_v3_mb_block_readout import (
    extract_representations,
    normalise_rows,
    blocked_outer_folds,
    remove_guard_positions,
    nearest_centroid_predict,
    ridge_predict,
    select_alpha,
    macro_accuracy,
)


# ---------------------------------------------------------------------
# Worker state
# ---------------------------------------------------------------------

_WORKER_MODEL = None


def initialise_worker(model):
    """
    Initialise one model copy inside each spawned worker process.
    """

    global _WORKER_MODEL
    _WORKER_MODEL = model


# ---------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------

def load_training_episodes(dataset_dir: Path):
    """
    Load metadata and query ciphertext for training episodes only.

    Query plaintext, query labels and substitution keys are not loaded.
    """

    path = dataset_dir / "episodes.jsonl"

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    episodes = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:

            if not line.strip():
                continue

            episode = json.loads(line)

            if episode.get("split") != "train":
                continue

            if "query_ciphertext" not in episode:
                raise ValueError(
                    f"Missing query ciphertext in "
                    f"{episode.get('episode_id')}"
                )

            episodes.append({
                "episode_id": episode["episode_id"],
                "split": episode["split"],
                "query_ciphertext": episode["query_ciphertext"],
            })

    if not episodes:
        raise ValueError("No training episodes found.")

    return episodes


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def safe_std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def calculate_class_metrics(y_true, y_pred):
    """Calculate precision, recall and F1 for each observed ASCII symbol."""

    results = {}

    for label in np.unique(y_true):

        true_positive = int(
            np.sum((y_true == label) & (y_pred == label))
        )

        false_positive = int(
            np.sum((y_true != label) & (y_pred == label))
        )

        false_negative = int(
            np.sum((y_true == label) & (y_pred != label))
        )

        support = true_positive + false_negative
        predicted = true_positive + false_positive

        precision = (
            true_positive / predicted if predicted else 0.0
        )

        recall = (
            true_positive / support if support else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        results[int(label)] = {
            "support": support,
            "predicted": predicted,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return results


def add_class_counts(destination, source):
    """Accumulate class confusion counts across episodes."""

    for label, metrics in source.items():

        current = destination[label]

        for field in (
            "support",
            "predicted",
            "true_positive",
            "false_positive",
            "false_negative",
        ):
            current[field] += metrics[field]


def finalise_class_counts(counts):
    """Convert accumulated counts to aggregate class metrics."""

    results = {}

    for label, metrics in sorted(counts.items()):

        tp = metrics["true_positive"]
        fp = metrics["false_positive"]
        fn = metrics["false_negative"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        results[str(label)] = {
            **metrics,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return results


# ---------------------------------------------------------------------
# Representation evaluation
# ---------------------------------------------------------------------

def evaluate_representation(
    name,
    features,
    y,
    folds,
    guard,
    seed,
):
    """Run blocked centroid and ridge evaluation for one representation."""

    x = normalise_rows(features)

    centroid_predictions = np.full(
        len(y), -1, dtype=np.int16
    )

    ridge_predictions = np.full(
        len(y), -1, dtype=np.int16
    )

    majority_predictions = np.full(
        len(y), -1, dtype=np.int16
    )

    fold_results = []

    for fold_id, test_indices in enumerate(folds):

        all_indices = np.arange(
            len(y),
            dtype=np.int64,
        )

        candidate_train = np.setdiff1d(
            all_indices,
            test_indices,
            assume_unique=True,
        )

        train_indices = remove_guard_positions(
            candidate_train,
            test_indices,
            guard,
        )

        if len(train_indices) == 0:
            raise ValueError(
                f"{name}: no training positions in fold "
                f"{fold_id + 1}"
            )

        x_train = x[train_indices]
        x_test = x[test_indices]

        y_train = y[train_indices]
        y_test = y[test_indices]

        centroid_pred = nearest_centroid_predict(
            x_train,
            y_train,
            x_test,
        )

        alpha, cv_results = select_alpha(
            x,
            y,
            train_indices,
            seed + fold_id,
            guard,
        )

        ridge_pred = ridge_predict(
            x_train,
            y_train,
            x_test,
            alpha,
        )

        majority_label = np.bincount(
            y_train.astype(np.int64),
            minlength=128,
        ).argmax()

        majority_pred = np.full(
            len(test_indices),
            majority_label,
            dtype=np.int16,
        )

        centroid_predictions[test_indices] = centroid_pred
        ridge_predictions[test_indices] = ridge_pred
        majority_predictions[test_indices] = majority_pred

        fold_results.append({
            "fold": fold_id + 1,
            "train_positions": int(len(train_indices)),
            "test_positions": int(len(test_indices)),
            "train_classes": int(len(np.unique(y_train))),
            "test_classes": int(len(np.unique(y_test))),
            "selected_alpha": float(alpha),
            "centroid_accuracy": float(
                np.mean(centroid_pred == y_test)
            ),
            "ridge_accuracy": float(
                np.mean(ridge_pred == y_test)
            ),
            "majority_accuracy": float(
                np.mean(majority_pred == y_test)
            ),
            "ridge_cv": [
                {
                    "alpha": float(candidate_alpha),
                    "macro_accuracy": float(score),
                }
                for score, candidate_alpha in cv_results
            ],
        })

    if (
        np.any(centroid_predictions < 0)
        or np.any(ridge_predictions < 0)
        or np.any(majority_predictions < 0)
    ):
        raise RuntimeError(
            f"{name}: not all positions received predictions."
        )

    return {
        "centroid": {
            "accuracy": float(
                np.mean(centroid_predictions == y)
            ),
            "macro_accuracy": macro_accuracy(
                y,
                centroid_predictions,
            ),
            "class_metrics": calculate_class_metrics(
                y,
                centroid_predictions,
            ),
        },

        "ridge": {
            "accuracy": float(
                np.mean(ridge_predictions == y)
            ),
            "macro_accuracy": macro_accuracy(
                y,
                ridge_predictions,
            ),
            "class_metrics": calculate_class_metrics(
                y,
                ridge_predictions,
            ),
        },

        "majority": {
            "accuracy": float(
                np.mean(majority_predictions == y)
            ),
        },

        "folds": fold_results,
    }


# ---------------------------------------------------------------------
# Parallel episode worker
# ---------------------------------------------------------------------

def process_episode(task):
    """
    Evaluate one episode inside a worker process.

    Each worker receives:
        - Episode number
        - Episode metadata and ciphertext
        - Fold configuration
        - Guard configuration
        - Random seed

    The worker accesses its own initialised model copy.
    """

    episode_number, episode, folds_count, guard, seed = task

    if _WORKER_MODEL is None:
        raise RuntimeError(
            "Worker FlyWire model was not initialised."
        )

    episode_start = time.time()

    episode_id = episode["episode_id"]
    ciphertext = episode["query_ciphertext"]

    y = np.fromiter(
        (ord(char) for char in ciphertext),
        dtype=np.int16,
        count=len(ciphertext),
    )

    if len(ciphertext) < folds_count * 2:

        return {
            "episode_number": episode_number,
            "skipped": True,
            "episode_id": episode_id,
            "reason": (
                f"Too short for {folds_count} folds."
            ),
        }

    # Query ciphertext only is supplied to the encoder.
    kc_features, mbon_features = extract_representations(
        _WORKER_MODEL,
        ciphertext,
    )

    folds = blocked_outer_folds(
        len(ciphertext),
        folds_count,
    )

    episode_seed = seed + episode_number * 1000

    kc_results = evaluate_representation(
        "KC",
        kc_features,
        y,
        folds,
        guard,
        episode_seed,
    )

    mbon_results = evaluate_representation(
        "MBON",
        mbon_features,
        y,
        folds,
        guard,
        episode_seed + 500,
    )

    result = {
        "episode_id": episode_id,
        "split": episode["split"],
        "query_positions": len(ciphertext),
        "distinct_symbols": int(len(np.unique(y))),
        "kc": kc_results,
        "mbon": mbon_results,
    }

    return {
        "episode_number": episode_number,
        "skipped": False,
        "result": result,
        "elapsed_seconds": time.time() - episode_start,
    }


# ---------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------

def summarise_episode_results(
    episode_results,
    representation,
    method,
):

    values = [
        item[representation][method]["accuracy"]
        for item in episode_results
    ]

    macro_values = [
        item[representation][method]["macro_accuracy"]
        for item in episode_results
        if "macro_accuracy" in item[representation][method]
    ]

    return {
        "mean_accuracy": float(np.mean(values)),
        "median_accuracy": float(np.median(values)),
        "std_accuracy": safe_std(values),
        "min_accuracy": float(np.min(values)),
        "max_accuracy": float(np.max(values)),

        "mean_macro_accuracy": (
            float(np.mean(macro_values))
            if macro_values else None
        ),

        "median_macro_accuracy": (
            float(np.median(macro_values))
            if macro_values else None
        ),

        "std_macro_accuracy": (
            safe_std(macro_values)
            if macro_values else None
        ),
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "FlyCipher V3 MB-1.8 "
            "parallel multi-episode validation"
        )
    )

    parser.add_argument(
        "--edges",
        type=Path,
        default=DEFAULT_EDGES,
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--active-kc",
        type=int,
        default=48,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--guard",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "Limit number of episodes for a quick test; "
            "0 means all."
        ),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help=(
            "Number of parallel episode workers. "
            "Default: 4."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/flycipher_v3/"
            "mb18_multiepisode_results.json"
        ),
    )

    args = parser.parse_args()

    if args.limit < 0:
        raise ValueError("--limit cannot be negative.")

    if args.guard < 0:
        raise ValueError("--guard cannot be negative.")

    if args.folds < 2:
        raise ValueError("--folds must be at least 2.")

    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")

    print(
        "\nFLYCIPHER V3 — "
        "MB-1.8 MULTI-EPISODE VALIDATION"
    )

    print("=" * 76)

    print(f"Outer folds:       {args.folds}")
    print(f"Guard band:        {args.guard}")
    print("Alpha selection:   blocked CV")
    print("Readouts:          centroid and ridge")
    print("Data split:        training episodes only")
    print(f"Workers:           {args.workers}")

    episodes = load_training_episodes(
        args.dataset
    )

    if args.limit:
        episodes = episodes[:args.limit]

    print(
        f"Training episodes: {len(episodes)}"
    )

    print("\nLoading FlyWire biology...")

    biology = load_biology(
        args.edges,
        args.annotations,
    )

    model = FlyWireMushroomBody(
        biology,
        active_kc=args.active_kc,
        seed=args.seed,
    )

    # -------------------------------------------------------------
    # Initialise aggregate counters in the parent process.
    # -------------------------------------------------------------

    class_fields = (
        "support",
        "predicted",
        "true_positive",
        "false_positive",
        "false_negative",
    )

    class_counts = {
        name: defaultdict(
            lambda: {
                field: 0
                for field in class_fields
            }
        )

        for name in (
            "kc_centroid",
            "kc_ridge",
            "mbon_centroid",
            "mbon_ridge",
        )
    }

    # -------------------------------------------------------------
    # Prepare independent episode tasks.
    # -------------------------------------------------------------

    tasks = [
        (
            episode_number,
            episode,
            args.folds,
            args.guard,
            args.seed,
        )

        for episode_number, episode in enumerate(
            episodes,
            start=1,
        )
    ]

    print("\nChecking model serialisation...")

    try:

        model_bytes = pickle.dumps(
            model,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

        model_size_mb = (
            len(model_bytes) / (1024 * 1024)
        )

        del model_bytes

    except Exception as exc:

        raise RuntimeError(
            "FlyWire model cannot be serialised for "
            "multiprocessing. No episodes were started. "
            f"Underlying error: {exc}"
        ) from exc

    print(
        f"Model serialisation: OK "
        f"({model_size_mb:.2f} MB)"
    )

    print(
        f"\nStarting {args.workers} worker processes..."
    )

    total_start = time.time()

    completed_results = {}

    # -------------------------------------------------------------
    # Multiprocessing.
    # -------------------------------------------------------------

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(model,),
    ) as executor:

        futures = {
            executor.submit(
                process_episode,
                task,
            ): task[0]

            for task in tasks
        }

        completed = 0

        for future in as_completed(futures):

            episode_number = futures[future]
            completed += 1

            worker_result = future.result()

            if worker_result["skipped"]:

                print(
                    f"\n[{completed}/{len(tasks)}] "
                    f"Skipping "
                    f"{worker_result['episode_id']}: "
                    f"{worker_result['reason']}"
                )

                continue

            result = worker_result["result"]

            completed_results[
                episode_number
            ] = result

            print(
                f"\n[{completed}/{len(tasks)}] "
                f"{result['episode_id']} "
                f"| chars="
                f"{result['query_positions']:,} "
                f"| alphabet="
                f"{result['distinct_symbols']}"
            )

            print(
                f"  KC ridge:   "
                f"{result['kc']['ridge']['accuracy'] * 100:6.2f}% "
                f"(macro "
                f"{result['kc']['ridge']['macro_accuracy'] * 100:6.2f}%)"
            )

            print(
                f"  MBON ridge: "
                f"{result['mbon']['ridge']['accuracy'] * 100:6.2f}% "
                f"(macro "
                f"{result['mbon']['ridge']['macro_accuracy'] * 100:6.2f}%)"
            )

            print(
                f"  Episode time: "
                f"{worker_result['elapsed_seconds']:.1f}s"
            )

    # -------------------------------------------------------------
    # Restore deterministic episode order.
    # -------------------------------------------------------------

    episode_results = [
        completed_results[number]
        for number in sorted(completed_results)
    ]

    if not episode_results:
        raise RuntimeError(
            "No episodes were successfully evaluated."
        )

    # -------------------------------------------------------------
    # Aggregate class metrics in the parent process.
    # -------------------------------------------------------------

    for result in episode_results:

        add_class_counts(
            class_counts["kc_centroid"],
            result["kc"]["centroid"]["class_metrics"],
        )

        add_class_counts(
            class_counts["kc_ridge"],
            result["kc"]["ridge"]["class_metrics"],
        )

        add_class_counts(
            class_counts["mbon_centroid"],
            result["mbon"]["centroid"]["class_metrics"],
        )

        add_class_counts(
            class_counts["mbon_ridge"],
            result["mbon"]["ridge"]["class_metrics"],
        )

    print(
        f"\nSuccessfully evaluated "
        f"{len(episode_results)} of "
        f"{len(episodes)} episodes."
    )

    # -------------------------------------------------------------
    # Summaries.
    # -------------------------------------------------------------

    summaries = {

        "kc_centroid": summarise_episode_results(
            episode_results,
            "kc",
            "centroid",
        ),

        "kc_ridge": summarise_episode_results(
            episode_results,
            "kc",
            "ridge",
        ),

        "mbon_centroid": summarise_episode_results(
            episode_results,
            "mbon",
            "centroid",
        ),

        "mbon_ridge": summarise_episode_results(
            episode_results,
            "mbon",
            "ridge",
        ),
    }

    summaries["kc_majority_mean_accuracy"] = float(
        np.mean([
            item["kc"]["majority"]["accuracy"]
            for item in episode_results
        ])
    )

    summaries["mbon_majority_mean_accuracy"] = float(
        np.mean([
            item["mbon"]["majority"]["accuracy"]
            for item in episode_results
        ])
    )

    aggregate_classes = {
        name: finalise_class_counts(counts)
        for name, counts in class_counts.items()
    }

    elapsed_seconds = time.time() - total_start

    # -------------------------------------------------------------
    # Output.
    # -------------------------------------------------------------

    output = {

        "experiment": "FlyCipher V3 MB-1.8",

        "description": (
            "Parallel multi-episode blocked "
            "ciphertext-centre-symbol readout."
        ),

        "protocol": {

            "episodes_evaluated": len(
                episode_results
            ),

            "episodes_requested": len(episodes),

            "outer_folds": args.folds,

            "guard_positions": args.guard,

            "alpha_selection": (
                "blocked CV on outer training positions"
            ),

            "alphas": [
                0.01,
                0.1,
                1.0,
                10.0,
                100.0,
            ],

            "active_kc": args.active_kc,

            "seed": args.seed,

            "workers": args.workers,

            "parallelisation": (
                "episode-level multiprocessing"
            ),

            "training_splits_only": True,

            "query_plaintext_loaded": False,

            "query_labels_loaded": False,

            "substitution_key_loaded": False,
        },

        "summary": summaries,

        "aggregate_class_metrics": aggregate_classes,

        "episodes": episode_results,

        "elapsed_seconds": elapsed_seconds,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            output,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    # -------------------------------------------------------------
    # Final report.
    # -------------------------------------------------------------

    print("\n\nFINAL MULTI-EPISODE SUMMARY")

    print("=" * 76)

    print(
        f"Episodes evaluated: "
        f"{len(episode_results)}"
    )

    print(
        f"Workers used:       "
        f"{args.workers}"
    )

    print(
        f"Total runtime:      "
        f"{elapsed_seconds:.1f}s"
    )

    print("\nMean episode accuracy")

    print("-" * 76)

    print(
        f"{'Readout':<24}"
        f"{'Mean':>10}"
        f"{'Median':>10}"
        f"{'Std':>10}"
    )

    print("-" * 54)

    for name, key in (

        ("KC centroid", "kc_centroid"),

        ("KC ridge", "kc_ridge"),

        ("MBON centroid", "mbon_centroid"),

        ("MBON ridge", "mbon_ridge"),

    ):

        item = summaries[key]

        print(
            f"{name:<24}"
            f"{item['mean_accuracy'] * 100:>9.2f}%"
            f"{item['median_accuracy'] * 100:>9.2f}%"
            f"{item['std_accuracy'] * 100:>9.2f}%"
        )

    print(
        f"\nKC majority mean:   "
        f"{summaries['kc_majority_mean_accuracy'] * 100:.2f}%"
    )

    print(
        f"MBON majority mean: "
        f"{summaries['mbon_majority_mean_accuracy'] * 100:.2f}%"
    )

    print("\nMean episode macro accuracy")

    print("-" * 76)

    for name, key in (

        ("KC centroid", "kc_centroid"),

        ("KC ridge", "kc_ridge"),

        ("MBON centroid", "mbon_centroid"),

        ("MBON ridge", "mbon_ridge"),

    ):

        item = summaries[key]

        print(
            f"{name:<24}"
            f"{item['mean_macro_accuracy'] * 100:>9.2f}%"
            f"{item['median_macro_accuracy'] * 100:>9.2f}%"
            f"{item['std_macro_accuracy'] * 100:>9.2f}%"
        )

    print("\nINTEGRITY")

    print("-" * 76)

    print("Training episodes only:       YES")
    print("Query plaintext loaded:        NO")
    print("Query labels loaded:           NO")
    print("Substitution key loaded:       NO")
    print("Contiguous outer test blocks:  YES")

    print(
        f"Guard band:                    "
        f"{args.guard}"
    )

    print("Blocked alpha selection:       YES")
    print("Episode-level parallelism:     YES")

    print(
        f"\nResults saved to: {args.output}"
    )

    print(
        "\nThis is a ciphertext-symbol readout experiment,"
    )

    print(
        "not a substitution-cipher decryption benchmark."
    )


if __name__ == "__main__":
    main()
