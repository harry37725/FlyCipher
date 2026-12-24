#!/usr/bin/env python3
"""
FlyCipher V3 — MB-1.7 Blocked Readout Experiment

Leakage-resistant evaluation of ciphertext-centre-symbol information
in the existing KC and MBON representations.

Evaluation:
    - Five contiguous outer test folds.
    - Four-position guard band around each test fold.
    - Three-fold blocked alpha selection inside each outer training set.
    - Majority, nearest-centroid and ridge readouts.
    - No plaintext, query labels, or substitution key loaded.

The encoder is unchanged from MB-1.6.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from flycipher_v3_mb import (
    DEFAULT_EDGES,
    DEFAULT_ANNOTATIONS,
    DEFAULT_DATASET,
    FlyWireMushroomBody,
    load_biology,
)


ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def load_episode(dataset_dir: Path, episode_id: str):
    path = dataset_dir / "episodes.jsonl"

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    fallback = None

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            episode = json.loads(line)

            if episode.get("episode_id") == episode_id:
                return episode

            if fallback is None and episode.get("split") == "train":
                fallback = episode

    if fallback is not None:
        print(
            f"WARNING: {episode_id!r} not found. "
            f"Using {fallback['episode_id']!r} instead."
        )
        return fallback

    raise ValueError("No training episode found.")


def extract_representations(model, text: str):
    """Extract KC and MBON vectors without loading plaintext."""

    if not text:
        raise ValueError("Query ciphertext is empty.")

    for i, char in enumerate(text):
        if not 0 <= ord(char) < 128:
            raise ValueError(f"Non-ASCII character at position {i}.")

    kc_rows = np.empty(
        (len(text), model.n_kc),
        dtype=np.float32,
    )

    mbon_rows = np.empty(
        (len(text), model.n_mbon),
        dtype=np.float32,
    )

    structural64 = model.structural.astype(np.float64)

    for i in range(len(text)):
        kc = model.kc_activity(text, i)

        mbon = np.sum(
            structural64 * kc.astype(np.float64)[None, :],
            axis=1,
        )

        peak = float(mbon.max())

        if peak > 0:
            mbon /= peak

        kc_rows[i] = kc
        mbon_rows[i] = mbon.astype(np.float32)

        if (i + 1) % 200 == 0 or i + 1 == len(text):
            print(
                f"\rEncoded {i + 1:,}/{len(text):,} positions",
                end="",
                flush=True,
            )

    print()
    return kc_rows, mbon_rows


def normalise_rows(x: np.ndarray):
    """Convert to float64 and safely L2-normalise each row."""

    x = np.asarray(x, dtype=np.float64)

    if not np.isfinite(x).all():
        raise ValueError("Representation contains non-finite values.")

    norms = np.linalg.norm(x, axis=1, keepdims=True)

    if np.any(norms <= 1e-15):
        raise ValueError("Representation contains zero-norm rows.")

    result = x / norms

    if not np.isfinite(result).all():
        raise ValueError("Normalisation produced non-finite values.")

    return result


def blocked_outer_folds(n_positions: int, n_folds: int):
    """Divide the original sequence into contiguous test blocks."""

    if n_folds < 2:
        raise ValueError("At least two folds are required.")

    if n_positions < n_folds * 2:
        raise ValueError("Sequence is too short for the requested folds.")

    all_indices = np.arange(n_positions, dtype=np.int64)

    return [
        np.asarray(block, dtype=np.int64)
        for block in np.array_split(all_indices, n_folds)
    ]


def remove_guard_positions(
    candidate_train: np.ndarray,
    protected_positions: np.ndarray,
    guard: int,
):
    """
    Remove training centres too close to protected centres.

    A context window has radius two. A four-position guard means
    retained training centres are at least five positions away
    from every protected centre.
    """

    if len(candidate_train) == 0 or len(protected_positions) == 0:
        return candidate_train

    protected = np.sort(protected_positions)

    insertion = np.searchsorted(
        protected,
        candidate_train,
        side="left",
    )

    left_index = np.clip(insertion - 1, 0, len(protected) - 1)
    right_index = np.clip(insertion, 0, len(protected) - 1)

    left_distance = np.abs(
        candidate_train - protected[left_index]
    )
    right_distance = np.abs(
        candidate_train - protected[right_index]
    )

    min_distance = np.minimum(left_distance, right_distance)

    return candidate_train[min_distance > guard]


def make_blocked_cv_folds(
    train_indices: np.ndarray,
    n_folds: int,
    guard: int,
):
    """
    Split training positions into ordered validation chunks.

    Each validation chunk is evaluated against training positions
    outside its guard band. Original sequence positions are retained;
    gaps are not treated as adjacent.
    """

    ordered = np.sort(np.asarray(train_indices, dtype=np.int64))
    chunks = np.array_split(ordered, n_folds)

    folds = []

    for validation in chunks:
        if len(validation) == 0:
            continue

        inner_candidates = ordered[
            ~np.isin(ordered, validation)
        ]

        inner_train = remove_guard_positions(
            inner_candidates,
            validation,
            guard,
        )

        if len(inner_train) == 0:
            continue

        folds.append((inner_train, validation))

    return folds


def macro_accuracy(y_true, y_pred):
    """Mean per-class recall over classes present in y_true."""

    scores = []

    for label in np.unique(y_true):
        mask = y_true == label
        scores.append(float(np.mean(y_pred[mask] == label)))

    return float(np.mean(scores)) if scores else 0.0


def nearest_centroid_predict(x_train, y_train, x_test):
    labels = np.unique(y_train)

    centroids = np.vstack([
        x_train[y_train == label].mean(axis=0)
        for label in labels
    ])

    norms = np.linalg.norm(centroids, axis=1, keepdims=True)

    centroids = np.divide(
        centroids,
        norms,
        out=np.zeros_like(centroids),
        where=norms > 1e-15,
    )

    similarities = np.einsum(
        "ij,kj->ik",
        x_test,
        centroids,
        optimize=False,
    )

    if not np.isfinite(similarities).all():
        raise ValueError("Non-finite centroid similarities.")

    return labels[np.argmax(similarities, axis=1)]


def ridge_predict(x_train, y_train, x_test, alpha):
    """Kernel ridge classifier using sample-space linear algebra."""

    labels = np.unique(y_train)

    label_to_index = {
        label: i for i, label in enumerate(labels)
    }

    targets = np.zeros(
        (len(y_train), len(labels)),
        dtype=np.float64,
    )

    for i, label in enumerate(y_train):
        targets[i, label_to_index[label]] = 1.0

    kernel_train = np.einsum(
        "ij,kj->ik",
        x_train,
        x_train,
        optimize=False,
    )

    kernel_test = np.einsum(
        "ij,kj->ik",
        x_test,
        x_train,
        optimize=False,
    )

    system = kernel_train.copy()
    system.flat[::len(system) + 1] += alpha

    coefficients = np.linalg.solve(system, targets)

    scores = np.einsum(
        "ij,jk->ik",
        kernel_test,
        coefficients,
        optimize=False,
    )

    if not np.isfinite(scores).all():
        raise ValueError("Ridge produced non-finite predictions.")

    return labels[np.argmax(scores, axis=1)]


def select_alpha(
    x,
    y,
    train_indices,
    seed,
    guard,
    n_folds=3,
):
    """Choose alpha using only blocked folds within outer training data."""

    folds = make_blocked_cv_folds(
        train_indices,
        n_folds=n_folds,
        guard=guard,
    )

    if not folds:
        raise ValueError(
            "No usable inner blocked CV folds. "
            "Try fewer folds or a shorter guard band."
        )

    results = []

    for alpha in ALPHAS:
        all_true = []
        all_pred = []

        for inner_train, inner_valid in folds:
            prediction = ridge_predict(
                x[inner_train],
                y[inner_train],
                x[inner_valid],
                alpha,
            )

            all_true.extend(y[inner_valid].tolist())
            all_pred.extend(prediction.tolist())

        score = macro_accuracy(
            np.asarray(all_true),
            np.asarray(all_pred),
        )

        results.append((score, alpha))

    # Highest macro score wins; smaller alpha breaks ties.
    results.sort(
        key=lambda item: (item[0], -item[1]),
        reverse=True,
    )

    return results[0][1], results


def evaluate_blocked(
    name,
    features,
    y,
    outer_folds,
    guard,
    seed,
):
    x = normalise_rows(features)

    centroid_predictions = np.full(
        len(y),
        -1,
        dtype=np.int16,
    )

    ridge_predictions = np.full(
        len(y),
        -1,
        dtype=np.int16,
    )

    majority_predictions = np.full(
        len(y),
        -1,
        dtype=np.int16,
    )

    fold_details = []

    print(f"\n{name} READOUT")
    print("-" * 72)

    for fold_id, test_indices in enumerate(outer_folds):
        candidate_train = np.setdiff1d(
            np.arange(len(y), dtype=np.int64),
            test_indices,
            assume_unique=True,
        )

        train_indices = remove_guard_positions(
            candidate_train,
            test_indices,
            guard,
        )

        if len(train_indices) == 0:
            raise ValueError(f"Fold {fold_id + 1} has no training data.")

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

        centroid_acc = float(
            np.mean(centroid_pred == y_test)
        )
        ridge_acc = float(
            np.mean(ridge_pred == y_test)
        )

        fold_details.append({
            "fold": fold_id + 1,
            "train_positions": int(len(train_indices)),
            "test_positions": int(len(test_indices)),
            "train_classes": int(len(np.unique(y_train))),
            "test_classes": int(len(np.unique(y_test))),
            "selected_alpha": float(alpha),
            "centroid_accuracy": centroid_acc,
            "ridge_accuracy": ridge_acc,
        })

        print(
            f"Fold {fold_id + 1}/{len(outer_folds)} | "
            f"train={len(train_indices):4,} | "
            f"test={len(test_indices):4,} | "
            f"classes={len(np.unique(y_train)):2,}/"
            f"{len(np.unique(y_test)):2,} | "
            f"alpha={alpha:<6} | "
            f"centroid={centroid_acc * 100:6.2f}% | "
            f"ridge={ridge_acc * 100:6.2f}%"
        )

    if (
        np.any(centroid_predictions < 0)
        or np.any(ridge_predictions < 0)
        or np.any(majority_predictions < 0)
    ):
        raise RuntimeError("Some query positions were not evaluated.")

    results = {
        "majority_accuracy": float(
            np.mean(majority_predictions == y)
        ),
        "centroid_accuracy": float(
            np.mean(centroid_predictions == y)
        ),
        "centroid_macro_accuracy": macro_accuracy(
            y,
            centroid_predictions,
        ),
        "ridge_accuracy": float(
            np.mean(ridge_predictions == y)
        ),
        "ridge_macro_accuracy": macro_accuracy(
            y,
            ridge_predictions,
        ),
        "folds": fold_details,
    }

    print("\nAGGREGATED BLOCKED RESULTS")
    print(f"Majority accuracy:          {results['majority_accuracy'] * 100:.2f}%")
    print(f"Centroid accuracy:          {results['centroid_accuracy'] * 100:.2f}%")
    print(f"Centroid macro accuracy:    {results['centroid_macro_accuracy'] * 100:.2f}%")
    print(f"Ridge accuracy:             {results['ridge_accuracy'] * 100:.2f}%")
    print(f"Ridge macro accuracy:       {results['ridge_macro_accuracy'] * 100:.2f}%")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher V3 MB-1.7 blocked readout experiment"
    )

    parser.add_argument("--edges", type=Path, default=DEFAULT_EDGES)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", type=str, default="train__001")
    parser.add_argument("--active-kc", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--guard", type=int, default=4)

    args = parser.parse_args()

    if args.guard < 0:
        raise ValueError("--guard cannot be negative.")

    print("\nFLYCIPHER V3 — MB-1.7 BLOCKED READOUT")
    print("=" * 72)
    print(f"Outer folds:       {args.folds}")
    print(f"Guard band:        {args.guard} positions")
    print("Split strategy:    contiguous blocks")
    print("Alpha selection:   blocked CV on training data only")

    biology = load_biology(
        args.edges,
        args.annotations,
    )

    model = FlyWireMushroomBody(
        biology,
        active_kc=args.active_kc,
        seed=args.seed,
    )

    episode = load_episode(
        args.dataset,
        args.episode,
    )

    ciphertext = episode["query_ciphertext"]

    # Only ciphertext is used. No plaintext, key, or query labels.
    y = np.fromiter(
        (ord(char) for char in ciphertext),
        dtype=np.int16,
        count=len(ciphertext),
    )

    kc_features, mbon_features = extract_representations(
        model,
        ciphertext,
    )

    outer_folds = blocked_outer_folds(
        len(ciphertext),
        args.folds,
    )

    print("\nDATASET")
    print("-" * 72)
    print(f"Episode:                  {episode['episode_id']}")
    print(f"Split:                    {episode['split']}")
    print(f"Query positions:          {len(ciphertext):,}")
    print(f"Distinct ciphertext chars:{len(np.unique(y)):>5}")
    print(f"KC dimensions:             {kc_features.shape[1]:,}")
    print(f"MBON dimensions:           {mbon_features.shape[1]:,}")

    print("\nOUTER TEST BLOCKS")
    for i, block in enumerate(outer_folds):
        print(
            f"Fold {i + 1}: positions "
            f"{block[0]:,}–{block[-1]:,} "
            f"({len(block):,} positions)"
        )

    kc_results = evaluate_blocked(
        "KENYON CELL",
        kc_features,
        y,
        outer_folds,
        args.guard,
        args.seed + 100,
    )

    mbon_results = evaluate_blocked(
        "MBON",
        mbon_features,
        y,
        outer_folds,
        args.guard,
        args.seed + 200,
    )

    print("\nFINAL COMPARISON — BLOCKED EVALUATION")
    print("=" * 72)
    print(f"{'Readout':<26}{'Accuracy':>12}{'Macro accuracy':>18}")
    print("-" * 56)

    print(
        f"{'KC centroid':<26}"
        f"{kc_results['centroid_accuracy'] * 100:>11.2f}%"
        f"{kc_results['centroid_macro_accuracy'] * 100:>16.2f}%"
    )

    print(
        f"{'KC ridge':<26}"
        f"{kc_results['ridge_accuracy'] * 100:>11.2f}%"
        f"{kc_results['ridge_macro_accuracy'] * 100:>16.2f}%"
    )

    print(
        f"{'MBON centroid':<26}"
        f"{mbon_results['centroid_accuracy'] * 100:>11.2f}%"
        f"{mbon_results['centroid_macro_accuracy'] * 100:>16.2f}%"
    )

    print(
        f"{'MBON ridge':<26}"
        f"{mbon_results['ridge_accuracy'] * 100:>11.2f}%"
        f"{mbon_results['ridge_macro_accuracy'] * 100:>16.2f}%"
    )

    print(
        f"{'KC majority baseline':<26}"
        f"{kc_results['majority_accuracy'] * 100:>11.2f}%"
    )

    print(
        f"{'MBON majority baseline':<26}"
        f"{mbon_results['majority_accuracy'] * 100:>11.2f}%"
    )

    print("\nINTEGRITY")
    print("-" * 72)
    print("Query plaintext loaded:    NO")
    print("Substitution key loaded:   NO")
    print("Query labels loaded:       NO")
    print("Contiguous test blocks:    YES")
    print(f"Guard band:                {args.guard} positions")
    print("Blocked alpha selection:   YES")
    print("Evaluation coverage:       100% of query positions")

    print("\nThis is a ciphertext-symbol representation readout,")
    print("not a substitution-cipher decryption benchmark.")


if __name__ == "__main__":
    main()
