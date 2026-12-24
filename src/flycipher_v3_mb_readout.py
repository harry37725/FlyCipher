#!/usr/bin/env python3
"""
FlyCipher V3 — MB-1.6 Readout Experiment

Tests how much ciphertext-centre-symbol information can be extracted
from the existing KC and MBON representations.

Classifiers:
    1. Majority baseline
    2. Nearest class centroid
    3. Regularised linear ridge readout

Ridge alpha is selected using cross-validation on training data only.

No plaintext or substitution key is loaded.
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
    """Extract KC and MBON vectors without loading any plaintext."""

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
    """Convert to float64 and L2-normalise each row safely."""

    x = np.asarray(x, dtype=np.float64)

    if not np.isfinite(x).all():
        raise ValueError("Representation contains non-finite values.")

    norms = np.linalg.norm(x, axis=1, keepdims=True)

    if np.any(norms <= 1e-15):
        raise ValueError("Representation contains zero-norm rows.")

    return x / norms


def stratified_split(y: np.ndarray, seed: int, test_fraction=0.30):
    """Deterministic per-class train/test split."""

    rng = np.random.default_rng(seed)

    train_parts = []
    test_parts = []

    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        indices = rng.permutation(indices)

        if len(indices) < 2:
            train_parts.append(indices)
            continue

        n_test = int(round(len(indices) * test_fraction))
        n_test = max(1, min(n_test, len(indices) - 1))

        test_parts.append(indices[:n_test])
        train_parts.append(indices[n_test:])

    train = np.concatenate(train_parts)
    test = np.concatenate(test_parts)

    return (
        rng.permutation(train),
        rng.permutation(test),
    )


def macro_accuracy(y_true, y_pred):
    """Mean per-class recall over classes present in y_true."""

    scores = []

    for label in np.unique(y_true):
        mask = y_true == label
        scores.append(float(np.mean(y_pred[mask] == label)))

    return float(np.mean(scores))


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
    """
    Kernel-form ridge classifier.

    Solves in sample space, avoiding a large feature-space matrix.
    """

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


def make_cv_folds(y: np.ndarray, seed: int, n_folds=3):
    """Create stratified validation folds from training indices."""

    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]

    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        chunks = np.array_split(indices, n_folds)

        for fold_id, chunk in enumerate(chunks):
            folds[fold_id].extend(chunk.tolist())

    return [
        np.asarray(sorted(fold), dtype=np.int64)
        for fold in folds
    ]


def select_alpha(x_train, y_train, seed):
    """Select alpha using only the training partition."""

    folds = make_cv_folds(y_train, seed)
    results = []

    for alpha in ALPHAS:
        all_true = []
        all_pred = []

        for validation_indices in folds:
            training_mask = np.ones(len(y_train), dtype=bool)
            training_mask[validation_indices] = False

            inner_train = np.flatnonzero(training_mask)
            inner_valid = validation_indices

            if len(inner_train) == 0 or len(inner_valid) == 0:
                continue

            prediction = ridge_predict(
                x_train[inner_train],
                y_train[inner_train],
                x_train[inner_valid],
                alpha,
            )

            all_true.extend(y_train[inner_valid].tolist())
            all_pred.extend(prediction.tolist())

        all_true = np.asarray(all_true)
        all_pred = np.asarray(all_pred)

        score = macro_accuracy(all_true, all_pred)
        results.append((score, alpha))

    # Prefer the stronger macro score; use smaller alpha to break ties.
    results.sort(key=lambda item: (item[0], -item[1]), reverse=True)

    return results[0][1], results


def evaluate(name, features, y, train_indices, test_indices, seed):
    x = normalise_rows(features)

    x_train = x[train_indices]
    x_test = x[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    centroid_prediction = nearest_centroid_predict(
        x_train,
        y_train,
        x_test,
    )

    alpha, cv_results = select_alpha(
        x_train,
        y_train,
        seed,
    )

    ridge_prediction = ridge_predict(
        x_train,
        y_train,
        x_test,
        alpha,
    )

    centroid_acc = float(
        np.mean(centroid_prediction == y_test)
    )

    ridge_acc = float(
        np.mean(ridge_prediction == y_test)
    )

    centroid_macro = macro_accuracy(
        y_test,
        centroid_prediction,
    )

    ridge_macro = macro_accuracy(
        y_test,
        ridge_prediction,
    )

    print(f"\n{name} READOUT")
    print("-" * 64)
    print(f"Feature dimensions:       {features.shape[1]:,}")
    print(f"Training positions:       {len(train_indices):,}")
    print(f"Testing positions:        {len(test_indices):,}")
    print(f"Nearest-centroid accuracy: {centroid_acc * 100:.2f}%")
    print(f"Nearest-centroid macro:    {centroid_macro * 100:.2f}%")
    print(f"Selected ridge alpha:      {alpha}")
    print(f"Ridge accuracy:            {ridge_acc * 100:.2f}%")
    print(f"Ridge macro accuracy:      {ridge_macro * 100:.2f}%")

    print("\nTraining-only alpha selection:")
    for score, candidate_alpha in sorted(
        cv_results,
        key=lambda item: item[1],
    ):
        print(
            f"  alpha={candidate_alpha:<7} "
            f"CV macro={score * 100:.2f}%"
        )

    return {
        "centroid_accuracy": centroid_acc,
        "centroid_macro_accuracy": centroid_macro,
        "ridge_alpha": alpha,
        "ridge_accuracy": ridge_acc,
        "ridge_macro_accuracy": ridge_macro,
    }


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher V3 MB-1.6 readout experiment"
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

    args = parser.parse_args()

    print("\nFLYCIPHER V3 — MB-1.6 READOUT EXPERIMENT")
    print("=" * 72)

    biology = load_biology(args.edges, args.annotations)

    model = FlyWireMushroomBody(
        biology,
        active_kc=args.active_kc,
        seed=args.seed,
    )

    episode = load_episode(args.dataset, args.episode)
    ciphertext = episode["query_ciphertext"]

    # The target is the observed ciphertext character at each position.
    # No plaintext, key, or query_labels file is loaded.
    y = np.fromiter(
        (ord(char) for char in ciphertext),
        dtype=np.int16,
        count=len(ciphertext),
    )

    kc_features, mbon_features = extract_representations(
        model,
        ciphertext,
    )

    train_indices, test_indices = stratified_split(
        y,
        seed=args.seed,
    )

    train_classes = np.unique(y[train_indices])
    test_classes = np.unique(y[test_indices])

    majority_label = np.bincount(y[train_indices]).argmax()
    majority_prediction = np.full(
        len(test_indices),
        majority_label,
        dtype=y.dtype,
    )

    majority_acc = float(
        np.mean(majority_prediction == y[test_indices])
    )

    print("\nDATASET")
    print("-" * 64)
    print(f"Episode:                  {episode['episode_id']}")
    print(f"Split:                    {episode['split']}")
    print(f"Query positions:          {len(ciphertext):,}")
    print(f"Distinct ciphertext chars:{len(np.unique(y)):>5}")
    print(f"Training positions:       {len(train_indices):,}")
    print(f"Testing positions:        {len(test_indices):,}")
    print(f"Training classes:         {len(train_classes):,}")
    print(f"Test classes:             {len(test_classes):,}")
    print(f"Majority baseline:        {majority_acc * 100:.2f}%")

    kc_results = evaluate(
        "KENYON CELL",
        kc_features,
        y,
        train_indices,
        test_indices,
        args.seed + 100,
    )

    mbon_results = evaluate(
        "MBON",
        mbon_features,
        y,
        train_indices,
        test_indices,
        args.seed + 200,
    )

    print("\nFINAL COMPARISON")
    print("=" * 72)
    print(f"Majority baseline:       {majority_acc * 100:.2f}%")
    print(
        f"KC centroid:             "
        f"{kc_results['centroid_accuracy'] * 100:.2f}%"
    )
    print(
        f"KC ridge:                "
        f"{kc_results['ridge_accuracy'] * 100:.2f}%"
    )
    print(
        f"MBON centroid:           "
        f"{mbon_results['centroid_accuracy'] * 100:.2f}%"
    )
    print(
        f"MBON ridge:              "
        f"{mbon_results['ridge_accuracy'] * 100:.2f}%"
    )

    print("\nNo plaintext or substitution key was loaded.")
    print("This is a ciphertext-symbol representation readout,")
    print("not a substitution-cipher decryption benchmark.")


if __name__ == "__main__":
    main()
