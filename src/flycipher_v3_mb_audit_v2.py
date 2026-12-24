#!/usr/bin/env python3

import numpy as np

from flycipher_v3_mb import (
    DEFAULT_EDGES,
    DEFAULT_ANNOTATIONS,
    DEFAULT_DATASET,
    FlyWireMushroomBody,
    load_biology,
    load_first_episode,
)


def normalise_rows(x):
    x = np.asarray(x, dtype=np.float64)

    if not np.isfinite(x).all():
        raise ValueError("Input contains NaN or infinity.")

    norms = np.linalg.norm(x, axis=1, keepdims=True)

    return np.divide(
        x,
        norms,
        out=np.zeros_like(x),
        where=norms > 1e-15,
    )


def make_split(labels, seed=2026, fraction=0.70):
    rng = np.random.default_rng(seed)

    train = []
    test = []

    for symbol in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == symbol))

        if len(indices) < 2:
            train.extend(indices.tolist())
            continue

        n_train = max(
            1,
            min(round(len(indices) * fraction), len(indices) - 1)
        )

        train.extend(indices[:n_train].tolist())
        test.extend(indices[n_train:].tolist())

    return (
        np.asarray(train, dtype=np.int64),
        np.asarray(test, dtype=np.int64),
    )


def audit_representation(name, features, labels, train_idx, test_idx):
    print(f"\n{name}")
    print("-" * 72)

    x = np.asarray(features, dtype=np.float64)

    finite_rows = np.isfinite(x).all(axis=1)
    zero_rows = np.linalg.norm(x, axis=1) <= 1e-15

    print("Shape:", x.shape)
    print("Finite values:", bool(np.isfinite(x).all()))
    print("Non-finite rows:", int((~finite_rows).sum()))
    print("Zero-norm rows:", int(zero_rows.sum()))
    print("Minimum:", float(np.nanmin(x)))
    print("Maximum:", float(np.nanmax(x)))
    print("Mean:", float(np.nanmean(x)))
    print("Standard deviation:", float(np.nanstd(x)))

    if not finite_rows.all():
        raise ValueError(f"{name}: non-finite feature rows detected.")

    x = normalise_rows(x)

    classes = np.unique(labels[train_idx])
    centroids = []

    for symbol in classes:
        rows = x[train_idx][labels[train_idx] == symbol]
        centroid = rows.mean(axis=0)

        norm = np.linalg.norm(centroid)

        if not np.isfinite(norm):
            raise ValueError(f"{name}: invalid centroid for {symbol}.")

        if norm <= 1e-15:
            centroid[:] = 0.0
        else:
            centroid /= norm

        centroids.append(centroid)

    centroids = np.asarray(centroids, dtype=np.float64)

    centroid_norms = np.linalg.norm(centroids, axis=1)
    zero_centroids = int((centroid_norms <= 1e-15).sum())

    print("Class centroids:", len(centroids))
    print("Zero centroids:", zero_centroids)
    print("Centroids finite:", bool(np.isfinite(centroids).all()))

    test_x = x[test_idx]

    similarities = np.einsum(
    "ij,kj->ik",
    test_x,
    centroids,
    optimize=False,
    )

    print("Similarity dtype:", similarities.dtype)
    print("Similarity min:", float(np.min(similarities)))
    print("Similarity max:", float(np.max(similarities)))
    print("Similarity finite:", bool(np.isfinite(similarities).all()))

    if not np.isfinite(similarities).all():
        raise ValueError(f"{name}: similarity matrix is non-finite.")

    predictions = classes[np.argmax(similarities, axis=1)]
    actual = labels[test_idx]

    accuracy = float(np.mean(predictions == actual))

    class_scores = []

    for symbol in np.unique(actual):
        mask = actual == symbol
        class_scores.append(
            float(np.mean(predictions[mask] == symbol))
        )

    macro = float(np.mean(class_scores))

    print("Similarity matrix finite:", bool(np.isfinite(similarities).all()))
    print("Accuracy:", f"{accuracy:.2%}")
    print("Macro accuracy:", f"{macro:.2%}")

    return accuracy, macro


def main():
    biology = load_biology(
        DEFAULT_EDGES,
        DEFAULT_ANNOTATIONS,
    )

    model = FlyWireMushroomBody(
        biology,
        active_kc=48,
        seed=42,
    )

    episode = load_first_episode(DEFAULT_DATASET)
    text = episode["query_ciphertext"]

    labels = np.asarray([ord(c) for c in text], dtype=np.int16)

    kc = np.asarray(
        [model.kc_activity(text, i) for i in range(len(text))],
        dtype=np.float64,
    )

    mbon = np.asarray(
        [model.mbon_activity(text, i) for i in range(len(text))],
        dtype=np.float64,
    )

    train_idx, test_idx = make_split(labels)

    print("\nFLYCIPHER V3 — MB-1.5 NUMERICAL AUDIT V2")
    print("=" * 72)
    print("Episode:", episode["episode_id"])
    print("Positions:", len(text))
    print("Distinct symbols:", len(np.unique(labels)))
    print("Training:", len(train_idx))
    print("Testing:", len(test_idx))
    print("Arithmetic: float64")

    kc_result = audit_representation(
        "KENYON CELL REPRESENTATION",
        kc, labels, train_idx, test_idx,
    )

    mbon_result = audit_representation(
        "MBON REPRESENTATION",
        mbon, labels, train_idx, test_idx,
    )

    values, counts = np.unique(
        labels[train_idx], return_counts=True
    )
    majority = values[np.argmax(counts)]

    baseline = float(np.mean(labels[test_idx] == majority))

    print("\nFINAL COMPARISON")
    print("=" * 72)
    print(f"Majority baseline: {baseline:.2%}")
    print(f"KC accuracy:       {kc_result[0]:.2%}")
    print(f"MBON accuracy:     {mbon_result[0]:.2%}")
    print(f"KC macro:          {kc_result[1]:.2%}")
    print(f"MBON macro:        {mbon_result[1]:.2%}")
    print(f"KC advantage:      {kc_result[0] - mbon_result[0]:+.2%}")

    print("\nNo plaintext or substitution key was loaded.")
    print("This remains a representation diagnostic.")


if __name__ == "__main__":
    main()
