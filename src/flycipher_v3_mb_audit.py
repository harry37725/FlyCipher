#!/usr/bin/env python3

"""
FlyCipher V3 — MB-1.5 Representation Audit

Tests whether ciphertext centre-symbol identity can be recovered
from KC and MBON activity.

Labels are the ciphertext characters themselves.
No plaintext, substitution key, or query labels are loaded.

Classifier:
    Cosine nearest-class-centroid

Purpose:
    Compare information retained by the KC and MBON representations.
"""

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
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def make_split(labels, seed=2026, train_fraction=0.70):
    """
    Stratified position split.

    Every symbol with at least two occurrences contributes at least
    one training and one test position.
    """

    rng = np.random.default_rng(seed)

    train_indices = []
    test_indices = []

    for symbol in np.unique(labels):
        indices = np.flatnonzero(labels == symbol)
        indices = rng.permutation(indices)

        if len(indices) < 2:
            train_indices.extend(indices.tolist())
            continue

        n_train = int(round(len(indices) * train_fraction))
        n_train = max(1, min(n_train, len(indices) - 1))

        train_indices.extend(indices[:n_train].tolist())
        test_indices.extend(indices[n_train:].tolist())

    return (
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(test_indices, dtype=np.int64),
    )


def nearest_centroid_accuracy(features, labels, train_idx, test_idx):
    """
    Train cosine nearest-centroid classifier using training positions.
    """

    x = normalise_rows(features)

    classes = np.unique(labels[train_idx])

    centroids = []

    for symbol in classes:
        class_rows = x[train_idx][labels[train_idx] == symbol]
        centroid = class_rows.mean(axis=0)

        norm = np.linalg.norm(centroid)

        if norm > 0:
            centroid /= norm

        centroids.append(centroid)

    centroids = np.asarray(centroids, dtype=np.float32)

    test_features = x[test_idx]
    similarities = test_features @ centroids.T

    predictions = classes[np.argmax(similarities, axis=1)]
    actual = labels[test_idx]

    accuracy = float(np.mean(predictions == actual))

    class_accuracies = []

    for symbol in np.unique(actual):
        mask = actual == symbol
        class_accuracies.append(
            float(np.mean(predictions[mask] == actual[mask]))
        )

    macro_accuracy = float(np.mean(class_accuracies))

    return {
        "accuracy": accuracy,
        "macro_accuracy": macro_accuracy,
        "predictions": predictions,
        "classes": classes,
        "class_accuracies": class_accuracies,
    }


def majority_baseline(labels, train_idx, test_idx):
    values, counts = np.unique(
        labels[train_idx],
        return_counts=True,
    )

    majority_symbol = values[np.argmax(counts)]

    return float(
        np.mean(labels[test_idx] == majority_symbol)
    )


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

    # Ciphertext symbols only. No plaintext or query labels.
    labels = np.asarray(
        [ord(char) for char in text],
        dtype=np.int16,
    )

    if np.any(labels < 0) or np.any(labels >= 128):
        raise ValueError("Input contains non-ASCII symbols.")

    kc = np.asarray(
        [model.kc_activity(text, i) for i in range(len(text))],
        dtype=np.float32,
    )

    mbon = np.asarray(
        [model.mbon_activity(text, i) for i in range(len(text))],
        dtype=np.float32,
    )

    train_idx, test_idx = make_split(labels)

    if len(test_idx) == 0:
        raise ValueError("Not enough repeated symbols for a test split.")

    kc_result = nearest_centroid_accuracy(
        kc, labels, train_idx, test_idx
    )

    mbon_result = nearest_centroid_accuracy(
        mbon, labels, train_idx, test_idx
    )

    baseline = majority_baseline(
        labels, train_idx, test_idx
    )

    print("\nFLYCIPHER V3 — MB-1.5 SYMBOL INFORMATION AUDIT")
    print("=" * 72)

    print("Episode:", episode["episode_id"])
    print("Split:", episode["split"])
    print("Ciphertext positions:", len(text))
    print("Distinct ciphertext symbols:", len(np.unique(labels)))
    print("Training positions:", len(train_idx))
    print("Testing positions:", len(test_idx))

    print("\nPLAINTEXT / KEY ISOLATION")
    print("-" * 72)
    print("Query plaintext loaded: NO")
    print("Substitution key loaded: NO")
    print("Ciphertext centre symbols used as labels: YES")

    print("\nCLASSIFICATION RESULTS")
    print("-" * 72)

    print(
        f"{'Representation':20s}"
        f"{'Accuracy':>12s}"
        f"{'Macro accuracy':>18s}"
    )

    print(
        f"{'Majority baseline':20s}"
        f"{baseline:11.2%}"
        f"{'—':>18s}"
    )

    print(
        f"{'KC':20s}"
        f"{kc_result['accuracy']:11.2%}"
        f"{kc_result['macro_accuracy']:17.2%}"
    )

    print(
        f"{'MBON':20s}"
        f"{mbon_result['accuracy']:11.2%}"
        f"{mbon_result['macro_accuracy']:17.2%}"
    )

    print("\nCLASS COVERAGE")
    print("-" * 72)
    print("Symbols represented in training:", len(kc_result["classes"]))
    print("Symbols represented in testing:", len(np.unique(labels[test_idx])))

    print("\nPER-SYMBOL RESULTS")
    print("-" * 72)

    print(
        f"{'Symbol':12s}"
        f"{'Test count':>12s}"
        f"{'KC accuracy':>15s}"
        f"{'MBON accuracy':>17s}"
    )

    for symbol in np.unique(labels[test_idx]):
        mask = labels[test_idx] == symbol
        count = int(mask.sum())

        kc_acc = float(
            np.mean(kc_result["predictions"][mask] == symbol)
        )

        mbon_acc = float(
            np.mean(mbon_result["predictions"][mask] == symbol)
        )

        char = chr(int(symbol))

        if char.isprintable():
            display = repr(char)
        else:
            display = f"ASCII {int(symbol)}"

        print(
            f"{display:12s}"
            f"{count:12d}"
            f"{kc_acc:14.2%}"
            f"{mbon_acc:16.2%}"
        )

    print("\nINTERPRETATION")
    print("-" * 72)

    print(
        "KC vs MBON accuracy difference:",
        f"{kc_result['accuracy'] - mbon_result['accuracy']:+.2%}",
    )

    print(
        "KC vs MBON macro difference:",
        f"{kc_result['macro_accuracy'] - mbon_result['macro_accuracy']:+.2%}",
    )

    print("\nThis is a ciphertext-symbol representation test.")
    print("It does not measure plaintext recovery or cipher-solving accuracy.")
    print("No query plaintext or substitution key was used.")


if __name__ == "__main__":
    main()
