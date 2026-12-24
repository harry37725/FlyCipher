#!/usr/bin/env python3

from pathlib import Path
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


def cosine_statistics(matrix, pairs):
    a = matrix[pairs[:, 0]]
    b = matrix[pairs[:, 1]]
    return np.sum(a * b, axis=1)


def report(name, values):
    if len(values) == 0:
        print(f"{name}: insufficient pairs")
        return

    print(
        f"{name:36s}"
        f" mean={values.mean():.4f}"
        f" median={np.median(values):.4f}"
        f" p10={np.percentile(values, 10):.4f}"
        f" p90={np.percentile(values, 90):.4f}"
    )


def main():
    biology = load_biology(DEFAULT_EDGES, DEFAULT_ANNOTATIONS)

    model = FlyWireMushroomBody(
        biology,
        active_kc=48,
        seed=42,
    )

    episode = load_first_episode(DEFAULT_DATASET)
    text = episode["query_ciphertext"]

    print("FLYCIPHER V3 — REPRESENTATION DIAGNOSTICS")
    print("=" * 72)
    print("Episode:", episode["episode_id"])
    print("Characters:", len(text))
    print("Query plaintext loaded: NO")

    kc_rows = []
    mbon_rows = []

    for i in range(len(text)):
        kc_rows.append(model.kc_activity(text, i))
        mbon_rows.append(model.mbon_activity(text, i))

    kc = np.asarray(kc_rows, dtype=np.float32)
    mbon = np.asarray(mbon_rows, dtype=np.float32)

    kc_norm = normalise_rows(kc)
    mbon_norm = normalise_rows(mbon)

    print("\n1. KC REPRESENTATION")
    print("-" * 72)

    unique_patterns = len({
        row.tobytes() for row in kc
    })

    print("KC matrix shape:", kc.shape)
    print("Unique KC patterns:", unique_patterns)
    print("Total positions:", len(text))
    print("Pattern uniqueness:", f"{unique_patterns / len(text):.2%}")
    print("Mean active KCs:", np.count_nonzero(kc, axis=1).mean())

    print("\n2. MBON REPRESENTATION")
    print("-" * 72)

    print("MBON matrix shape:", mbon.shape)
    print("Mean active MBON channels:", np.count_nonzero(mbon, axis=1).mean())
    print("Mean MBON vector norm:", np.linalg.norm(mbon, axis=1).mean())
    print("Mean MBON standard deviation:", mbon.std(axis=0).mean())

    print("\n3. CONTEXT SIMILARITY")
    print("-" * 72)

    rng = np.random.default_rng(2026)

    n = len(text)
    pair_count = min(10000, n * (n - 1) // 2)

    left = rng.integers(0, n, size=pair_count)
    right = rng.integers(0, n, size=pair_count)

    valid = left != right
    pairs = np.column_stack((left[valid], right[valid]))

    same_symbol = np.array([
        text[i] == text[j] for i, j in pairs
    ])

    kc_sim = cosine_statistics(kc_norm, pairs)
    mbon_sim = cosine_statistics(mbon_norm, pairs)

    report("KC cosine, all pairs", kc_sim)
    report("KC cosine, same centre symbol", kc_sim[same_symbol])
    report("KC cosine, different centre symbol", kc_sim[~same_symbol])

    report("MBON cosine, all pairs", mbon_sim)
    report("MBON cosine, same centre symbol", mbon_sim[same_symbol])
    report("MBON cosine, different centre symbol", mbon_sim[~same_symbol])

    print("\n4. POSITION-TO-POSITION VARIATION")
    print("-" * 72)

    print(
        "KC feature variance:",
        f"{kc.var(axis=0).mean():.8f}",
    )

    print(
        "MBON feature variance:",
        f"{mbon.var(axis=0).mean():.8f}",
    )

    print(
        "Distinct centre symbols:",
        len(set(text)),
    )

    print("\n5. INTERPRETATION")
    print("-" * 72)
    print("Higher cosine similarity means more similar activity patterns.")
    print("Same-symbol pairs share a centre symbol but may have different contexts.")
    print("Different-symbol pairs have different centre symbols.")
    print("This is a representation diagnostic, not a decryption accuracy test.")
    print("No plaintext labels or query answers were used.")


if __name__ == "__main__":
    main()
