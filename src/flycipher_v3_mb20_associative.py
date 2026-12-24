#!/usr/bin/env python3
"""
FlyCipher V3 — MB-2.0 Persistent Associative Substitution Memory

Learns ciphertext-symbol -> plaintext-symbol associations from support pairs.
Predicts query plaintext without loading query labels or substitution keys
during learning or prediction.

Representations:
    1. KC associative memory
    2. MBON associative memory
    3. Direct support lookup baseline

The KC and MBON activity representations come from the existing
FlyWire-inspired MB-1 encoder. The associative memory is a computational
learning model, not a measured biological plasticity mechanism.
"""

from __future__ import annotations

import os

# Prevent BLAS oversubscription when using multiprocessing.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import argparse
import json
import pickle
from collections import Counter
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = DEFAULT_DATASET.parent / "query_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "data/flycipher_v3/mb20_associative_results.json"

ALPHABET_SIZE = 128

_WORKER_MODEL = None


def read_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}:{line_number}"
                    ) from exc
    return records


def validate_ascii(text: str, name: str):
    if not isinstance(text, str):
        raise TypeError(f"{name} must be a string")

    for char in text:
        code = ord(char)
        if code < 0 or code >= ALPHABET_SIZE:
            raise ValueError(
                f"{name} contains unsupported character code {code}"
            )


def initialise_worker(model_blob: bytes):
    global _WORKER_MODEL
    _WORKER_MODEL = pickle.loads(model_blob)


def symbol_features(model, symbols):
    """
    Encode each distinct symbol once.

    Using a one-character input deliberately creates a stable,
    context-independent representation for each ciphertext symbol.
    """
    kc_cache = {}
    mbon_cache = {}

    for symbol in symbols:
        if symbol not in kc_cache:
            kc_cache[symbol] = model.kc_activity(symbol, 0)
            mbon_cache[symbol] = model.mbon_activity(symbol, 0)

    return kc_cache, mbon_cache


def train_associative_memory(
    support_ciphertext: str,
    support_plaintext: str,
    feature_cache: dict,
    feature_size: int,
):
    """
    Hebbian-style association:

        W[:, plaintext_symbol] += KC_or_MBON_activity

    The final columns are averaged over the number of support examples
    for each plaintext symbol.
    """
    if len(support_ciphertext) != len(support_plaintext):
        raise ValueError(
            "Support ciphertext/plaintext lengths do not match"
        )

    weights = np.zeros(
        (feature_size, ALPHABET_SIZE),
        dtype=np.float64,
    )
    counts = np.zeros(ALPHABET_SIZE, dtype=np.float64)

    for cipher_char, plain_char in zip(
        support_ciphertext,
        support_plaintext,
    ):
        feature = feature_cache[cipher_char]
        target = ord(plain_char)

        weights[:, target] += feature
        counts[target] += 1.0

    present = counts > 0
    weights[:, present] /= counts[present][None, :]

    return weights, present


def predict_associative(
    ciphertext: str,
    feature_cache: dict,
    weights: np.ndarray,
    present: np.ndarray,
    fallback_char: str,
):
    """
    Predict one plaintext symbol for every ciphertext symbol.

    Uses float64 scoring and explicit finite-value checks.
    """
    predictions = []

    weights64 = np.asarray(weights, dtype=np.float64)
    present = np.asarray(present, dtype=bool)

    if not np.all(np.isfinite(weights64)):
        raise FloatingPointError(
            "Non-finite values in associative weights"
        )

    for cipher_char in ciphertext:
        feature = feature_cache[cipher_char]
        feature64 = np.asarray(feature, dtype=np.float64)

        if not np.all(np.isfinite(feature64)):
            raise FloatingPointError(
                "Non-finite values in associative feature"
            )

        if not np.any(present):
            predictions.append(fallback_char)
            continue

        scores = np.einsum(
            "i,ij->j",
            feature64,
            weights64,
            optimize=False,
        )

        if not np.all(np.isfinite(scores[present])):
            raise FloatingPointError(
                "Non-finite associative prediction scores"
            )

        # Only plaintext symbols observed in support are eligible.
        scores[~present] = -np.inf

        predicted_index = int(np.argmax(scores))
        predictions.append(chr(predicted_index))

    prediction = "".join(predictions)

    if len(prediction) != len(ciphertext):
        raise RuntimeError(
            "Associative prediction length invariant failed"
        )

    return prediction


def build_direct_mapping(
    support_ciphertext: str,
    support_plaintext: str,
):
    """
    Direct substitution lookup.

    A ciphertext symbol is mapped to the most frequent aligned
    plaintext symbol observed for it in support.
    """
    associations = {}

    for cipher_char, plain_char in zip(
        support_ciphertext,
        support_plaintext,
    ):
        associations.setdefault(cipher_char, Counter())[plain_char] += 1

    mapping = {
        cipher_char: counts.most_common(1)[0][0]
        for cipher_char, counts in associations.items()
    }

    fallback = Counter(support_plaintext).most_common(1)[0][0]
    return mapping, fallback


def predict_direct(ciphertext, mapping, fallback):
    return "".join(mapping.get(char, fallback) for char in ciphertext)


def process_episode(task):
    global _WORKER_MODEL

    episode = task
    episode_id = episode["episode_id"]

    support_ciphertext = episode["support_ciphertext"]
    support_plaintext = episode["support_plaintext"]
    query_ciphertext = episode["query_ciphertext"]

    validate_ascii(support_ciphertext, "support_ciphertext")
    validate_ascii(support_plaintext, "support_plaintext")
    validate_ascii(query_ciphertext, "query_ciphertext")

    if len(support_ciphertext) != len(support_plaintext):
        raise ValueError(
            f"{episode_id}: support strings are not aligned"
        )

    if not support_plaintext:
        raise ValueError(f"{episode_id}: empty support plaintext")

    # Encode only symbols occurring in support or query ciphertext.
    symbols = sorted(set(support_ciphertext + query_ciphertext))
    kc_cache, mbon_cache = symbol_features(_WORKER_MODEL, symbols)

    kc_size = len(next(iter(kc_cache.values())))
    mbon_size = len(next(iter(mbon_cache.values())))

    kc_weights, kc_present = train_associative_memory(
        support_ciphertext,
        support_plaintext,
        kc_cache,
        kc_size,
    )

    mbon_weights, mbon_present = train_associative_memory(
        support_ciphertext,
        support_plaintext,
        mbon_cache,
        mbon_size,
    )

    fallback = Counter(support_plaintext).most_common(1)[0][0]

    kc_prediction = predict_associative(
        query_ciphertext,
        kc_cache,
        kc_weights,
        kc_present,
        fallback,
    )

    mbon_prediction = predict_associative(
        query_ciphertext,
        mbon_cache,
        mbon_weights,
        mbon_present,
        fallback,
    )

    direct_mapping, direct_fallback = build_direct_mapping(
        support_ciphertext,
        support_plaintext,
    )

    direct_prediction = predict_direct(
        query_ciphertext,
        direct_mapping,
        direct_fallback,
    )

    known_symbols = set(support_ciphertext)
    query_symbols = set(query_ciphertext)
    unseen_symbols = query_symbols - known_symbols

    return {
        "episode_id": episode_id,
        "split": episode["split"],
        "query_length": len(query_ciphertext),
        "support_length": len(support_ciphertext),
        "query_symbols": len(query_symbols),
        "support_symbols": len(known_symbols),
        "unseen_query_symbols": len(unseen_symbols),
        "query_symbol_coverage": (
            len(query_symbols & known_symbols) / len(query_symbols)
            if query_symbols else 0.0
        ),
        "query_char_coverage": (
            sum(char in known_symbols for char in query_ciphertext)
            / len(query_ciphertext)
            if query_ciphertext else 0.0
        ),
        "kc_prediction": kc_prediction,
        "mbon_prediction": mbon_prediction,
        "direct_prediction": direct_prediction,
        "kc_memory_outputs": int(kc_present.sum()),
        "mbon_memory_outputs": int(mbon_present.sum()),
        "direct_mapping_size": len(direct_mapping),
    }


def score_prediction(prediction: str, truth: str):
    if len(prediction) != len(truth):
        raise ValueError("Prediction and query truth lengths differ")

    total = len(truth)
    correct = sum(a == b for a, b in zip(prediction, truth))

    return {
        "characters": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "exact_recovery": prediction == truth,
    }


def score_unseen_symbols(prediction, truth, ciphertext, support_ciphertext):
    known = set(support_ciphertext)
    indices = [
        i for i, char in enumerate(ciphertext)
        if char not in known
    ]

    if not indices:
        return {
            "characters": 0,
            "correct": 0,
            "accuracy": None,
        }

    correct = sum(prediction[i] == truth[i] for i in indices)

    return {
        "characters": len(indices),
        "correct": correct,
        "accuracy": correct / len(indices),
    }


def aggregate(results):
    names = ("kc", "mbon", "direct")
    output = {}

    for name in names:
        scores = [item["scores"][name] for item in results]
        total_chars = sum(s["characters"] for s in scores)
        total_correct = sum(s["correct"] for s in scores)

        output[name] = {
            "episodes": len(scores),
            "micro_accuracy": (
                total_correct / total_chars if total_chars else 0.0
            ),
            "mean_episode_accuracy": (
                float(np.mean([s["accuracy"] for s in scores]))
                if scores else 0.0
            ),
            "exact_episodes": sum(
                bool(s["exact_recovery"]) for s in scores
            ),
            "exact_episode_rate": (
                sum(bool(s["exact_recovery"]) for s in scores)
                / len(scores) if scores else 0.0
            ),
            "total_characters": total_chars,
            "correct_characters": total_correct,
        }

    return output


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher MB-2.0 associative memory experiment"
    )

    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--edges", type=Path, default=DEFAULT_EDGES)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--active-kc", type=int, default=48)

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    print("=" * 68)
    print("FLYCIPHER V3 — MB-2.0 ASSOCIATIVE MEMORY")
    print("=" * 68)

    print("\nLoading episode metadata and support/query ciphertext...")
    episodes = read_jsonl(args.dataset)
    episodes = [ep for ep in episodes if ep.get("split") == "train"]

    if args.limit > 0:
        episodes = episodes[:args.limit]

    if not episodes:
        raise RuntimeError("No training episodes found")

    required = (
        "episode_id",
        "split",
        "support_ciphertext",
        "support_plaintext",
        "query_ciphertext",
    )

    for episode in episodes:
        missing = [key for key in required if key not in episode]
        if missing:
            raise KeyError(
                f"{episode.get('episode_id', 'unknown')}: "
                f"missing fields {missing}"
            )

    print(f"Training episodes: {len(episodes)}")
    print("Query plaintext loaded: NO")
    print("Query labels loaded: NO")
    print("Substitution key loaded: NO")

    print("\nLoading FlyWire mushroom-body structure...")
    biology = load_biology(args.edges, args.annotations)

    model = FlyWireMushroomBody(
        biology,
        active_kc=args.active_kc,
        seed=args.seed,
    )

    model_blob = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"KCs: {len(biology['kc_ids']):,}")
    print(f"MBONs: {len(biology['mbon_ids']):,}")
    print(f"Model transfer size: {len(model_blob) / 1024:.1f} KB")
    print(f"Worker processes: {args.workers}")

    # Workers receive only episode support data and query ciphertext.
    tasks = episodes
    predictions = []

    print("\nRunning support learning and query prediction...")

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(model_blob,),
    ) as executor:
        futures = {
            executor.submit(process_episode, task): task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):
            episode_id = futures[future]
            result = future.result()
            predictions.append(result)

            print(
                f"Completed {len(predictions):>2}/{len(tasks)} "
                f"| {episode_id}"
            )

    predictions.sort(key=lambda item: item["episode_id"])

    # IMPORTANT:
    # Query labels are opened only after every prediction is complete.
    print("\nPrediction phase complete.")
    print("Now loading isolated query labels for scoring...")

    label_records = read_jsonl(args.labels)
    labels = {
        record["episode_id"]: record["query_plaintext"]
        for record in label_records
    }

    scored = []

    episode_by_id = {ep["episode_id"]: ep for ep in episodes}

    for result in predictions:
        episode_id = result["episode_id"]

        if episode_id not in labels:
            raise KeyError(f"Missing query label for {episode_id}")

        truth = labels[episode_id]
        episode = episode_by_id[episode_id]
        ciphertext = episode["query_ciphertext"]
        support_ciphertext = episode["support_ciphertext"]

        validate_ascii(truth, f"{episode_id} query truth")

        item = {
            "episode_id": episode_id,
            "split": result["split"],
            "query_length": result["query_length"],
            "support_length": result["support_length"],
            "query_symbol_coverage": result["query_symbol_coverage"],
            "query_char_coverage": result["query_char_coverage"],
            "unseen_query_symbols": result["unseen_query_symbols"],
            "scores": {
                "kc": score_prediction(result["kc_prediction"], truth),
                "mbon": score_prediction(result["mbon_prediction"], truth),
                "direct": score_prediction(
                    result["direct_prediction"], truth
                ),
            },
            "unseen_symbol_scores": {
                "kc": score_unseen_symbols(
                    result["kc_prediction"], truth,
                    ciphertext, support_ciphertext,
                ),
                "mbon": score_unseen_symbols(
                    result["mbon_prediction"], truth,
                    ciphertext, support_ciphertext,
                ),
                "direct": score_unseen_symbols(
                    result["direct_prediction"], truth,
                    ciphertext, support_ciphertext,
                ),
            },
            "memory": {
                "kc_outputs": result["kc_memory_outputs"],
                "mbon_outputs": result["mbon_memory_outputs"],
                "direct_mapping_size": result["direct_mapping_size"],
            },
        }

        scored.append(item)

    summary = aggregate(scored)

    output = {
        "experiment": "FlyCipher V3 MB-2.0",
        "description": (
            "Persistent symbol-level associative memory trained on "
            "support ciphertext/plaintext pairs."
        ),
        "protocol": {
            "episodes_evaluated": len(scored),
            "workers": args.workers,
            "active_kc": args.active_kc,
            "seed": args.seed,
            "representation": "context-independent single-symbol encoding",
            "learning": "Hebbian-style averaged association",
            "query_plaintext_loaded_during_prediction": False,
            "query_labels_loaded_during_prediction": False,
            "substitution_key_loaded": False,
            "query_labels_loaded_after_predictions": True,
        },
        "summary": summary,
        "episodes": scored,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Refuse to overwrite an existing result file.
    if args.output.exists():
        raise FileExistsError(
            f"Output already exists: {args.output}\n"
            "Choose a new --output filename to preserve prior results."
        )

    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print("\n" + "=" * 68)
    print("MB-2.0 RESULTS")
    print("=" * 68)

    for name, result in summary.items():
        print(f"\n{name.upper()}")
        print(f"  Micro accuracy:       {result['micro_accuracy']:.2%}")
        print(
            f"  Mean episode accuracy:"
            f" {result['mean_episode_accuracy']:.2%}"
        )
        print(
            f"  Exact episodes:       "
            f"{result['exact_episodes']}/{result['episodes']}"
        )
        print(
            f"  Exact episode rate:   "
            f"{result['exact_episode_rate']:.2%}"
        )

    print(f"\nSaved results: {args.output}")
    print("\nMB-2.0 experiment completed.")


if __name__ == "__main__":
    main()
