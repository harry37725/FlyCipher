#!/usr/bin/env python3

import argparse
import json
import time
import hashlib
from pathlib import Path

import numpy as np

from flycipher_v1 import FlyCipher, load_biology


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v2"
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def letters_only(text):
    return "".join(c for c in text.upper() if c in ALPHABET)


def load_split(name):
    folder = DATA / name

    episodes = [
        json.loads(line)
        for line in (folder / "episodes.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    labels = [
        json.loads(line)
        for line in (folder / "query_labels.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    label_map = {
        row["episode_id"]: row["query_plaintext"]
        for row in labels
    }

    return episodes, label_map


def episode_seed(identifier):
    digest = hashlib.sha256(identifier.encode()).digest()
    return int.from_bytes(digest[:4], "big")


def support_mapping_decode(ciphertext, plaintext, query):
    """Simple associative-memory baseline from aligned support."""
    cipher_letters = letters_only(ciphertext)
    plain_letters = letters_only(plaintext)

    if len(cipher_letters) != len(plain_letters):
        raise ValueError("Support ciphertext/plaintext lengths differ.")

    mapping = {}

    for c, p in zip(cipher_letters, plain_letters):
        if c in mapping and mapping[c] != p:
            raise ValueError("Inconsistent substitution in support data.")
        mapping[c] = p

    output = []
    for char in query.upper():
        if char in mapping:
            output.append(mapping[char])
        elif char in ALPHABET:
            output.append("?")
        else:
            output.append(char)

    return "".join(output), mapping


def score_prediction(prediction, target):
    predicted = "".join(c for c in prediction.upper() if c in ALPHABET or c == "?")
    expected = letters_only(target)

    if len(predicted) != len(expected):
        raise ValueError(
            f"Prediction and target lengths differ: {len(predicted)} vs {len(expected)}"
        )

    correct = sum(a == b for a, b in zip(predicted, expected))
    total = len(expected)

    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "exact": correct == total,
    }


def evaluate(args):
    print("Loading FlyWire mushroom-body projection...")
    biology = load_biology(args.edges, args.annotations)

    episodes, labels = load_split(args.split)

    if args.limit:
        episodes = episodes[:args.limit]

    results = []

    print("\nFLYCIPHER V2 EPISODIC EVALUATION")
    print("=" * 75)
    print(f"Split: {args.split}")
    print(f"Episodes: {len(episodes)}")
    print(f"Epochs per episode: {args.epochs}")
    print(f"Active KCs: {args.active_kc}")

    start_all = time.perf_counter()

    for index, episode in enumerate(episodes, 1):
        identifier = episode["episode_id"]

        support_cipher = episode["support_ciphertext"]
        support_plain = episode["support_plaintext"]
        query_cipher = episode["query_ciphertext"]
        query_plain = labels[identifier]

        # Baseline: direct associations acquired from support.
        mapping_prediction, mapping = support_mapping_decode(
            support_cipher,
            support_plain,
            query_cipher,
        )
        mapping_score = score_prediction(
            mapping_prediction,
            query_plain,
        )

        # Fresh biological projection and readout for each episode.
        model = FlyCipher(
            biology["kc_ids"],
            biology["mbon_ids"],
            biology["structural_matrix"],
            active_kc=args.active_kc,
            seed=args.seed + episode_seed(identifier),
            learning_rate=args.learning_rate,
            dpm_decay=args.dpm_decay,
        )

        history = model.train(
            support_cipher,
            support_plain,
            epochs=args.epochs,
        )

        prediction = model.decode(query_cipher)
        neural_score = score_prediction(prediction, query_plain)

        row = {
            "episode_id": identifier,
            "category": episode["category"],
            "support_letters": len(letters_only(support_plain)),
            "query_letters": len(letters_only(query_plain)),
            "observed_cipher_symbols": len(mapping),
            "mapping_coverage": (
                sum(c in mapping for c in letters_only(query_cipher))
                / max(1, len(letters_only(query_cipher)))
            ),
            "mapping_accuracy": mapping_score["accuracy"],
            "mapping_exact": mapping_score["exact"],
            "neural_accuracy": neural_score["accuracy"],
            "neural_exact": neural_score["exact"],
            "final_training_accuracy": history[-1]["accuracy"],
            "final_training_loss": history[-1]["cross_entropy"],
        }

        results.append(row)

        print(
            f"{index:>3}/{len(episodes)} "
            f"{identifier:28} "
            f"Mapping={mapping_score['accuracy'] * 100:6.2f}% "
            f"MB={neural_score['accuracy'] * 100:6.2f}% "
            f"Coverage={row['mapping_coverage'] * 100:6.2f}%"
        )

    elapsed = time.perf_counter() - start_all

    if not results:
        raise RuntimeError("No episodes were evaluated.")

    mean_mapping = np.mean([
        r["mapping_accuracy"] for r in results
    ])
    mean_neural = np.mean([
        r["neural_accuracy"] for r in results
    ])

    mapping_exact = sum(r["mapping_exact"] for r in results)
    neural_exact = sum(r["neural_exact"] for r in results)

    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)
    print(f"Mapping baseline accuracy: {mean_mapping * 100:.2f}%")
    print(f"MB network accuracy:       {mean_neural * 100:.2f}%")
    print(
        f"Mapping exact recovery:    "
        f"{mapping_exact}/{len(results)}"
    )
    print(
        f"MB exact recovery:         "
        f"{neural_exact}/{len(results)}"
    )
    print(f"Elapsed time:              {elapsed:.2f} seconds")

    output_dir = ROOT / "results" / "flycipher_v2"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{args.split}_episodic_results.json"
    output_file.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(f"\nResults saved: {output_file}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test", "benchmark"],
        default="validation",
    )
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--active-kc", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--dpm-decay", type=float, default=0.92)

    parser.add_argument(
        "--edges",
        type=Path,
        default=ROOT / "data/mushroom_body/mb_neuron_edges.parquet",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=ROOT / "annotations/neuron_annotations.tsv",
    )

    args = parser.parse_args()

    if args.limit < 0 or args.epochs < 1:
        parser.error("--limit must be nonnegative and --epochs must be positive")

    evaluate(args)


if __name__ == "__main__":
    main()
