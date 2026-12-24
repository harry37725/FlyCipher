#!/usr/bin/env python3
"""
FlyCipher V3 — MB-2.1 Contextual Associative Inference

Experimental components:
1. Fixed associative mappings from support examples.
2. Character n-gram language model trained on TRAIN support plaintext only.
3. Frequency-based initial assignment for unseen ciphertext symbols.
4. Simulated annealing over unknown mappings.
5. Global one-to-one substitution constraint.
6. Prediction/evaluation separation: query labels are loaded only after
   every prediction has completed.

This is a computational experiment, not a biological simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Avoid BLAS oversubscription in multiprocessing.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
ALPHABET = tuple(chr(i) for i in range(128))
ALPHABET_INDEX = {c: i for i, c in enumerate(ALPHABET)}

# Worker-global language model, initialised once per process.
_WORKER_LM = None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path}, line {line_number}"
                    ) from exc
    return rows


def validate_ascii(text: str, name: str) -> None:
    if any(ord(c) > 127 for c in text):
        raise ValueError(f"{name} contains non-ASCII characters.")


class CharacterLanguageModel:
    """Interpolated character 2-, 3- and 4-gram model."""

    def __init__(self, texts: list[str], alpha: float = 0.15):
        self.alpha = float(alpha)
        self.counts = {
            2: defaultdict(Counter),
            3: defaultdict(Counter),
            4: defaultdict(Counter),
        }
        self.context_totals = {
            2: Counter(),
            3: Counter(),
            4: Counter(),
        }
        self.unigrams = Counter()
        self.total_chars = 0

        for text in texts:
            validate_ascii(text, "Training support plaintext")
            self.unigrams.update(text)
            self.total_chars += len(text)

            for order in (2, 3, 4):
                for i in range(len(text) - order + 1):
                    context = text[i:i + order - 1]
                    target = text[i + order - 1]
                    self.counts[order][context][target] += 1
                    self.context_totals[order][context] += 1

        if self.total_chars == 0:
            raise ValueError("Language-model training corpus is empty.")

    def log_probability(self, sequence: tuple[str, ...]) -> float:
        """Interpolated conditional log probability."""
        probabilities = []

        for order in (2, 3, 4):
            if len(sequence) < order:
                continue

            context = "".join(sequence[-(order - 1):])
            target = sequence[-1]

            count = self.counts[order][context][target]
            total = self.context_totals[order][context]

            probability = (
                count + self.alpha
            ) / (
                total + self.alpha * 128
            )
            probabilities.append(math.log(probability))

        if not probabilities:
            return math.log(
                (self.unigrams[sequence[-1]] + self.alpha)
                / (self.total_chars + self.alpha * 128)
            )

        if len(probabilities) == 3:
            weights = (0.20, 0.30, 0.50)
        elif len(probabilities) == 2:
            weights = (0.35, 0.65)
        else:
            weights = (1.0,)

        return sum(w * p for w, p in zip(weights, probabilities))

    def score_start(self, text: list[str], start: int) -> float:
        """Score all n-gram windows beginning at one position."""
        score = 0.0

        for order in (2, 3, 4):
            end = start + order
            if end <= len(text):
                score += self.log_probability(
                    tuple(text[start:end])
                )

        return score

    def score_text(self, text: str) -> float:
        chars = list(text)
        if len(chars) < 2:
            return 0.0

        return sum(
            self.score_start(chars, i)
            for i in range(len(chars))
        )


def build_known_mapping(cipher: str, plain: str) -> dict[str, str]:
    if len(cipher) != len(plain):
        raise ValueError(
            f"Support alignment error: {len(cipher)} ciphertext "
            f"characters versus {len(plain)} plaintext characters."
        )

    mapping = {}
    reverse = {}

    for c, p in zip(cipher, plain):
        if c in mapping and mapping[c] != p:
            raise ValueError(
                "Support data violates substitution consistency."
            )
        if p in reverse and reverse[p] != c:
            raise ValueError(
                "Support data violates one-to-one substitution."
            )
        mapping[c] = p
        reverse[p] = c

    return mapping


def initialise_mapping(
    query: str,
    known: dict[str, str],
    lm: CharacterLanguageModel,
) -> dict[str, str]:
    """Frequency-match unknown cipher symbols to unused plaintext symbols."""
    unknown = sorted(set(query) - set(known))

    used_plain = set(known.values())
    available_plain = [
        c for c in ALPHABET if c not in used_plain
    ]

    cipher_frequency = Counter(query)
    cipher_order = sorted(
        unknown,
        key=lambda c: (-cipher_frequency[c], ord(c)),
    )

    plain_order = sorted(
        available_plain,
        key=lambda c: (
            -lm.unigrams[c],
            ord(c),
        ),
    )

    mapping = dict(known)

    for cipher_char, plain_char in zip(cipher_order, plain_order):
        mapping[cipher_char] = plain_char

    return mapping


def affected_starts(
    positions: list[int],
    text_length: int,
) -> set[int]:
    starts = set()

    for position in positions:
        for start in range(max(0, position - 3), position + 1):
            if start < text_length:
                starts.add(start)

    return starts


def optimise_mapping(
    query: str,
    known: dict[str, str],
    lm: CharacterLanguageModel,
    iterations: int = 15000,
    seed: int = 42,
) -> tuple[dict[str, str], float]:
    """
    Optimise only unknown mappings.

    Swapping two assigned plaintext symbols preserves the global
    bijection. Known support mappings are never changed.
    """
    rng = random.Random(seed)

    mapping = initialise_mapping(query, known, lm)
    unknown = sorted(set(query) - set(known))

    if len(unknown) < 2:
        return mapping, lm.score_text(
            "".join(mapping[c] for c in query)
        )

    positions = defaultdict(list)
    for i, c in enumerate(query):
        positions[c].append(i)

    decoded = [mapping[c] for c in query]

    current_score = lm.score_text("".join(decoded))
    best_score = current_score
    best_mapping = dict(mapping)

    temperature_start = 1.5
    temperature_end = 0.025

    for step in range(iterations):
        fraction = step / max(1, iterations - 1)
        temperature = (
            temperature_start
            * (temperature_end / temperature_start) ** fraction
        )

        a, b = rng.sample(unknown, 2)

        affected = affected_starts(
            positions[a] + positions[b],
            len(query),
        )

        old_local = sum(
            lm.score_start(decoded, start)
            for start in affected
        )

        pa, pb = mapping[a], mapping[b]

        mapping[a], mapping[b] = pb, pa

        for pos in positions[a]:
            decoded[pos] = pb
        for pos in positions[b]:
            decoded[pos] = pa

        new_local = sum(
            lm.score_start(decoded, start)
            for start in affected
        )

        delta = new_local - old_local

        accept = (
            delta >= 0
            or rng.random() < math.exp(
                max(-700.0, delta / max(temperature, 1e-9))
            )
        )

        if accept:
            current_score += delta

            if current_score > best_score:
                best_score = current_score
                best_mapping = dict(mapping)
        else:
            mapping[a], mapping[b] = pa, pb

            for pos in positions[a]:
                decoded[pos] = pa
            for pos in positions[b]:
                decoded[pos] = pb

        if (step + 1) % 5000 == 0:
            pass

    return best_mapping, best_score


def initialise_worker(lm: CharacterLanguageModel) -> None:
    global _WORKER_LM
    _WORKER_LM = lm


def predict_episode(task: dict) -> dict:
    """Prediction worker. It never receives query plaintext labels."""
    if _WORKER_LM is None:
        raise RuntimeError("Worker language model was not initialised.")

    known = build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    mapping, score = optimise_mapping(
        task["query_ciphertext"],
        known,
        _WORKER_LM,
        iterations=task["iterations"],
        seed=task["seed"],
    )

    prediction = "".join(
        mapping[c] for c in task["query_ciphertext"]
    )

    # Direct lookup baseline: unseen symbols use support plaintext majority.
    majority_plain = Counter(
        task["support_plaintext"]
    ).most_common(1)[0][0]

    direct = "".join(
        known.get(c, majority_plain)
        for c in task["query_ciphertext"]
    )

    unseen_mask = [
        c not in known for c in task["query_ciphertext"]
    ]

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "prediction": prediction,
        "direct_prediction": direct,
        "unseen_mask": unseen_mask,
        "known_symbol_count": len(known),
        "query_symbol_count": len(set(task["query_ciphertext"])),
        "language_score": score,
        "mapping": {
            str(ord(k)): ord(v)
            for k, v in mapping.items()
        },
    }


def accuracy(prediction: str, truth: str) -> float:
    if len(prediction) != len(truth):
        raise ValueError(
            f"Prediction/truth length mismatch: "
            f"{len(prediction)} vs {len(truth)}"
        )

    if not truth:
        return 0.0

    return sum(
        a == b for a, b in zip(prediction, truth)
    ) / len(truth)


def evaluate_predictions(
    predictions: list[dict],
    labels: dict[str, str],
) -> dict:
    rows = []

    total_correct = 0
    total_chars = 0
    unseen_correct = 0
    unseen_total = 0
    direct_correct = 0
    exact = 0

    for item in predictions:
        episode_id = item["episode_id"]

        if episode_id not in labels:
            raise ValueError(
                f"Missing query label for {episode_id}"
            )

        truth = labels[episode_id]
        predicted = item["prediction"]
        direct = item["direct_prediction"]

        if len(predicted) != len(truth):
            raise ValueError(
                f"{episode_id}: prediction/truth length mismatch."
            )

        correct = sum(
            a == b for a, b in zip(predicted, truth)
        )
        direct_count = sum(
            a == b for a, b in zip(direct, truth)
        )

        unseen_correct_episode = 0
        unseen_total_episode = 0

        for p, t, is_unseen in zip(
            predicted, truth, item["unseen_mask"]
        ):
            if is_unseen:
                unseen_total_episode += 1
                unseen_correct_episode += int(p == t)

        total_correct += correct
        total_chars += len(truth)
        direct_correct += direct_count
        unseen_correct += unseen_correct_episode
        unseen_total += unseen_total_episode
        exact += int(predicted == truth)

        rows.append({
            "episode_id": episode_id,
            "characters": len(truth),
            "mb21_accuracy": correct / max(1, len(truth)),
            "direct_accuracy": direct_count / max(1, len(truth)),
            "unseen_characters": unseen_total_episode,
            "unseen_accuracy": (
                unseen_correct_episode / unseen_total_episode
                if unseen_total_episode else None
            ),
            "exact_recovery": predicted == truth,
        })

    return {
        "episodes": len(rows),
        "micro_accuracy": total_correct / max(1, total_chars),
        "direct_micro_accuracy": direct_correct / max(1, total_chars),
        "unseen_accuracy": (
            unseen_correct / unseen_total if unseen_total else None
        ),
        "unseen_characters": unseen_total,
        "exact_recoveries": exact,
        "total_characters": total_chars,
        "per_episode": rows,
    }


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher MB-2.1 contextual inference experiment"
    )
    parser.add_argument(
        "--episodes",
        type=Path,
        default=DATA / "episodes.jsonl",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DATA / "query_labels.jsonl",
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "benchmark"),
        default="train",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb21_contextual_results.json",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")

    print("=" * 70)
    print("FLYCIPHER V3 — MB-2.1 CONTEXTUAL ASSOCIATIVE INFERENCE")
    print("=" * 70)

    episodes = read_jsonl(args.episodes)

    # The language model is trained ONLY on training support plaintext.
    train_support = [
        row["support_plaintext"]
        for row in episodes
        if row["split"] == "train"
    ]

    if not train_support:
        raise ValueError("No training support plaintext found.")

    lm = CharacterLanguageModel(train_support)

    selected = [
        row for row in episodes
        if row["split"] == args.split
    ]

    if args.limit > 0:
        selected = selected[:args.limit]

    if not selected:
        raise ValueError(
            f"No episodes found for split {args.split!r}"
        )

    tasks = []
    for row in selected:
        validate_ascii(row["support_ciphertext"], "Support ciphertext")
        validate_ascii(row["support_plaintext"], "Support plaintext")
        validate_ascii(row["query_ciphertext"], "Query ciphertext")

        tasks.append({
            "episode_id": row["episode_id"],
            "split": row["split"],
            "support_ciphertext": row["support_ciphertext"],
            "support_plaintext": row["support_plaintext"],
            "query_ciphertext": row["query_ciphertext"],
            "iterations": args.iterations,
            "seed": args.seed,
        })

    print(f"Training-support texts: {len(train_support)}")
    print(f"Training corpus characters: {lm.total_chars:,}")
    print(f"Evaluation split: {args.split}")
    print(f"Episodes selected: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Iterations per episode: {args.iterations}")
    print()
    print("PHASE 1 — PREDICTION")
    print("Query labels are not loaded during this phase.")
    print("-" * 70)

    predictions = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(lm,),
    ) as pool:
        futures = {
            pool.submit(predict_episode, task): task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):
            result = future.result()
            predictions.append(result)

            print(
                f"Predicted {result['episode_id']} | "
                f"known symbols={result['known_symbol_count']} | "
                f"query symbols={result['query_symbol_count']} | "
                f"language score={result['language_score']:.2f}"
            )

    predictions.sort(key=lambda x: x["episode_id"])

    print()
    print("All predictions completed.")
    print("PHASE 2 — EVALUATION")
    print("-" * 70)

    # This is deliberately the first point where query labels are loaded.
    label_rows = read_jsonl(args.labels)
    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    metrics = evaluate_predictions(predictions, labels)

    output = {
        "model": "FlyCipher MB-2.1",
        "method": "contextual associative inference",
        "split": args.split,
        "iterations": args.iterations,
        "workers": args.workers,
        "training_corpus_characters": lm.total_chars,
        "prediction_label_separation": True,
        "metrics": metrics,
        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=True, indent=2)

    print()
    print("=" * 70)
    print("MB-2.1 RESULTS")
    print("=" * 70)
    print(f"Episodes:              {metrics['episodes']}")
    print(f"MB-2.1 accuracy:       {metrics['micro_accuracy']:.2%}")
    print(f"Direct lookup:         {metrics['direct_micro_accuracy']:.2%}")

    if metrics["unseen_accuracy"] is not None:
        print(f"Unseen-symbol accuracy:{metrics['unseen_accuracy']:.2%}")

    print(f"Unseen characters:     {metrics['unseen_characters']:,}")
    print(f"Exact recoveries:      {metrics['exact_recoveries']}/{metrics['episodes']}")
    print(f"Total characters:      {metrics['total_characters']:,}")
    print(f"Results saved:         {args.output}")


if __name__ == "__main__":
    main()
