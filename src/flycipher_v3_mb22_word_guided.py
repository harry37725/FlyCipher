#!/usr/bin/env python3
"""
FlyCipher V3 — MB-2.2 Word-Guided Associative Inference

Main objective:
    Word-frequency log likelihood from wordfreq.

Constraints:
    - Support mappings remain fixed.
    - Unknown mappings are globally one-to-one.
    - Optimisation swaps only unknown plaintext assignments.
    - Query labels are loaded only after prediction completes.

This is a computational cryptanalysis experiment, not a
biological simulation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from wordfreq import zipf_frequency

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

_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
_WORKER_CORPUS = None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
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


def build_known_mapping(cipher: str, plain: str) -> dict[str, str]:
    if len(cipher) != len(plain):
        raise ValueError("Support ciphertext/plaintext length mismatch.")

    mapping = {}
    reverse = {}

    for c, p in zip(cipher, plain):
        if c in mapping and mapping[c] != p:
            raise ValueError("Inconsistent support substitution mapping.")

        if p in reverse and reverse[p] != c:
            raise ValueError("Support mapping is not one-to-one.")

        mapping[c] = p
        reverse[p] = c

    return mapping


@lru_cache(maxsize=200_000)
def word_log_probability(word: str) -> float:
    """
    Convert wordfreq's Zipf frequency (log10 occurrences per billion)
    into an approximate natural-log probability.

    A floor avoids giving unknown words an infinite/undefined score.
    """
    z = zipf_frequency(word, "en")
    z = max(1.0, float(z))
    return (z - 9.0) * math.log(10.0)


def score_plaintext(text: str) -> float:
    """
    Sum word log probabilities and penalise implausible control chars.

    Punctuation and whitespace delimit words. The score is an
    optimisation objective, not a calibrated probability of a passage.
    """
    words = _WORD_RE.findall(text.lower())

    score = sum(word_log_probability(w) for w in words)

    for char in text:
        if not char.isprintable() and char not in "\n\r\t":
            score -= 12.0

    return score


def initial_mapping(
    query: str,
    known: dict[str, str],
    corpus_counts: Counter,
    rng: random.Random,
    randomise: bool,
) -> tuple[dict[str, str], list[str]]:
    unknown = sorted(set(query) - set(known))
    used_plain = set(known.values())

    available = [c for c in ALPHABET if c not in used_plain]

    cipher_counts = Counter(query)
    cipher_order = sorted(
        unknown,
        key=lambda c: (-cipher_counts[c], ord(c)),
    )

    plain_order = sorted(
        available,
        key=lambda c: (-corpus_counts[c], ord(c)),
    )

    if randomise:
        # Random permutation gives each restart a different starting point.
        rng.shuffle(plain_order)

    mapping = dict(known)

    for cipher_char, plain_char in zip(cipher_order, plain_order):
        mapping[cipher_char] = plain_char

    return mapping, unknown


def decode(query: str, mapping: dict[str, str]) -> str:
    return "".join(mapping[c] for c in query)


def optimise_one_restart(
    query: str,
    known: dict[str, str],
    corpus_counts: Counter,
    iterations: int,
    seed: int,
    randomise: bool,
) -> tuple[dict[str, str], float]:
    rng = random.Random(seed)

    mapping, unknown = initial_mapping(
        query, known, corpus_counts, rng, randomise
    )

    if len(unknown) < 2:
        return mapping, score_plaintext(decode(query, mapping))

    current_text = decode(query, mapping)
    current_score = score_plaintext(current_text)

    best_score = current_score
    best_mapping = dict(mapping)

    # Word scores can change substantially when a frequent symbol
    # changes. Start warm and cool gradually.
    temperature_start = 80.0
    temperature_end = 0.20

    for step in range(iterations):
        fraction = step / max(1, iterations - 1)
        temperature = (
            temperature_start
            * (temperature_end / temperature_start) ** fraction
        )

        a, b = rng.sample(unknown, 2)
        pa, pb = mapping[a], mapping[b]

        mapping[a], mapping[b] = pb, pa
        candidate_text = decode(query, mapping)
        candidate_score = score_plaintext(candidate_text)

        delta = candidate_score - current_score

        accept = (
            delta >= 0
            or rng.random() < math.exp(
                max(-700.0, delta / max(temperature, 1e-9))
            )
        )

        if accept:
            current_score = candidate_score

            if current_score > best_score:
                best_score = current_score
                best_mapping = dict(mapping)
        else:
            mapping[a], mapping[b] = pa, pb

    return best_mapping, best_score


def optimise_mapping(
    query: str,
    known: dict[str, str],
    corpus_counts: Counter,
    iterations: int,
    restarts: int,
    seed: int,
) -> tuple[dict[str, str], float]:
    best_mapping = None
    best_score = float("-inf")

    for restart in range(restarts):
        mapping, score = optimise_one_restart(
            query=query,
            known=known,
            corpus_counts=corpus_counts,
            iterations=iterations,
            seed=seed + restart * 1009,
            randomise=(restart != 0),
        )

        if score > best_score:
            best_mapping = mapping
            best_score = score

    assert best_mapping is not None
    return best_mapping, best_score


def initialise_worker(corpus_counts_dict: dict) -> None:
    global _WORKER_CORPUS
    _WORKER_CORPUS = Counter(corpus_counts_dict)


def predict_episode(task: dict) -> dict:
    if _WORKER_CORPUS is None:
        raise RuntimeError("Worker corpus was not initialised.")

    known = build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    mapping, score = optimise_mapping(
        query=task["query_ciphertext"],
        known=known,
        corpus_counts=_WORKER_CORPUS,
        iterations=task["iterations"],
        restarts=task["restarts"],
        seed=task["seed"],
    )

    query = task["query_ciphertext"]
    prediction = decode(query, mapping)

    majority_plain = Counter(
        task["support_plaintext"]
    ).most_common(1)[0][0]

    direct = "".join(
        known.get(c, majority_plain) for c in query
    )

    unseen_mask = [c not in known for c in query]

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "prediction": prediction,
        "direct_prediction": direct,
        "unseen_mask": unseen_mask,
        "known_symbol_count": len(known),
        "query_symbol_count": len(set(query)),
        "word_score": score,
        "mapping": {
            str(ord(k)): ord(v) for k, v in mapping.items()
        },
    }


def evaluate_predictions(
    predictions: list[dict],
    labels: dict[str, str],
) -> dict:
    rows = []
    total_correct = 0
    total_chars = 0
    direct_correct = 0
    unseen_correct = 0
    unseen_total = 0
    exact = 0

    for item in predictions:
        eid = item["episode_id"]
        truth = labels[eid]
        prediction = item["prediction"]
        direct = item["direct_prediction"]

        if len(prediction) != len(truth):
            raise ValueError(f"{eid}: prediction/truth length mismatch.")

        correct = sum(a == b for a, b in zip(prediction, truth))
        direct_count = sum(a == b for a, b in zip(direct, truth))

        unseen_correct_episode = 0
        unseen_total_episode = 0

        for p, t, unseen in zip(
            prediction, truth, item["unseen_mask"]
        ):
            if unseen:
                unseen_total_episode += 1
                unseen_correct_episode += int(p == t)

        total_correct += correct
        total_chars += len(truth)
        direct_correct += direct_count
        unseen_correct += unseen_correct_episode
        unseen_total += unseen_total_episode
        exact += int(prediction == truth)

        rows.append({
            "episode_id": eid,
            "characters": len(truth),
            "accuracy": correct / max(1, len(truth)),
            "direct_accuracy": direct_count / max(1, len(truth)),
            "unseen_characters": unseen_total_episode,
            "unseen_accuracy": (
                unseen_correct_episode / unseen_total_episode
                if unseen_total_episode else None
            ),
            "exact_recovery": prediction == truth,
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
        description="FlyCipher MB-2.2 word-guided inference"
    )
    parser.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "benchmark"),
        default="train",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb22_word_guided_results.json",
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.iterations < 1 or args.restarts < 1:
        parser.error("--iterations and --restarts must be at least 1")

    episodes = read_jsonl(args.episodes)

    selected = [
        row for row in episodes if row["split"] == args.split
    ]

    if args.limit > 0:
        selected = selected[:args.limit]

    if not selected:
        raise ValueError(f"No episodes found for split {args.split!r}")

    # Used only as a character-frequency initialisation prior.
    # It never contains query plaintext labels.
    corpus_counts = Counter()
    for row in episodes:
        if row["split"] == "train":
            corpus_counts.update(row["support_plaintext"])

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
            "restarts": args.restarts,
            "seed": args.seed,
        })

    print("=" * 75)
    print("FLYCIPHER V3 — MB-2.2 WORD-GUIDED ASSOCIATIVE INFERENCE")
    print("=" * 75)
    print(f"Split:              {args.split}")
    print(f"Episodes:           {len(tasks)}")
    print(f"Workers:            {args.workers}")
    print(f"Iterations/restart: {args.iterations}")
    print(f"Restarts:           {args.restarts}")
    print()
    print("PHASE 1 — PREDICTION")
    print("Query labels are not loaded during this phase.")
    print("-" * 75)

    predictions = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(dict(corpus_counts),),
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
                f"known={result['known_symbol_count']} | "
                f"query symbols={result['query_symbol_count']} | "
                f"word score={result['word_score']:.2f}"
            )

    predictions.sort(key=lambda x: x["episode_id"])

    print("\nAll predictions completed.")
    print("PHASE 2 — EVALUATION")
    print("-" * 75)

    # First load of query labels: after all predictions are complete.
    label_rows = read_jsonl(args.labels)
    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    metrics = evaluate_predictions(predictions, labels)

    output = {
        "model": "FlyCipher MB-2.2",
        "method": "word-frequency-guided associative inference",
        "split": args.split,
        "iterations": args.iterations,
        "restarts": args.restarts,
        "workers": args.workers,
        "prediction_label_separation": True,
        "metrics": metrics,
        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=True, indent=2)

    print("\n" + "=" * 75)
    print("MB-2.2 RESULTS")
    print("=" * 75)
    print(f"Episodes:              {metrics['episodes']}")
    print(f"MB-2.2 accuracy:       {metrics['micro_accuracy']:.2%}")
    print(f"Direct lookup:         {metrics['direct_micro_accuracy']:.2%}")

    if metrics["unseen_accuracy"] is not None:
        print(f"Unseen-symbol accuracy:{metrics['unseen_accuracy']:.2%}")

    print(f"Unseen characters:     {metrics['unseen_characters']:,}")
    print(
        f"Exact recoveries:      "
        f"{metrics['exact_recoveries']}/{metrics['episodes']}"
    )
    print(f"Total characters:      {metrics['total_characters']:,}")
    print(f"Results saved:         {args.output}")


if __name__ == "__main__":
    main()
