#!/usr/bin/env python3
"""
FlyCipher V3 — MB-2.5 Punctuation-Aware Structural Inference

Signals:
  1. Word-frequency plausibility (wordfreq)
  2. Case-sensitive character n-gram likelihood
  3. Character-class transition likelihood (orders 1–4)
  4. Character formatting transition likelihood
  5. Exact punctuation-class and punctuation-context likelihood

Unknown symbols are optimised globally under a bijection.
Support mappings are fixed. Query labels are loaded only after prediction.

This is a computational cryptanalysis experiment, not a
demonstration of biological FlyWire learning.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

from wordfreq import zipf_frequency


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
ALPHABET = tuple(chr(i) for i in range(128))
PUNCTUATION = tuple(string.punctuation)
# Keep punctuation identities separate: comma is not period, apostrophe is not quote, etc.
CLASS_LABELS = (
    "SPACE", "NEWLINE", "CARRIAGE_RETURN", "TAB",
    "LOWER", "UPPER", "DIGIT", "CONTROL", "OTHER",
) + tuple(f"PUNC_{ord(c):03d}" for c in PUNCTUATION)


_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

_WORKER_MODEL = None


def read_jsonl(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}:{line_no}"
                    ) from exc
    return rows


def validate_ascii(text, name):
    if any(ord(c) > 127 for c in text):
        raise ValueError(f"{name} contains non-ASCII characters.")


def character_class(c):
    """Return a fine-grained class; every ASCII punctuation mark has its own class."""
    if c == " ":
        return "SPACE"
    if c == "\n":
        return "NEWLINE"
    if c == "\r":
        return "CARRIAGE_RETURN"
    if c == "\t":
        return "TAB"
    if c.islower():
        return "LOWER"
    if c.isupper():
        return "UPPER"
    if c.isdigit():
        return "DIGIT"
    if ord(c) < 32 or ord(c) == 127:
        return "CONTROL"
    if c in PUNCTUATION:
        return f"PUNC_{ord(c):03d}"
    return "OTHER"


class StructuralConstraintModel:
    """Support-trained language and character-role scoring model."""

    def __init__(self, texts, alpha=0.15):
        self.alpha = alpha
        self.char_counts = {n: defaultdict(Counter) for n in (2, 3, 4)}
        self.char_totals = {n: Counter() for n in (2, 3, 4)}
        self.char_unigrams = Counter()
        self.class_counts = {n: defaultdict(Counter) for n in (2, 3, 4)}
        self.class_totals = {n: Counter() for n in (2, 3, 4)}
        self.class_unigrams = Counter()
        self.punctuation_context_counts = defaultdict(Counter)
        self.punctuation_context_totals = Counter()
        self.total_chars = 0

        for text in texts:
            validate_ascii(text, "Training support plaintext")
            self.total_chars += len(text)
            self.char_unigrams.update(text)
            for n in (2, 3, 4):
                for i in range(len(text) - n + 1):
                    context = text[i:i+n-1]
                    target = text[i+n-1]
                    self.char_counts[n][context][target] += 1
                    self.char_totals[n][context] += 1
            classes = [character_class(c) for c in text]
            self.class_unigrams.update(classes)
            # Learn exact punctuation choices from their two-character surroundings.
            # BOS/EOS markers preserve contexts at the start and end of a passage.
            for i, char in enumerate(text):
                if char in PUNCTUATION:
                    left = text[max(0, i - 2):i]
                    right = text[i + 1:i + 3]
                    context = ("^" + left if i < 2 else left,
                               right + "$" if i + 3 > len(text) else right)
                    self.punctuation_context_counts[context][char] += 1
                    self.punctuation_context_totals[context] += 1
            for n in (2, 3, 4):
                for i in range(len(classes) - n + 1):
                    context = tuple(classes[i:i+n-1])
                    target = classes[i+n-1]
                    self.class_counts[n][context][target] += 1
                    self.class_totals[n][context] += 1

        if not self.total_chars:
            raise ValueError("Training support corpus is empty.")
        self.class_vocabulary = len(CLASS_LABELS)

    def character_score(self, text):
        score = 0.0
        for order, weight in ((2, 0.20), (3, 0.30), (4, 0.50)):
            for i in range(len(text) - order + 1):
                context, target = text[i:i+order-1], text[i+order-1]
                count = self.char_counts[order][context][target]
                total = self.char_totals[order][context]
                p = (count + self.alpha) / (total + self.alpha * 128)
                score += weight * math.log(p)
        return score / max(1, len(text))

    def class_role_score(self, text):
        """Score class unigram and 2/3/4-class patterns, not just bigrams."""
        if not text:
            return -20.0
        classes = [character_class(c) for c in text]
        total_classes = max(1, sum(self.class_unigrams.values()))
        unigram = sum(
            math.log((self.class_unigrams[c] + self.alpha) /
                     (total_classes + self.alpha * self.class_vocabulary))
            for c in classes
        ) / len(classes)
        order_scores = []
        for order in (2, 3, 4):
            subtotal = 0.0
            count_windows = max(0, len(classes) - order + 1)
            for i in range(count_windows):
                context = tuple(classes[i:i+order-1])
                target = classes[i+order-1]
                count = self.class_counts[order][context][target]
                total = self.class_totals[order][context]
                p = (count + self.alpha) / (total + self.alpha * self.class_vocabulary)
                subtotal += math.log(p)
            order_scores.append(subtotal / max(1, count_windows))
        return 0.20 * unigram + 0.20 * order_scores[0] + 0.25 * order_scores[1] + 0.35 * order_scores[2]

    def formatting_score(self, text):
        """Explicit adjacent class-transition score, retained as a separate signal."""
        if len(text) < 2:
            return 0.0
        classes = [character_class(c) for c in text]
        score = 0.0
        total_classes = max(1, sum(self.class_unigrams.values()))
        for a, b in zip(classes, classes[1:]):
            count = self.class_counts[2][(a,)][b]
            total = self.class_totals[2][(a,)]
            p = (count + self.alpha) / (total + self.alpha * self.class_vocabulary)
            score += math.log(p)
        return score / max(1, len(text) - 1)

    def punctuation_context_score(self, text):
        """Score exact punctuation using nearby decoded character context."""
        values = []
        vocab_size = max(1, len(PUNCTUATION))
        for i, char in enumerate(text):
            if char not in PUNCTUATION:
                continue
            left = text[max(0, i - 2):i]
            right = text[i + 1:i + 3]
            context = ("^" + left if i < 2 else left,
                       right + "$" if i + 3 > len(text) else right)
            counts = self.punctuation_context_counts[context]
            total = self.punctuation_context_totals[context]
            p = (counts[char] + self.alpha) / (total + self.alpha * vocab_size)
            values.append(math.log(p))
        # A neutral score for passages without punctuation.
        return sum(values) / len(values) if values else 0.0

    @staticmethod
    @lru_cache(maxsize=200_000)
    def word_score(word):
        z = zipf_frequency(word.lower(), "en")
        return (max(z, 1.0) - 9.0) * math.log(10.0)

    def lexical_score(self, text):
        words = _WORD_RE.findall(text)
        if not words:
            return -8.0
        return sum(self.word_score(w) for w in words) / len(words)

    def score(self, text):
        word = self.lexical_score(text)
        char = self.character_score(text)
        role = self.class_role_score(text)
        formatting = self.formatting_score(text)
        punctuation = self.punctuation_context_score(text)
        # Experimental weights; not calibrated probabilities.
        total = (
            0.36 * word
            + 0.28 * char
            + 0.18 * role
            + 0.08 * formatting
            + 0.10 * punctuation
        )
        return total, {
            "word": word,
            "character": char,
            "class_role": role,
            "formatting": formatting,
            "punctuation_context": punctuation,
        }


def build_known_mapping(cipher, plain):
    if len(cipher) != len(plain):
        raise ValueError("Support ciphertext/plaintext length mismatch.")

    mapping = {}
    reverse = {}

    for c, p in zip(cipher, plain):
        if c in mapping and mapping[c] != p:
            raise ValueError("Support mapping is inconsistent.")
        if p in reverse and reverse[p] != c:
            raise ValueError("Support mapping is not bijective.")

        mapping[c] = p
        reverse[p] = c

    return mapping


def initial_mapping(query, known, model, rng):
    unknown = sorted(set(query) - set(known))
    used = set(known.values())
    available = [c for c in ALPHABET if c not in used]

    # Frequency-based starting assignment, with random tie-breaking.
    cipher_frequency = Counter(query)
    rng.shuffle(unknown)
    unknown.sort(key=lambda c: -cipher_frequency[c])

    # Support-corpus character frequencies provide a dataset-specific prior.
    # A tiny smoothing term leaves all 128 ASCII symbols eligible.
    plain_frequency = Counter(model.char_unigrams)
    rng.shuffle(available)
    available.sort(key=lambda c: -(plain_frequency[c] + 0.001))

    mapping = dict(known)
    for c, p in zip(unknown, available):
        mapping[c] = p

    return mapping, unknown


def optimise_restart(query, known, model, iterations, seed):
    rng = random.Random(seed)
    mapping, unknown = initial_mapping(query, known, model, rng)

    if len(unknown) < 2:
        decoded = "".join(mapping[c] for c in query)
        score, parts = model.score(decoded)
        return mapping, score, parts

    decoded = "".join(mapping[c] for c in query)
    current_score, current_parts = model.score(decoded)

    best_mapping = dict(mapping)
    best_score = current_score
    best_parts = dict(current_parts)

    start_temp = 0.035
    end_temp = 0.0005

    for step in range(iterations):
        fraction = step / max(1, iterations - 1)
        temperature = start_temp * (
            end_temp / start_temp
        ) ** fraction

        a, b = rng.sample(unknown, 2)
        pa, pb = mapping[a], mapping[b]

        mapping[a], mapping[b] = pb, pa
        candidate = "".join(mapping[c] for c in query)

        candidate_score, candidate_parts = model.score(candidate)
        delta = candidate_score - current_score

        accept = (
            delta >= 0
            or rng.random() < math.exp(
                max(-700.0, delta / max(temperature, 1e-12))
            )
        )

        if accept:
            current_score = candidate_score
            current_parts = candidate_parts

            if candidate_score > best_score:
                best_score = candidate_score
                best_mapping = dict(mapping)
                best_parts = dict(candidate_parts)
        else:
            mapping[a], mapping[b] = pa, pb

    return best_mapping, best_score, best_parts


def optimise(query, known, model, iterations, restarts, seed):
    best = None

    for restart in range(restarts):
        result = optimise_restart(
            query,
            known,
            model,
            iterations,
            seed + restart * 100003,
        )

        if best is None or result[1] > best[1]:
            best = result

    return best


def initialise_worker(training_texts):
    global _WORKER_MODEL
    _WORKER_MODEL = StructuralConstraintModel(training_texts)


def predict_episode(task):
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model was not initialised.")

    known = build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    mapping, score, components = optimise(
        task["query_ciphertext"],
        known,
        _WORKER_MODEL,
        task["iterations"],
        task["restarts"],
        task["seed"],
    )

    query = task["query_ciphertext"]
    prediction = "".join(mapping[c] for c in query)

    majority = Counter(
        task["support_plaintext"]
    ).most_common(1)[0][0]

    direct = "".join(
        known.get(c, majority) for c in query
    )

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "prediction": prediction,
        "direct_prediction": direct,
        "unseen_mask": [c not in known for c in query],
        "known_symbol_count": len(known),
        "query_symbol_count": len(set(query)),
        "score": score,
        "score_components": components,
        "mapping": {
            str(ord(k)): ord(v) for k, v in mapping.items()
        },
    }


def evaluate(predictions, labels):
    total = correct = direct_correct = 0
    unseen_total = unseen_correct = 0
    exact = 0
    rows = []

    for item in predictions:
        eid = item["episode_id"]
        truth = labels[eid]
        prediction = item["prediction"]
        direct = item["direct_prediction"]

        if len(truth) != len(prediction):
            raise ValueError(f"{eid}: prediction/truth length mismatch")

        n_correct = sum(a == b for a, b in zip(prediction, truth))
        n_direct = sum(a == b for a, b in zip(direct, truth))

        u_total = sum(item["unseen_mask"])
        u_correct = sum(
            a == b
            for a, b, unseen in zip(
                prediction, truth, item["unseen_mask"]
            )
            if unseen
        )

        total += len(truth)
        correct += n_correct
        direct_correct += n_direct
        unseen_total += u_total
        unseen_correct += u_correct
        exact += int(prediction == truth)

        rows.append({
            "episode_id": eid,
            "characters": len(truth),
            "accuracy": n_correct / max(1, len(truth)),
            "direct_accuracy": n_direct / max(1, len(truth)),
            "unseen_characters": u_total,
            "unseen_accuracy": (
                u_correct / u_total if u_total else None
            ),
            "exact_recovery": prediction == truth,
        })

    return {
        "episodes": len(rows),
        "micro_accuracy": correct / max(1, total),
        "direct_micro_accuracy": direct_correct / max(1, total),
        "unseen_accuracy": (
            unseen_correct / unseen_total if unseen_total else None
        ),
        "unseen_characters": unseen_total,
        "exact_recoveries": exact,
        "total_characters": total,
        "per_episode": rows,
    }


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher MB-2.5 punctuation-aware structural inference"
    )
    parser.add_argument("--episodes", type=Path,
                        default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path,
                        default=DATA / "query_labels.jsonl")
    parser.add_argument("--split", default="train",
                        choices=("train", "validation", "test", "benchmark"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=DATA / "mb25_punctuation_results.json")
    args = parser.parse_args()

    if args.workers < 1 or args.iterations < 1 or args.restarts < 1:
        parser.error("workers, iterations and restarts must be positive")

    print("=" * 75)
    print("FLYCIPHER V3 — MB-2.5 PUNCTUATION-AWARE STRUCTURAL INFERENCE")
    print("=" * 75)

    episodes = read_jsonl(args.episodes)

    # Only support plaintext from training episodes trains the signal models.
    training_texts = [
        row["support_plaintext"]
        for row in episodes
        if row["split"] == "train"
    ]

    if not training_texts:
        raise ValueError("No training support plaintext found.")

    selected = [
        row for row in episodes if row["split"] == args.split
    ]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError("No episodes selected.")

    tasks = []
    for row in selected:
        for field in (
            "support_ciphertext",
            "support_plaintext",
            "query_ciphertext",
        ):
            validate_ascii(row[field], field)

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

    print(f"Training support texts: {len(training_texts)}")
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Iterations/restart: {args.iterations}")
    print(f"Restarts: {args.restarts}")

    print("\nPHASE 1 — PREDICTION")
    print("Query labels are not loaded during this phase.")
    print("-" * 75)

    predictions = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(training_texts,),
    ) as pool:
        futures = {
            pool.submit(predict_episode, task): task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):
            result = future.result()
            predictions.append(result)
            parts = result["score_components"]

            print(
                f"Predicted {result['episode_id']} | "
                f"known={result['known_symbol_count']} | "
                f"query symbols={result['query_symbol_count']} | "
                f"score={result['score']:.4f} | "
                f"word={parts['word']:.3f} | "
                f"char={parts['character']:.3f} | "
                f"class={parts['class_role']:.3f} | "
                f"format={parts['formatting']:.3f} | "
                f"punct={parts['punctuation_context']:.3f}"
            )

    predictions.sort(key=lambda x: x["episode_id"])

    print("\nAll predictions completed.")
    print("PHASE 2 — EVALUATION")
    print("-" * 75)

    # Query labels are deliberately loaded only after prediction.
    label_rows = read_jsonl(args.labels)
    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    metrics = evaluate(predictions, labels)

    output = {
        "model": "FlyCipher MB-2.5",
        "method": "fine-grained punctuation classes and punctuation-context constrained multi-signal inference",
        "split": args.split,
        "iterations": args.iterations,
        "restarts": args.restarts,
        "workers": args.workers,
        "signal_weights": {
            "word": 0.36,
            "character": 0.28,
            "class_role": 0.18,
            "formatting": 0.08,
            "punctuation_context": 0.10,
        },
        "punctuation_classes_are_distinct": True,
        "prediction_label_separation": True,
        "metrics": metrics,
        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("MB-2.5 RESULTS")
    print("=" * 75)
    print(f"Episodes:              {metrics['episodes']}")
    print(f"MB-2.5 accuracy:       {metrics['micro_accuracy']:.2%}")
    print(f"Direct lookup:         {metrics['direct_micro_accuracy']:.2%}")

    if metrics["unseen_accuracy"] is not None:
        print(f"Unseen-character accuracy: {metrics['unseen_accuracy']:.2%}")

    print(f"Unseen characters:     {metrics['unseen_characters']}")
    print(f"Exact recoveries:      {metrics['exact_recoveries']}/{metrics['episodes']}")
    print(f"Total characters:      {metrics['total_characters']}")
    print(f"Results saved:         {args.output}")


if __name__ == "__main__":
    main()
