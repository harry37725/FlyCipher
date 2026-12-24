"""
FlyCipher MB-3.8 — Sentence-Boundary Punctuation Evidence

Controlled comparison:
  Arm A: MB-3.3 structural boundary evidence, weight 0.08.
  Arm B: MB-3.3 evidence + learned sentence-boundary punctuation evidence.

One MB-2.5 baseline optimisation is shared by both arms per episode.
Both arms use independent Hungarian assignments and the same regression guard.

Training:
  Training episodes' support_plaintext only.

Query labels:
  Loaded only after every prediction has completed.

No query-label leakage, no nested parallelism, no MB-3.4 modification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

# Prevent BLAS oversubscription inside episode-level worker processes.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import flycipher_v3_mb25_punctuation as mb25
import flycipher_v3_mb30_global_assignment as mb30
import flycipher_v3_mb33_structural_learning as mb33


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

_WORKER_BASE_MODEL = None
_WORKER_ARM_A = None
_WORKER_ARM_B = None
_WORKER_SENTENCE_MODEL = None


def bucket_spaces(count):
    if count == 0:
        return "ZERO"
    if count == 1:
        return "ONE"
    if count == 2:
        return "TWO"
    return "THREE_PLUS"


def bucket_word_length(length):
    if length == 0:
        return "ZERO"
    if length <= 2:
        return "SHORT"
    if length <= 5:
        return "MEDIUM"
    return "LONG"


def punctuation_features(text, index):
    """Features surrounding punctuation, excluding punctuation identity."""

    left = text[index - 1] if index > 0 else ""
    left_class = (
        mb33.structural_class(left) if left else "BOS"
    )

    # Length of the immediately preceding alphanumeric word.
    word_length = 0
    cursor = index - 1

    while cursor >= 0 and text[cursor].isalnum():
        word_length += 1
        cursor -= 1

    # Whitespace immediately following the punctuation.
    cursor = index + 1
    spaces = 0
    saw_newline = False

    while cursor < len(text) and text[cursor].isspace():
        if text[cursor] in "\r\n":
            saw_newline = True
        spaces += 1
        cursor += 1

    if cursor >= len(text):
        right_char = ""
        right_class = "EOS"
        right_case = "EOS"
    else:
        right_char = text[cursor]
        right_class = mb33.structural_class(right_char)

        if right_char.isupper():
            right_case = "UPPER"
        elif right_char.islower():
            right_case = "LOWER"
        elif right_char.isdigit():
            right_case = "DIGIT"
        else:
            right_case = "OTHER"

    gap_bucket = bucket_spaces(spaces)
    word_bucket = bucket_word_length(word_length)
    newline_flag = "NEWLINE" if saw_newline else "NO_NEWLINE"

    # Ordered back-off levels: detailed evidence first, then broader contexts.
    return (
        (
            "FULL",
            left_class,
            right_class,
            right_case,
            gap_bucket,
            newline_flag,
            word_bucket,
        ),
        (
            "CASE_GAP",
            right_case,
            gap_bucket,
            newline_flag,
            left_class,
        ),
        (
            "BOUNDARY",
            right_case,
            gap_bucket,
            newline_flag,
        ),
        (
            "CLASSES",
            left_class,
            right_class,
        ),
    )


class SentenceBoundaryPunctuationModel:
    """
    Support-trained punctuation identity model.

    Learns P(punctuation | surrounding sentence-boundary features).
    Scores use a smoothed log-likelihood ratio against global punctuation
    frequency, with a back-off hierarchy for sparse contexts.
    """

    def __init__(self, training_texts, alpha=0.5):
        self.alpha = float(alpha)
        self.symbols = tuple(sorted(mb25.PUNCTUATION))
        self.vocabulary_size = len(self.symbols)

        if not self.vocabulary_size:
            raise ValueError("Punctuation vocabulary is empty.")

        self.global_counts = Counter()
        self.global_total = 0

        self.level_counts = [
            defaultdict(Counter)
            for _ in range(4)
        ]
        self.level_totals = [
            Counter()
            for _ in range(4)
        ]

        for text in training_texts:
            mb25.validate_ascii(text, "Sentence-boundary training text")

            for index, symbol in enumerate(text):
                if symbol not in mb25.PUNCTUATION:
                    continue

                features = punctuation_features(text, index)

                self.global_counts[symbol] += 1
                self.global_total += 1

                for level, feature in enumerate(features):
                    self.level_counts[level][feature][symbol] += 1
                    self.level_totals[level][feature] += 1

        if self.global_total == 0:
            raise ValueError(
                "Training support plaintext contains no punctuation."
            )

    def global_probability(self, symbol):
        return (
            self.global_counts[symbol] + self.alpha
        ) / (
            self.global_total + self.alpha * self.vocabulary_size
        )

    def conditional_probability(self, symbol, level, feature):
        counts = self.level_counts[level][feature]
        total = self.level_totals[level][feature]

        return (
            counts[symbol] + self.alpha
        ) / (
            total + self.alpha * self.vocabulary_size
        )

    def score(self, text):
        """
        Mean punctuation log-likelihood-ratio evidence.

        Each punctuation event contributes a weighted combination of
        detailed and back-off context evidence. No-punctuation text scores 0.
        """

        if not text:
            return 0.0

        event_scores = []

        level_weights = (0.40, 0.30, 0.20, 0.10)

        for index, symbol in enumerate(text):
            if symbol not in mb25.PUNCTUATION:
                continue

            features = punctuation_features(text, index)
            global_p = self.global_probability(symbol)

            evidence = 0.0

            for level, feature in enumerate(features):
                conditional_p = self.conditional_probability(
                    symbol,
                    level,
                    feature,
                )

                evidence += level_weights[level] * math.log(
                    max(conditional_p, 1e-12)
                    / max(global_p, 1e-12)
                )

            event_scores.append(evidence)

        return (
            sum(event_scores) / max(1, len(text))
            if event_scores else 0.0
        )

    def diagnostics(self):
        return {
            "training_punctuation_events": self.global_total,
            "training_punctuation_counts": {
                repr(symbol): count
                for symbol, count in sorted(self.global_counts.items())
            },
            "observed_contexts_by_level": [
                len(counts) for counts in self.level_counts
            ],
            "alpha": self.alpha,
            "level_weights": [0.40, 0.30, 0.20, 0.10],
        }


class MB38ScoringModel:
    """MB-3.3 scoring plus weighted MB-3.8 sentence-boundary evidence."""

    def __init__(self, base_model, sentence_model, sentence_weight):
        self.base_model = base_model
        self.sentence_model = sentence_model
        self.sentence_weight = float(sentence_weight)

    def score(self, text):
        base_score, base_parts = self.base_model.score(text)
        sentence_score = self.sentence_model.score(text)

        contribution = self.sentence_weight * sentence_score
        total = base_score + contribution

        components = dict(base_parts)
        components.update({
            "mb38_sentence_boundary": sentence_score,
            "mb38_sentence_weight": self.sentence_weight,
            "mb38_sentence_contribution": contribution,
            "mb38_composite": total,
        })

        return total, components


def initialise_worker(training_texts, boundary_weight, boundary_alpha,
                      sentence_alpha, sentence_weight):
    global _WORKER_BASE_MODEL
    global _WORKER_ARM_A
    global _WORKER_ARM_B
    global _WORKER_SENTENCE_MODEL

    _WORKER_BASE_MODEL = mb25.StructuralConstraintModel(training_texts)

    boundary_model = mb33.StructuralBoundaryModel(
        training_texts,
        alpha=boundary_alpha,
    )

    # Both arms share the same base and MB-3.3 boundary model.
    arm_a_base = mb33.MB33ScoringModel(
        _WORKER_BASE_MODEL,
        boundary_model,
        boundary_weight,
    )

    _WORKER_SENTENCE_MODEL = SentenceBoundaryPunctuationModel(
        training_texts,
        alpha=sentence_alpha,
    )

    _WORKER_ARM_A = arm_a_base

    _WORKER_ARM_B = MB38ScoringModel(
        arm_a_base,
        _WORKER_SENTENCE_MODEL,
        sentence_weight,
    )


def serialise_mapping(mapping):
    return {
        str(ord(cipher)): ord(plain)
        for cipher, plain in mapping.items()
    }


def run_arm(query, known, baseline_mapping, model, arm_name):
    baseline_score, baseline_parts = model.score(
        mb30.decode(query, baseline_mapping)
    )

    assigned_mapping, assignment_info = (
        mb30.build_global_assignment(
            query,
            known,
            baseline_mapping,
            baseline_score,
            model,
        )
    )

    assigned_score, assigned_parts = model.score(
        mb30.decode(query, assigned_mapping)
    )

    if assigned_score > baseline_score:
        chosen_mapping = dict(assigned_mapping)
        chosen_score = assigned_score
        chosen_parts = assigned_parts
        chosen_method = "global_assignment"
    else:
        chosen_mapping = dict(baseline_mapping)
        chosen_score = baseline_score
        chosen_parts = baseline_parts
        chosen_method = "baseline_retained"

    if len(set(chosen_mapping.values())) != len(chosen_mapping):
        raise RuntimeError(
            f"{arm_name}: mapping is not bijective."
        )

    for cipher_symbol, plain_symbol in known.items():
        if chosen_mapping.get(cipher_symbol) != plain_symbol:
            raise RuntimeError(
                f"{arm_name}: support mapping changed."
            )

    return {
        "baseline_prediction": mb30.decode(query, baseline_mapping),
        "prediction": mb30.decode(query, chosen_mapping),
        "baseline_mapping": serialise_mapping(baseline_mapping),
        "assignment_mapping": serialise_mapping(assigned_mapping),
        "mapping": serialise_mapping(chosen_mapping),
        "baseline_score": baseline_score,
        "assignment_score": assigned_score,
        "score": chosen_score,
        "score_components": chosen_parts,
        "assignment": assignment_info,
        "chosen_method": chosen_method,
        "bijection_valid": True,
        "support_mappings_fixed": True,
    }


def predict_episode(task):
    if (
        _WORKER_BASE_MODEL is None
        or _WORKER_ARM_A is None
        or _WORKER_ARM_B is None
    ):
        raise RuntimeError("Worker models were not initialised.")

    started = time.perf_counter()
    query = task["query_ciphertext"]

    known = mb25.build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    # One baseline optimisation, shared by both experimental arms.
    baseline_mapping, baseline_base_score, baseline_base_parts = (
        mb25.optimise(
            query,
            known,
            _WORKER_BASE_MODEL,
            task["baseline_iterations"],
            task["baseline_restarts"],
            task["seed"],
        )
    )

    arm_a = run_arm(
        query,
        known,
        baseline_mapping,
        _WORKER_ARM_A,
        "A",
    )

    arm_b = run_arm(
        query,
        known,
        baseline_mapping,
        _WORKER_ARM_B,
        "B",
    )

    return {
        "episode_id": task["episode_id"],
        "query_ciphertext": query,
        "known_mapping": serialise_mapping(known),
        "unseen_mask": [c not in known for c in query],
        "baseline_base_score": baseline_base_score,
        "baseline_base_components": baseline_base_parts,
        "arms": {
            "A": arm_a,
            "B": arm_b,
        },
        "runtime_seconds": time.perf_counter() - started,
    }


def evaluate_arm(predictions, labels, arm):
    rows = []

    for item in predictions:
        result = item["arms"][arm]
        rows.append({
            "episode_id": item["episode_id"],
            "query_ciphertext": item["query_ciphertext"],
            "known_mapping": item["known_mapping"],
            "baseline_prediction": result["baseline_prediction"],
            "prediction": result["prediction"],
            "baseline_mapping": result["baseline_mapping"],
            "mapping": result["mapping"],
            "unseen_mask": item["unseen_mask"],
        })

    baseline_metrics = mb30.evaluate(
        rows,
        labels,
        "baseline_prediction",
        "baseline_mapping",
    )

    arm_metrics = mb30.evaluate(
        rows,
        labels,
        "prediction",
        "mapping",
    )

    return baseline_metrics, arm_metrics


def punctuation_mapping_diagnostics(predictions, labels, arm):
    correct = Counter()
    total = Counter()

    for item in predictions:
        episode_id = item["episode_id"]
        truth = labels[episode_id]
        query = item["query_ciphertext"]

        truth_mapping = mb30.make_truth_mapping(query, truth)
        predicted_mapping = item["arms"][arm]["mapping"]

        for cipher_symbol in set(query):
            if cipher_symbol not in truth_mapping:
                continue

            true_plain = truth_mapping[cipher_symbol]

            if true_plain not in mb25.PUNCTUATION:
                continue

            key = str(ord(cipher_symbol))
            predicted_plain = predicted_mapping.get(key)

            total[true_plain] += 1

            if predicted_plain == ord(true_plain):
                correct[true_plain] += 1

    result = {}

    for symbol in sorted(total):
        result[repr(symbol)] = {
            "correct": correct[symbol],
            "total": total[symbol],
            "accuracy": correct[symbol] / total[symbol],
        }

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)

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
        default="validation",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--baseline-iterations", type=int, default=1200)
    parser.add_argument("--baseline-restarts", type=int, default=2)
    parser.add_argument("--boundary-weight", type=float, default=0.08)
    parser.add_argument("--boundary-alpha", type=float, default=0.5)
    parser.add_argument("--sentence-weight", type=float, default=0.08)
    parser.add_argument("--sentence-alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb38_sentence_boundary_results.json",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.baseline_iterations < 1:
        parser.error("--baseline-iterations must be positive")
    if args.baseline_restarts < 1:
        parser.error("--baseline-restarts must be positive")
    if args.boundary_weight < 0 or args.sentence_weight < 0:
        parser.error("Signal weights cannot be negative")
    if args.boundary_alpha <= 0 or args.sentence_alpha <= 0:
        parser.error("Smoothing alpha values must be positive")

    episodes = mb25.read_jsonl(args.episodes)

    training_texts = [
        row["support_plaintext"]
        for row in episodes
        if row["split"] == "train"
    ]

    selected = [
        row for row in episodes
        if row["split"] == args.split
    ]

    if args.limit:
        selected = selected[:args.limit]

    if not training_texts:
        raise ValueError("No training support plaintext found.")
    if not selected:
        raise ValueError(f"No episodes found for split={args.split}")

    tasks = []

    for index, row in enumerate(selected):
        for field in (
            "support_ciphertext",
            "support_plaintext",
            "query_ciphertext",
        ):
            mb25.validate_ascii(row[field], field)

        tasks.append({
            "episode_id": row["episode_id"],
            "support_ciphertext": row["support_ciphertext"],
            "support_plaintext": row["support_plaintext"],
            "query_ciphertext": row["query_ciphertext"],
            "baseline_iterations": args.baseline_iterations,
            "baseline_restarts": args.baseline_restarts,
            "seed": args.seed + index * 1009,
        })

    print("=" * 78)
    print("FLYCIPHER MB-3.8 — SENTENCE-BOUNDARY PUNCTUATION EVIDENCE")
    print("=" * 78)
    print(f"Split: {args.split}")
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Baseline iterations/restarts: "
          f"{args.baseline_iterations}/{args.baseline_restarts}")
    print(f"MB-3.3 boundary weight: {args.boundary_weight}")
    print(f"Sentence signal weight: {args.sentence_weight}")
    print(f"Sentence smoothing alpha: {args.sentence_alpha}")
    print("Arm A: MB-3.3 boundary only")
    print("Arm B: MB-3.3 boundary + sentence punctuation evidence")
    print("Training source: training support plaintext only")
    print("Query labels: unavailable during prediction")
    print()

    predictions = []

    print("Phase 1: parallel predictions.")

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(
            training_texts,
            args.boundary_weight,
            args.boundary_alpha,
            args.sentence_alpha,
            args.sentence_weight,
        ),
    ) as pool:
        futures = {
            pool.submit(predict_episode, task): task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):
            item = future.result()
            predictions.append(item)

            a = item["arms"]["A"]
            b = item["arms"]["B"]

            print(
                f"{item['episode_id']} | "
                f"A={a['chosen_method']} "
                f"{a['baseline_score']:.5f}->{a['score']:.5f} | "
                f"B={b['chosen_method']} "
                f"{b['baseline_score']:.5f}->{b['score']:.5f} | "
                f"sentence={b['score_components']['mb38_sentence_boundary']:.5f} | "
                f"{item['runtime_seconds']:.1f}s"
            )

    predictions.sort(key=lambda item: item["episode_id"])

    # Query labels are deliberately loaded only after all predictions.
    print("\nPhase 2: predictions complete. Loading query labels.")

    label_rows = mb25.read_jsonl(args.labels)
    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    missing = [
        item["episode_id"]
        for item in predictions
        if item["episode_id"] not in labels
    ]

    if missing:
        raise KeyError(f"Missing query labels: {missing[:5]}")

    baseline_a, metrics_a = evaluate_arm(predictions, labels, "A")
    baseline_b, metrics_b = evaluate_arm(predictions, labels, "B")

    # The two arms share the same baseline optimiser, so these should match.
    if baseline_a != baseline_b:
        raise RuntimeError("Shared baseline metrics unexpectedly differ.")

    diagnostics = {
        "A": punctuation_mapping_diagnostics(predictions, labels, "A"),
        "B": punctuation_mapping_diagnostics(predictions, labels, "B"),
    }

    sentence_diagnostics = SentenceBoundaryPunctuationModel(
        training_texts,
        alpha=args.sentence_alpha,
    ).diagnostics()

    output = {
        "model": "FlyCipher MB-3.8 Sentence-Boundary Punctuation Evidence",
        "split": args.split,
        "workers": args.workers,
        "baseline_iterations": args.baseline_iterations,
        "baseline_restarts": args.baseline_restarts,
        "boundary_weight": args.boundary_weight,
        "boundary_alpha": args.boundary_alpha,
        "sentence_weight": args.sentence_weight,
        "sentence_alpha": args.sentence_alpha,
        "seed": args.seed,
        "training_source": "Training episode support_plaintext only",
        "query_labels_loaded_after_prediction": True,
        "support_mappings_fixed": True,
        "global_bijection_preserved": True,
        "episode_level_parallelism": True,
        "nested_parallelism": False,
        "arms": {
            "A": "MB-3.3 boundary evidence, sentence signal disabled",
            "B": "MB-3.3 boundary evidence + MB-3.8 sentence punctuation evidence",
        },
        "sentence_model_diagnostics": sentence_diagnostics,
        "baseline_metrics": baseline_a,
        "arm_a_metrics": metrics_a,
        "arm_b_metrics": metrics_b,
        "punctuation_mapping_diagnostics": diagnostics,
        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("BENCHMARK SUMMARY")
    print("=" * 78)

    for title, metrics in (
        ("SHARED MB-2.5 BASELINE", baseline_a),
        ("ARM A — MB-3.3 BOUNDARY", metrics_a),
        ("ARM B — MB-3.3 + MB-3.8 SENTENCE", metrics_b),
    ):
        print(f"\n{title}")
        print(f"  Character accuracy:        "
              f"{metrics['micro_character_accuracy']:.3%}")
        print(f"  Known character accuracy:  "
              f"{metrics['known_character_accuracy']:.3%}")
        print(f"  Unseen character accuracy: "
              f"{metrics['unseen_character_accuracy']:.3%}")
        print(f"  Unseen mapping accuracy:   "
              f"{metrics['unseen_mapping_accuracy']:.3%}")
        print(f"  Exact plaintext:           "
              f"{metrics['exact_plaintext_episodes']}/"
              f"{metrics['episodes']}")
        print(f"  Exact unseen mapping:      "
              f"{metrics['exact_mapping_episodes']}/"
              f"{metrics['episodes']}")

    print("\nPUNCTUATION MAPPING ACCURACY")
    for arm in ("A", "B"):
        print(f"\nArm {arm}")
        for symbol, values in diagnostics[arm].items():
            print(
                f"  {symbol:>8}: "
                f"{values['correct']}/{values['total']} "
                f"({values['accuracy']:.1%})"
            )

    print(f"\nSaved results: {args.output}")
    print("=" * 78)


if __name__ == "__main__":
    main()