#!/usr/bin/env python3
"""
FlyCipher MB-3.9 — Punctuation and Structural Identity Discrimination

Controlled comparison:
  Arm A: frozen MB-3.3 structural boundary evidence.
  Arm B: MB-3.3 + learned structural-symbol identity evidence.

The identity model distinguishes individual punctuation and ASCII control
symbols, rather than merging control characters into one generic category.

Training:
  Training episodes' support_plaintext only.

Query labels:
  Loaded only after every prediction has completed.

One shared MB-2.5 optimisation per episode.
Independent Hungarian assignments and regression guards.
Episode-level multiprocessing; no nested parallelism.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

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
_WORKER_IDENTITY_MODEL = None


def bucket_number(value):
    if value <= 0:
        return "ZERO"
    if value == 1:
        return "ONE"
    if value <= 3:
        return "TWO_THREE"
    if value <= 7:
        return "FOUR_SEVEN"
    return "EIGHT_PLUS"


def case_class(char):
    if not char:
        return "NONE"
    if char.isupper():
        return "UPPER"
    if char.islower():
        return "LOWER"
    if char.isdigit():
        return "DIGIT"
    return "OTHER"


def word_length_before(text, index):
    cursor = index - 1
    length = 0
    while cursor >= 0 and text[cursor].isalnum():
        length += 1
        cursor -= 1
    return length


def word_length_after(text, index):
    cursor = index + 1
    length = 0
    while cursor < len(text) and text[cursor].isalnum():
        length += 1
        cursor += 1
    return length


def structural_symbols():
    """
    Include individual ASCII controls plus punctuation.

    Space is intentionally excluded because MB-2.5 already has dedicated
    formatting evidence for spaces.
    """
    controls = {chr(i) for i in range(32)}
    controls.add(chr(127))
    return set(mb25.PUNCTUATION) | controls


STRUCTURAL_SYMBOLS = structural_symbols()


def identity_features(text, index):
    """Return a back-off hierarchy of context features for one symbol."""

    symbol = text[index]

    left = text[index - 1] if index > 0 else ""
    right = text[index + 1] if index + 1 < len(text) else ""

    left_class = mb33.structural_class(left) if left else "BOS"
    right_class = mb33.structural_class(right) if right else "EOS"

    left_case = case_class(left)
    right_case = case_class(right)

    left_space = "YES" if left and left.isspace() else "NO"
    right_space = "YES" if right and right.isspace() else "NO"

    before_length = word_length_before(text, index)
    after_length = word_length_after(text, index)

    # Count whitespace immediately after the symbol.
    cursor = index + 1
    gap = 0
    newline_after = False

    while cursor < len(text) and text[cursor].isspace():
        gap += 1
        if text[cursor] in "\r\n":
            newline_after = True
        cursor += 1

    # Count whitespace immediately before the symbol.
    cursor = index - 1
    before_gap = 0
    newline_before = False

    while cursor >= 0 and text[cursor].isspace():
        before_gap += 1
        if text[cursor] in "\r\n":
            newline_before = True
        cursor -= 1

    # Position relative to line boundaries.
    line_start = text.rfind("\n", 0, index) + 1
    line_end = text.find("\n", index)
    if line_end < 0:
        line_end = len(text)

    chars_from_line_start = index - line_start
    chars_to_line_end = line_end - index - 1

    if chars_from_line_start == 0:
        line_position = "LINE_START"
    elif chars_to_line_end == 0:
        line_position = "LINE_END"
    else:
        line_position = "LINE_MIDDLE"

    return (
        (
            "LOCAL",
            left_class,
            right_class,
            left_case,
            right_case,
            left_space,
            right_space,
            bucket_number(before_gap),
            bucket_number(gap),
            "NL_BEFORE" if newline_before else "NO_NL_BEFORE",
            "NL_AFTER" if newline_after else "NO_NL_AFTER",
            bucket_number(before_length),
            bucket_number(after_length),
            line_position,
        ),
        (
            "TOKEN",
            left_class,
            right_class,
            left_space,
            right_space,
            right_case,
            "NL_AFTER" if newline_after else "NO_NL_AFTER",
            bucket_number(before_length),
            bucket_number(after_length),
        ),
        (
            "BOUNDARY",
            left_space,
            right_space,
            right_case,
            "NL_BEFORE" if newline_before else "NO_NL_BEFORE",
            "NL_AFTER" if newline_after else "NO_NL_AFTER",
            line_position,
        ),
        (
            "CLASS",
            left_class,
            right_class,
        ),
    )


class PunctuationIdentityModel:
    """
    Learns identity-specific structural-symbol distributions from support text.

    For each structural event, score:
        log P(symbol | context) - log P(symbol)

    Conditional distributions use four context back-off levels. The
    contribution is averaged over the complete text length to keep its scale
    controlled when added to the existing MB-3.3 score.
    """

    LEVEL_WEIGHTS = (0.40, 0.30, 0.20, 0.10)

    def __init__(self, training_texts, alpha=0.5):
        self.alpha = float(alpha)
        self.symbols = tuple(sorted(STRUCTURAL_SYMBOLS))
        self.vocabulary_size = len(self.symbols)

        if not self.symbols:
            raise ValueError("Structural-symbol vocabulary is empty.")

        self.global_counts = Counter()
        self.global_total = 0

        self.level_counts = [
            defaultdict(Counter) for _ in range(4)
        ]
        self.level_totals = [
            Counter() for _ in range(4)
        ]

        for text in training_texts:
            mb25.validate_ascii(text, "Identity training text")

            for index, symbol in enumerate(text):
                if symbol not in STRUCTURAL_SYMBOLS:
                    continue

                self.global_counts[symbol] += 1
                self.global_total += 1

                for level, feature in enumerate(
                    identity_features(text, index)
                ):
                    self.level_counts[level][feature][symbol] += 1
                    self.level_totals[level][feature] += 1

        if self.global_total == 0:
            raise ValueError(
                "Training support plaintext has no structural symbols."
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

    def event_evidence(self, text, index):
        symbol = text[index]
        global_p = self.global_probability(symbol)

        result = 0.0
        details = []

        for level, feature in enumerate(
            identity_features(text, index)
        ):
            conditional_p = self.conditional_probability(
                symbol,
                level,
                feature,
            )

            ratio = math.log(
                max(conditional_p, 1e-12)
                / max(global_p, 1e-12)
            )

            weighted = self.LEVEL_WEIGHTS[level] * ratio
            result += weighted

            details.append({
                "level": level,
                "weight": self.LEVEL_WEIGHTS[level],
                "log_ratio": ratio,
                "weighted_evidence": weighted,
            })

        return result, details

    def score(self, text):
        if not text:
            return 0.0

        total = 0.0

        for index, symbol in enumerate(text):
            if symbol not in STRUCTURAL_SYMBOLS:
                continue

            evidence, _ = self.event_evidence(text, index)
            total += evidence

        return total / max(1, len(text))

    def diagnostics(self):
        return {
            "vocabulary_size": self.vocabulary_size,
            "vocabulary": [
                repr(symbol) for symbol in self.symbols
            ],
            "training_structural_events": self.global_total,
            "training_symbol_counts": {
                repr(symbol): count
                for symbol, count in sorted(
                    self.global_counts.items(),
                    key=lambda item: ord(item[0]),
                )
            },
            "observed_contexts_by_level": [
                len(level) for level in self.level_counts
            ],
            "level_weights": list(self.LEVEL_WEIGHTS),
            "alpha": self.alpha,
        }


class MB39ScoringModel:
    """MB-3.3 plus weighted punctuation-identity evidence."""

    def __init__(self, base_model, identity_model, identity_weight):
        self.base_model = base_model
        self.identity_model = identity_model
        self.identity_weight = float(identity_weight)

    def score(self, text):
        base_score, base_parts = self.base_model.score(text)
        identity_score = self.identity_model.score(text)
        contribution = self.identity_weight * identity_score

        components = dict(base_parts)
        components.update({
            "mb39_identity_score": identity_score,
            "mb39_identity_weight": self.identity_weight,
            "mb39_identity_contribution": contribution,
            "mb39_composite": base_score + contribution,
        })

        return base_score + contribution, components


def initialise_worker(
    training_texts,
    boundary_weight,
    boundary_alpha,
    identity_alpha,
    identity_weight,
):
    global _WORKER_BASE_MODEL
    global _WORKER_ARM_A
    global _WORKER_ARM_B
    global _WORKER_IDENTITY_MODEL

    _WORKER_BASE_MODEL = mb25.StructuralConstraintModel(training_texts)

    boundary_model = mb33.StructuralBoundaryModel(
        training_texts,
        alpha=boundary_alpha,
    )

    _WORKER_ARM_A = mb33.MB33ScoringModel(
        _WORKER_BASE_MODEL,
        boundary_model,
        boundary_weight,
    )

    _WORKER_IDENTITY_MODEL = PunctuationIdentityModel(
        training_texts,
        alpha=identity_alpha,
    )

    _WORKER_ARM_B = MB39ScoringModel(
        _WORKER_ARM_A,
        _WORKER_IDENTITY_MODEL,
        identity_weight,
    )


def serialise_mapping(mapping):
    return {
        str(ord(cipher)): ord(plain)
        for cipher, plain in mapping.items()
    }


def run_arm(query, known, baseline_mapping, model, arm_name):
    baseline_prediction = mb30.decode(query, baseline_mapping)
    baseline_score, baseline_parts = model.score(baseline_prediction)

    assigned_mapping, assignment_info = mb30.build_global_assignment(
        query,
        known,
        baseline_mapping,
        baseline_score,
        model,
    )

    assigned_prediction = mb30.decode(query, assigned_mapping)
    assigned_score, assigned_parts = model.score(assigned_prediction)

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
        raise RuntimeError(f"{arm_name}: mapping is not bijective.")

    for cipher_symbol, plain_symbol in known.items():
        if chosen_mapping.get(cipher_symbol) != plain_symbol:
            raise RuntimeError(f"{arm_name}: support mapping changed.")

    return {
        "baseline_prediction": baseline_prediction,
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

    # Shared conventional optimiser: one run for both arms.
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
        query, known, baseline_mapping, _WORKER_ARM_A, "A"
    )
    arm_b = run_arm(
        query, known, baseline_mapping, _WORKER_ARM_B, "B"
    )

    return {
        "episode_id": task["episode_id"],
        "query_ciphertext": query,
        "known_mapping": serialise_mapping(known),
        "unseen_mask": [c not in known for c in query],
        "baseline_base_score": baseline_base_score,
        "baseline_base_components": baseline_base_parts,
        "arms": {"A": arm_a, "B": arm_b},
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
        rows, labels, "baseline_prediction", "baseline_mapping"
    )
    arm_metrics = mb30.evaluate(
        rows, labels, "prediction", "mapping"
    )

    return baseline_metrics, arm_metrics


def structural_mapping_diagnostics(predictions, labels, arm):
    correct = Counter()
    total = Counter()
    confusion = Counter()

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
            if true_plain not in STRUCTURAL_SYMBOLS:
                continue

            key = str(ord(cipher_symbol))
            predicted_ordinal = predicted_mapping.get(key)

            total[true_plain] += 1

            if predicted_ordinal == ord(true_plain):
                correct[true_plain] += 1
            else:
                predicted_char = (
                    chr(predicted_ordinal)
                    if predicted_ordinal is not None else None
                )
                confusion[(true_plain, predicted_char)] += 1

    per_symbol = {}

    for symbol in sorted(total, key=ord):
        per_symbol[repr(symbol)] = {
            "correct": correct[symbol],
            "total": total[symbol],
            "accuracy": correct[symbol] / total[symbol],
        }

    top_confusions = [
        {
            "true_symbol": repr(true_symbol),
            "predicted_symbol": (
                repr(predicted_symbol)
                if predicted_symbol is not None else None
            ),
            "count": count,
        }
        for (true_symbol, predicted_symbol), count
        in confusion.most_common(30)
    ]

    return {
        "per_symbol": per_symbol,
        "top_confusions": top_confusions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--episodes", type=Path,
        default=DATA / "episodes.jsonl",
    )
    parser.add_argument(
        "--labels", type=Path,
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
    parser.add_argument("--identity-weight", type=float, default=0.08)
    parser.add_argument("--identity-alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path,
        default=DATA / "mb39_punctuation_identity_results.json",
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
    if args.boundary_weight < 0 or args.identity_weight < 0:
        parser.error("Signal weights cannot be negative")
    if args.boundary_alpha <= 0 or args.identity_alpha <= 0:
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
    print("FLYCIPHER MB-3.9 — PUNCTUATION IDENTITY DISCRIMINATION")
    print("=" * 78)
    print(f"Split: {args.split}")
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(
        f"Baseline iterations/restarts: "
        f"{args.baseline_iterations}/{args.baseline_restarts}"
    )
    print(f"MB-3.3 boundary weight: {args.boundary_weight}")
    print(f"Identity signal weight: {args.identity_weight}")
    print(f"Identity smoothing alpha: {args.identity_alpha}")
    print(f"Structural vocabulary size: {len(STRUCTURAL_SYMBOLS)}")
    print("Arm A: MB-3.3 boundary only")
    print("Arm B: MB-3.3 + individual structural-symbol identity")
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
            args.identity_alpha,
            args.identity_weight,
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
                f"identity="
                f"{b['score_components']['mb39_identity_score']:.5f} | "
                f"{item['runtime_seconds']:.1f}s"
            )

    predictions.sort(key=lambda item: item["episode_id"])

    # Labels are not read until every prediction has finished.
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

    if baseline_a != baseline_b:
        raise RuntimeError("Shared baseline metrics unexpectedly differ.")

    diagnostics = {
        "A": structural_mapping_diagnostics(predictions, labels, "A"),
        "B": structural_mapping_diagnostics(predictions, labels, "B"),
    }

    identity_diagnostics = PunctuationIdentityModel(
        training_texts,
        alpha=args.identity_alpha,
    ).diagnostics()

    output = {
        "model": "FlyCipher MB-3.9 Punctuation Identity Discrimination",
        "split": args.split,
        "workers": args.workers,
        "baseline_iterations": args.baseline_iterations,
        "baseline_restarts": args.baseline_restarts,
        "boundary_weight": args.boundary_weight,
        "boundary_alpha": args.boundary_alpha,
        "identity_weight": args.identity_weight,
        "identity_alpha": args.identity_alpha,
        "seed": args.seed,
        "training_source": "Training episode support_plaintext only",
        "query_labels_loaded_after_prediction": True,
        "support_mappings_fixed": True,
        "global_bijection_preserved": True,
        "episode_level_parallelism": True,
        "nested_parallelism": False,
        "arms": {
            "A": "MB-3.3 boundary evidence only",
            "B": "MB-3.3 + MB-3.9 structural identity evidence",
        },
        "identity_model_diagnostics": identity_diagnostics,
        "baseline_metrics": baseline_a,
        "arm_a_metrics": metrics_a,
        "arm_b_metrics": metrics_b,
        "structural_mapping_diagnostics": diagnostics,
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
        ("ARM B — MB-3.3 + MB-3.9 IDENTITY", metrics_b),
    ):
        print(f"\n{title}")
        print(
            f"  Character accuracy:        "
            f"{metrics['micro_character_accuracy']:.3%}"
        )
        print(
            f"  Known character accuracy:  "
            f"{metrics['known_character_accuracy']:.3%}"
        )
        print(
            f"  Unseen character accuracy: "
            f"{metrics['unseen_character_accuracy']:.3%}"
        )
        print(
            f"  Unseen mapping accuracy:   "
            f"{metrics['unseen_mapping_accuracy']:.3%}"
        )
        print(
            f"  Exact plaintext:           "
            f"{metrics['exact_plaintext_episodes']}/"
            f"{metrics['episodes']}"
        )
        print(
            f"  Exact unseen mapping:      "
            f"{metrics['exact_mapping_episodes']}/"
            f"{metrics['episodes']}"
        )

    print("\nSTRUCTURAL SYMBOL MAPPING ACCURACY")

    for arm in ("A", "B"):
        print(f"\nArm {arm}")
        for symbol, values in diagnostics[arm]["per_symbol"].items():
            print(
                f"  {symbol:>8}: "
                f"{values['correct']}/{values['total']} "
                f"({values['accuracy']:.1%})"
            )

        print("  Most common confusions:")
        for item in diagnostics[arm]["top_confusions"][:10]:
            print(
                f"    {item['true_symbol']} -> "
                f"{item['predicted_symbol']}: {item['count']}"
            )

    print(f"\nSaved results: {args.output}")
    print("=" * 78)


if __name__ == "__main__":
    main()
