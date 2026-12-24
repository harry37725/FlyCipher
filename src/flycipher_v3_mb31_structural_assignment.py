#!/usr/bin/env python3
"""
FlyCipher V3 — MB-3.1A Structural Boundary Assignment

MB-2.5 baseline:
    Original punctuation-aware scoring and simulated annealing.

MB-3.1A:
    1. Run the unchanged MB-2.5 optimiser.
    2. Build a unary candidate-evidence matrix.
    3. Add support-trained punctuation and line-boundary evidence.
    4. Solve a global bijective assignment with the Hungarian algorithm.
    5. Do not run post-assignment annealing.

Query labels are loaded only after all predictions have completed.

This is a computational cryptanalysis experiment. The structural boundary
model is a statistical language model, not a biologically measured circuit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Avoid nested numerical-library parallelism inside episode workers.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import flycipher_v3_mb25_punctuation as mb25


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

_WORKER_MODEL = None
_WORKER_BOUNDARY = None


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def decode(query, mapping):
    return "".join(mapping[c] for c in query)


def mapping_to_json(mapping):
    return {str(ord(k)): ord(v) for k, v in mapping.items()}


def mapping_from_json(raw):
    return {chr(int(k)): chr(int(v)) for k, v in raw.items()}


def build_known_mapping(cipher, plain):
    return mb25.build_known_mapping(cipher, plain)


def unknown_symbols(query, known):
    return sorted(set(query) - set(known))


# ---------------------------------------------------------------------
# Support-trained structural boundary model
# ---------------------------------------------------------------------

class BoundaryModel:
    """
    Learns local character-class patterns around punctuation and newlines.

    It uses only training support plaintext. It does not use query labels.

    The model learns:
      - left/right character classes around punctuation
      - left/right character classes around newlines
      - sentence-ending and line-start patterns
      - punctuation identity conditioned on local class context
    """

    def __init__(self, training_texts, alpha=0.25):
        self.alpha = alpha

        self.punc_counts = defaultdict(Counter)
        self.punc_totals = Counter()

        self.newline_counts = defaultdict(Counter)
        self.newline_totals = Counter()

        self.sentence_end_counts = Counter()
        self.sentence_end_total = 0

        self.line_start_counts = Counter()
        self.line_start_total = 0

        self.punctuation_vocab = tuple(mb25.PUNCTUATION)

        for text in training_texts:
            self._learn_text(text)

    @staticmethod
    def _class(c):
        if c is None:
            return "BOS_EOS"
        return mb25.character_class(c)

    @classmethod
    def _context(cls, text, i):
        left = text[i - 1] if i > 0 else None
        right = text[i + 1] if i + 1 < len(text) else None
        return cls._class(left), cls._class(right)

    def _learn_text(self, text):
        for i, char in enumerate(text):
            left_class, right_class = self._context(text, i)
            context = (left_class, right_class)

            if char in mb25.PUNCTUATION:
                self.punc_counts[context][char] += 1
                self.punc_totals[context] += 1

                # Learn whether punctuation tends to end a sentence.
                if char in ".!?":
                    self.sentence_end_counts[
                        (left_class, right_class)
                    ] += 1
                    self.sentence_end_total += 1

            if char == "\n":
                self.newline_counts[context]["NEWLINE"] += 1
                self.newline_totals[context] += 1

                # Record the class of the first character after a line break.
                if i + 1 < len(text):
                    self.line_start_counts[
                        self._class(text[i + 1])
                    ] += 1
                    self.line_start_total += 1

    def punctuation_score(self, text):
        values = []
        vocab = max(1, len(self.punctuation_vocab))

        for i, char in enumerate(text):
            if char not in mb25.PUNCTUATION:
                continue

            context = self._context(text, i)
            counts = self.punc_counts[context]
            total = self.punc_totals[context]

            probability = (
                counts[char] + self.alpha
            ) / (
                total + self.alpha * vocab
            )
            values.append(math.log(probability))

        return sum(values) / max(1, len(values)) if values else 0.0

    def newline_score(self, text):
        positions = [i for i, c in enumerate(text) if c == "\n"]
        if not positions:
            return 0.0

        values = []
        for i in positions:
            context = self._context(text, i)
            counts = self.newline_counts[context]
            total = self.newline_totals[context]

            probability = (
                counts["NEWLINE"] + self.alpha
            ) / (
                total + self.alpha * 2
            )
            values.append(math.log(probability))

            if i + 1 < len(text):
                following_class = self._class(text[i + 1])
                count = self.line_start_counts[following_class]
                total_start = self.line_start_total

                p_start = (
                    count + self.alpha
                ) / (
                    total_start + self.alpha * 16
                )
                values.append(0.35 * math.log(p_start))

        return sum(values) / max(1, len(values))

    @staticmethod
    def sentence_boundary_score(text):
        """
        Explicit sentence-ending plausibility.

        A sentence-ending mark is more plausible after a word, digit,
        quote or closing bracket, and before whitespace, newline or EOS.

        These are soft structural preferences, not hard rules.
        """
        if not text:
            return 0.0

        score = 0.0
        count = 0

        for i, char in enumerate(text):
            if char not in ".!?":
                continue

            left = text[i - 1] if i > 0 else ""
            right = text[i + 1] if i + 1 < len(text) else ""

            left_ok = (
                bool(left)
                and (
                    left.isalnum()
                    or left in "\"')]} "
                )
            )
            right_ok = (
                not right
                or right.isspace()
                or right in "\"')]} "
            )

            score += 1.0 if left_ok else -0.8
            score += 0.8 if right_ok else -1.0
            count += 1

        return score / max(1, count)

    def score(self, text):
        punctuation = self.punctuation_score(text)
        newline = self.newline_score(text)
        sentence = self.sentence_boundary_score(text)

        # These are experimental additive evidence weights, not probabilities.
        total = (
            0.45 * punctuation
            + 0.35 * newline
            + 0.20 * sentence
        )

        return total, {
            "boundary_punctuation": punctuation,
            "boundary_newline": newline,
            "sentence_boundary": sentence,
        }


# ---------------------------------------------------------------------
# Candidate matrix and global assignment
# ---------------------------------------------------------------------

def combined_score(text, model, boundary_model):
    base, base_parts = model.score(text)
    boundary, boundary_parts = boundary_model.score(text)

    return base + 0.12 * boundary, {
        **base_parts,
        **boundary_parts,
        "combined": base + 0.12 * boundary,
    }


def build_candidate_matrix(query, known, baseline_mapping, model,
                           boundary_model):
    """
    Rows: unknown ciphertext symbols.
    Columns: plaintext symbols not already fixed by support.

    Each entry is the full-text score delta from assigning one candidate
    plaintext symbol to one unknown ciphertext symbol, holding other
    baseline mappings fixed.

    This is a unary approximation. The Hungarian algorithm then enforces
    the global one-to-one constraint.
    """
    unknown = unknown_symbols(query, known)
    used_plain = set(known.values())
    available = [c for c in mb25.ALPHABET if c not in used_plain]

    if len(available) < len(unknown):
        raise ValueError("Not enough available plaintext symbols.")

    baseline_text = decode(query, baseline_mapping)
    baseline_score, _ = combined_score(
        baseline_text, model, boundary_model
    )

    matrix = np.empty(
        (len(unknown), len(available)),
        dtype=np.float64,
    )

    positions = {
        c: [i for i, q in enumerate(query) if q == c]
        for c in unknown
    }

    baseline_chars = list(baseline_text)

    for row_index, cipher_char in enumerate(unknown):
        affected = positions[cipher_char]

        for col_index, plain_char in enumerate(available):
            trial = baseline_chars.copy()

            for pos in affected:
                trial[pos] = plain_char

            trial_text = "".join(trial)
            trial_score, _ = combined_score(
                trial_text, model, boundary_model
            )

            matrix[row_index, col_index] = (
                trial_score - baseline_score
            )

    return unknown, available, matrix, baseline_score


def solve_assignment(known, unknown, available, matrix):
    """
    Solve a maximum-weight rectangular assignment.

    Support mappings remain fixed. Unknown ciphertext symbols receive
    distinct unused plaintext symbols.
    """
    if matrix.size == 0:
        return dict(known)

    row_indices, col_indices = linear_sum_assignment(-matrix)

    mapping = dict(known)

    for row, col in zip(row_indices, col_indices):
        mapping[unknown[row]] = available[col]

    if len(mapping.values()) != len(set(mapping.values())):
        raise RuntimeError("Assignment violated global bijection.")

    return mapping


def predict_one(task):
    if _WORKER_MODEL is None or _WORKER_BOUNDARY is None:
        raise RuntimeError("Worker models were not initialised.")

    query = task["query_ciphertext"]

    known = build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    baseline_mapping, baseline_score, baseline_parts = mb25.optimise(
        query,
        known,
        _WORKER_MODEL,
        task["iterations"],
        task["restarts"],
        task["seed"],
    )

    unknown, available, matrix, matrix_baseline_score = (
        build_candidate_matrix(
            query,
            known,
            baseline_mapping,
            _WORKER_MODEL,
            _WORKER_BOUNDARY,
        )
    )

    final_mapping = solve_assignment(
        known,
        unknown,
        available,
        matrix,
    )

    prediction = decode(query, final_mapping)
    baseline_prediction = decode(query, baseline_mapping)

    final_score, final_parts = combined_score(
        prediction,
        _WORKER_MODEL,
        _WORKER_BOUNDARY,
    )

    baseline_combined_score, baseline_combined_parts = combined_score(
        baseline_prediction,
        _WORKER_MODEL,
        _WORKER_BOUNDARY,
    )

    # Candidate evidence diagnostics: selected score, row margin and
    # the best independent candidate before global competition.
    diagnostics = {}

    for row, cipher_char in enumerate(unknown):
        order = np.argsort(matrix[row])[::-1]
        best_col = int(order[0])
        second_score = (
            float(matrix[row, order[1]])
            if len(order) > 1 else None
        )

        assigned_plain = final_mapping[cipher_char]
        assigned_col = available.index(assigned_plain)

        diagnostics[str(ord(cipher_char))] = {
            "assigned_plaintext": ord(assigned_plain),
            "independent_best_plaintext": ord(available[best_col]),
            "assigned_delta": float(matrix[row, assigned_col]),
            "independent_best_delta": float(matrix[row, best_col]),
            "independent_margin": (
                float(matrix[row, best_col] - second_score)
                if second_score is not None else None
            ),
            "candidate_count": len(available),
        }

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "query_ciphertext": query,
        "prediction": prediction,
        "baseline_prediction": baseline_prediction,
        "known_symbol_count": len(known),
        "unknown_symbol_count": len(unknown),
        "baseline_score": float(baseline_score),
        "baseline_combined_score": float(baseline_combined_score),
        "final_combined_score": float(final_score),
        "baseline_score_components": baseline_combined_parts,
        "final_score_components": final_parts,
        "mapping": mapping_to_json(final_mapping),
        "baseline_mapping": mapping_to_json(baseline_mapping),
        "candidate_diagnostics": diagnostics,
        "candidate_matrix_shape": list(matrix.shape),
        "assignment_method": "Hungarian maximum-weight assignment",
        "post_assignment_refinement": False,
    }


# ---------------------------------------------------------------------
# Worker initialisation
# ---------------------------------------------------------------------

def initialise_worker(training_texts):
    global _WORKER_MODEL, _WORKER_BOUNDARY

    _WORKER_MODEL = mb25.StructuralConstraintModel(training_texts)
    _WORKER_BOUNDARY = BoundaryModel(training_texts)


# ---------------------------------------------------------------------
# Evaluation — labels are loaded only after prediction
# ---------------------------------------------------------------------

def true_mapping_from_query(cipher, plain):
    if len(cipher) != len(plain):
        raise ValueError("Query label length mismatch.")

    mapping = {}
    reverse = {}

    for c, p in zip(cipher, plain):
        if c in mapping and mapping[c] != p:
            raise ValueError("Query truth violates substitution consistency.")
        if p in reverse and reverse[p] != c:
            raise ValueError("Query truth violates bijection.")

        mapping[c] = p
        reverse[p] = c

    return mapping


def evaluate(predictions, labels):
    total_chars = correct_chars = 0
    unseen_chars = correct_unseen_chars = 0
    unseen_symbols = correct_unseen_symbols = 0
    exact = 0

    per_episode = []
    symbol_errors = Counter()
    wrong_pairs = Counter()

    for item in predictions:
        eid = item["episode_id"]
        truth = labels[eid]
        pred = item["prediction"]

        if len(pred) != len(truth):
            raise ValueError(f"{eid}: prediction/truth length mismatch.")

        known_map = mapping_from_json(item["baseline_mapping"])
        final_map = mapping_from_json(item["mapping"])
        query = item["query_ciphertext"]

        n_correct = sum(a == b for a, b in zip(pred, truth))
        total_chars += len(truth)
        correct_chars += n_correct
        exact += int(pred == truth)

        # The support-known symbols are exactly those appearing in the
        # baseline mapping's support portion. Reconstruct from the episode
        # is handled by the stored known-symbol count and query truth map.
        true_map = true_mapping_from_query(query, truth)

        # Determine which ciphertext symbols were not fixed by support.
        # The baseline mapping contains all query symbols, so the known
        # subset is recovered from the episode metadata in the task output.
        # Store support mappings separately in the prediction below.
        support_map = mapping_from_json(item["support_mapping"])

        for c in set(query):
            if c in support_map:
                continue

            unseen_symbols += 1
            is_correct = final_map[c] == true_map[c]
            correct_unseen_symbols += int(is_correct)

            if not is_correct:
                symbol_errors[true_map[c]] += 1
                wrong_pairs[(true_map[c], final_map[c])] += 1

        for c, p, t in zip(query, pred, truth):
            if c not in support_map:
                unseen_chars += 1
                correct_unseen_chars += int(p == t)

        per_episode.append({
            "episode_id": eid,
            "character_accuracy": n_correct / max(1, len(truth)),
            "exact_plaintext": pred == truth,
        })

    return {
        "episodes": len(predictions),
        "characters": total_chars,
        "character_accuracy": correct_chars / max(1, total_chars),
        "unseen_characters": unseen_chars,
        "unseen_character_accuracy": (
            correct_unseen_chars / max(1, unseen_chars)
        ),
        "unseen_symbols": unseen_symbols,
        "unseen_mapping_accuracy": (
            correct_unseen_symbols / max(1, unseen_symbols)
        ),
        "exact_plaintext_episodes": exact,
        "errors_by_true_plaintext_symbol": {
            repr(k): v for k, v in symbol_errors.most_common()
        },
        "most_common_wrong_mappings": [
            {
                "true_plaintext": repr(a),
                "predicted_plaintext": repr(b),
                "episodes": n,
            }
            for (a, b), n in wrong_pairs.most_common(25)
        ],
        "per_episode": per_episode,
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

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
        default="train",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb31_structural_assignment_results.json",
    )

    args = parser.parse_args()

    if min(args.workers, args.iterations, args.restarts) < 1:
        parser.error("workers, iterations and restarts must be positive")

    print("=" * 78)
    print("FLYCIPHER MB-3.1A — STRUCTURAL BOUNDARY ASSIGNMENT")
    print("=" * 78)

    episodes = mb25.read_jsonl(args.episodes)

    training_texts = [
        row["support_plaintext"]
        for row in episodes
        if row["split"] == "train"
    ]

    if not training_texts:
        raise ValueError("No training support plaintext found.")

    selected = [
        row for row in episodes
        if row["split"] == args.split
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
            mb25.validate_ascii(row[field], field)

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

    print(f"Split:                 {args.split}")
    print(f"Training support sets: {len(training_texts)}")
    print(f"Episodes:              {len(tasks)}")
    print(f"Workers:               {args.workers}")
    print(f"Iterations/restart:    {args.iterations}")
    print(f"Restarts:              {args.restarts}")
    print("Post-assignment refinement: DISABLED")
    print("Query labels during prediction: NOT LOADED")

    # --------------------------------------------------------------
    # Phase 1: prediction. Labels are not opened here.
    # --------------------------------------------------------------
    print("\nPHASE 1 — PREDICTION")
    print("-" * 78)

    predictions = []

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(training_texts,),
    ) as pool:

        futures = {
            pool.submit(predict_one, task): task
            for task in tasks
        }

        for future in as_completed(futures):
            result = future.result()
            task = futures[future]

            # Store the support mapping separately so evaluation can
            # distinguish known from unseen ciphertext symbols.
            support_map = build_known_mapping(
                task["support_ciphertext"],
                task["support_plaintext"],
            )
            result["support_mapping"] = mapping_to_json(support_map)

            predictions.append(result)

            print(
                f"Completed {result['episode_id']} | "
                f"unknown={result['unknown_symbol_count']} | "
                f"matrix={result['candidate_matrix_shape']} | "
                f"baseline={result['baseline_combined_score']:.5f} | "
                f"final={result['final_combined_score']:.5f}"
            )

    predictions.sort(key=lambda x: x["episode_id"])

    print("\nAll predictions completed.")
    print("Only now will query labels be loaded.")

    # --------------------------------------------------------------
    # Phase 2: evaluation. Labels are opened only now.
    # --------------------------------------------------------------
    print("\nPHASE 2 — EVALUATION")
    print("-" * 78)

    label_rows = mb25.read_jsonl(args.labels)
    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    missing = [
        p["episode_id"]
        for p in predictions
        if p["episode_id"] not in labels
    ]
    if missing:
        raise ValueError(f"Missing query labels for: {missing[:10]}")

    metrics = evaluate(predictions, labels)

    output = {
        "model": "FlyCipher MB-3.1A Structural Boundary Assignment",
        "baseline": "Unchanged MB-2.5 optimiser",
        "split": args.split,
        "workers": args.workers,
        "iterations": args.iterations,
        "restarts": args.restarts,
        "seed": args.seed,
        "assignment": "Hungarian maximum-weight assignment",
        "structural_evidence": [
            "support-trained punctuation context",
            "support-trained newline context",
            "sentence boundary plausibility",
            "line-start character-class evidence",
        ],
        "post_assignment_refinement": False,
        "support_mappings_fixed": True,
        "global_bijection_preserved": True,
        "query_labels_loaded_after_prediction": True,
        "episode_level_parallelism": True,
        "nested_parallelism": False,
        "metrics": metrics,
        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("MB-3.1A RESULTS")
    print("=" * 78)
    print(f"Character accuracy:       {metrics['character_accuracy']:.2%}")
    print(
        f"Unseen character accuracy: "
        f"{metrics['unseen_character_accuracy']:.2%}"
    )
    print(
        f"Unseen mapping accuracy:  "
        f"{metrics['unseen_mapping_accuracy']:.2%}"
    )
    print(
        f"Exact plaintext:          "
        f"{metrics['exact_plaintext_episodes']}/{metrics['episodes']}"
    )

    print("\nMost common remaining symbol errors:")
    for symbol, count in list(
        metrics["errors_by_true_plaintext_symbol"].items()
    )[:12]:
        print(f"  {symbol:>8}: {count}")

    print(f"\nResults saved: {args.output}")


if __name__ == "__main__":
    main()
