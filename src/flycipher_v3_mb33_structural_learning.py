#!/usr/bin/env python3
"""
FlyCipher MB-3.3 — Learned Structural Boundary Evidence

- Preserves the MB-2.5 baseline optimiser.
- Learns punctuation/newline context statistics from training support plaintext.
- Adds learned structural evidence to MB-3.0 global assignment.
- Uses Hungarian assignment to preserve global bijection.
- No query-label access until all predictions finish.
- Episode-level multiprocessing; default 4 workers.
- Refinement is disabled by default and can be enabled as an ablation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import flycipher_v3_mb25_punctuation as mb25
import flycipher_v3_mb30_global_assignment as mb30


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

_WORKER_BASE_MODEL = None
_WORKER_MODEL = None


# ============================================================
# LEARNED STRUCTURAL BOUNDARY MODEL
# ============================================================

STRUCTURAL_SYMBOLS = tuple(sorted(set(mb25.PUNCTUATION) | {"\n"}))

STRUCTURAL_CLASSES = (
    "LETTER",
    "DIGIT",
    "SPACE",
    "NEWLINE",
    "PUNCT",
    "CONTROL",
    "OTHER",
)


def structural_class(char):
    """Coarse context class, deliberately distinct from exact symbols."""

    if char == "\n":
        return "NEWLINE"

    if char in (" ", "\t", "\r"):
        return "SPACE"

    if char.isalpha():
        return "LETTER"

    if char.isdigit():
        return "DIGIT"

    if char in mb25.PUNCTUATION:
        return "PUNCT"

    if ord(char) < 32 or ord(char) == 127:
        return "CONTROL"

    return "OTHER"


class StructuralBoundaryModel:
    """
    Learns P(structural symbol | left class, right class).

    The evidence is a log-likelihood ratio against the global
    frequency of that symbol.

    Positive evidence means the symbol is more plausible in
    this context than its overall training frequency suggests.
    """

    def __init__(self, training_texts, alpha=0.5):
        self.alpha = float(alpha)

        self.context_counts = defaultdict(Counter)
        self.context_totals = Counter()
        self.symbol_counts = Counter()
        self.total_structural = 0

        for text in training_texts:
            mb25.validate_ascii(text, "Boundary training text")

            for i, symbol in enumerate(text):
                if symbol not in STRUCTURAL_SYMBOLS:
                    continue

                left = (
                    structural_class(text[i - 1])
                    if i > 0 else "BOS"
                )

                right = (
                    structural_class(text[i + 1])
                    if i + 1 < len(text) else "EOS"
                )

                context = (left, right)

                self.context_counts[context][symbol] += 1
                self.context_totals[context] += 1
                self.symbol_counts[symbol] += 1
                self.total_structural += 1

        if self.total_structural == 0:
            raise ValueError(
                "Training support corpus contains no structural symbols."
            )

        self.vocabulary_size = len(STRUCTURAL_SYMBOLS)

    def global_probability(self, symbol):
        return (
            self.symbol_counts[symbol] + self.alpha
        ) / (
            self.total_structural
            + self.alpha * self.vocabulary_size
        )

    def conditional_probability(self, symbol, context):
        counts = self.context_counts[context]
        total = self.context_totals[context]

        return (
            counts[symbol] + self.alpha
        ) / (
            total + self.alpha * self.vocabulary_size
        )

    def score(self, text):
        """
        Return mean structural log-likelihood ratio.

        Only structural-symbol positions contribute. The final
        division by total text length keeps the score comparable
        across passages with different numbers of boundaries.
        """

        if not text:
            return 0.0

        total = 0.0
        event_count = 0

        for i, symbol in enumerate(text):
            if symbol not in STRUCTURAL_SYMBOLS:
                continue

            left = (
                structural_class(text[i - 1])
                if i > 0 else "BOS"
            )

            right = (
                structural_class(text[i + 1])
                if i + 1 < len(text) else "EOS"
            )

            context = (left, right)

            conditional = self.conditional_probability(
                symbol,
                context,
            )

            global_p = self.global_probability(symbol)

            total += math.log(
                max(conditional, 1e-12)
                / max(global_p, 1e-12)
            )

            event_count += 1

        return total / max(1, len(text))

    def diagnostics(self):
        return {
            "training_structural_events": self.total_structural,
            "training_symbol_counts": {
                repr(k): v
                for k, v in sorted(self.symbol_counts.items())
            },
            "observed_contexts": len(self.context_counts),
            "alpha": self.alpha,
        }


# ============================================================
# COMPOSITE SCORING MODEL
# ============================================================

class MB33ScoringModel:
    """
    Wraps the unchanged MB-2.5 model.

    Composite score:
        MB-2.5 score + boundary_weight * learned boundary score
    """

    def __init__(
        self,
        base_model,
        boundary_model,
        boundary_weight,
    ):
        self.base_model = base_model
        self.boundary_model = boundary_model
        self.boundary_weight = float(boundary_weight)

    def score(self, text):
        base_score, base_parts = self.base_model.score(text)

        boundary_score = self.boundary_model.score(text)

        total = (
            base_score
            + self.boundary_weight * boundary_score
        )

        components = dict(base_parts)

        components.update({
            "mb33_boundary": boundary_score,
            "mb33_boundary_weight": self.boundary_weight,
            "mb33_boundary_contribution": (
                self.boundary_weight * boundary_score
            ),
            "mb33_composite": total,
        })

        return total, components


# ============================================================
# WORKER INITIALISATION
# ============================================================

def initialise_worker(training_texts, boundary_weight, alpha):
    global _WORKER_BASE_MODEL, _WORKER_MODEL

    _WORKER_BASE_MODEL = mb25.StructuralConstraintModel(
        training_texts
    )

    boundary_model = StructuralBoundaryModel(
        training_texts,
        alpha=alpha,
    )

    _WORKER_MODEL = MB33ScoringModel(
        _WORKER_BASE_MODEL,
        boundary_model,
        boundary_weight,
    )


# ============================================================
# EPISODE PREDICTION
# ============================================================

def predict_episode(task):
    if _WORKER_MODEL is None or _WORKER_BASE_MODEL is None:
        raise RuntimeError("Worker models were not initialised.")

    started = time.perf_counter()

    query = task["query_ciphertext"]

    known = mb25.build_known_mapping(
        task["support_ciphertext"],
        task["support_plaintext"],
    )

    # --------------------------------------------------------
    # Step 1: Frozen MB-2.5 optimiser.
    # Its training and optimisation behaviour is unchanged.
    # --------------------------------------------------------

    (
        baseline_mapping,
        baseline_base_score,
        baseline_base_parts,
    ) = mb25.optimise(
        query,
        known,
        _WORKER_BASE_MODEL,
        task["baseline_iterations"],
        task["baseline_restarts"],
        task["seed"],
    )

    baseline_score, baseline_parts = _WORKER_MODEL.score(
        mb30.decode(query, baseline_mapping)
    )

    # --------------------------------------------------------
    # Step 2: MB-3.3 structural candidate evidence + Hungarian.
    # --------------------------------------------------------

    assigned_mapping, assignment_info = (
        mb30.build_global_assignment(
            query,
            known,
            baseline_mapping,
            baseline_score,
            _WORKER_MODEL,
        )
    )

    assigned_score, assigned_parts = _WORKER_MODEL.score(
        mb30.decode(query, assigned_mapping)
    )

    chosen_mapping = dict(baseline_mapping)
    chosen_score = baseline_score
    chosen_parts = baseline_parts
    chosen_method = "mb25_baseline_retained"

    # --------------------------------------------------------
    # Step 3: Optional refinement.
    # Disabled in the primary experiment.
    # --------------------------------------------------------

    refinement_info = {
        "iterations": 0,
        "score_evaluations": 0,
        "accepted_swaps": 0,
        "enabled": task["refine_iterations"] > 0,
    }

    if assigned_score > baseline_score:
        chosen_mapping = dict(assigned_mapping)
        chosen_score = assigned_score
        chosen_parts = assigned_parts
        chosen_method = "mb33_global_assignment"

    if task["refine_iterations"] > 0:
        (
            refined_mapping,
            refined_score,
            refined_parts,
            refinement_info,
        ) = mb30.refine_global_mapping(
            query,
            known,
            chosen_mapping,
            _WORKER_MODEL,
            task["refine_iterations"],
            task["seed"] + 99173,
        )

        refinement_info["enabled"] = True

        if refined_score > chosen_score:
            chosen_mapping = refined_mapping
            chosen_score = refined_score
            chosen_parts = refined_parts
            chosen_method = "mb33_assignment_plus_refinement"

    # --------------------------------------------------------
    # Step 4: Validate global mapping and fixed support.
    # --------------------------------------------------------

    if len(set(chosen_mapping.values())) != len(chosen_mapping):
        raise RuntimeError(
            f"{task['episode_id']}: mapping is not bijective."
        )

    for cipher_symbol, plain_symbol in known.items():
        if chosen_mapping.get(cipher_symbol) != plain_symbol:
            raise RuntimeError(
                f"{task['episode_id']}: support mapping changed."
            )

    return {
        "episode_id": task["episode_id"],

        "query_ciphertext": query,

        "baseline_prediction": mb30.decode(
            query,
            baseline_mapping,
        ),

        "prediction": mb30.decode(
            query,
            chosen_mapping,
        ),

        "baseline_mapping": {
            str(ord(c)): ord(p)
            for c, p in baseline_mapping.items()
        },

        "assignment_mapping": {
            str(ord(c)): ord(p)
            for c, p in assigned_mapping.items()
        },

        "mapping": {
            str(ord(c)): ord(p)
            for c, p in chosen_mapping.items()
        },

        "known_mapping": {
            str(ord(c)): ord(p)
            for c, p in known.items()
        },

        "unseen_mask": [
            c not in known for c in query
        ],

        "baseline_base_score": baseline_base_score,
        "baseline_base_components": baseline_base_parts,

        "baseline_score": baseline_score,
        "assignment_score": assigned_score,
        "score": chosen_score,

        "score_components": chosen_parts,

        "assignment": assignment_info,
        "refinement": refinement_info,

        "chosen_method": chosen_method,

        "bijection_valid": True,
        "support_mappings_fixed": True,

        "runtime_seconds": time.perf_counter() - started,
    }


# ============================================================
# MAIN
# ============================================================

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

    parser.add_argument(
        "--baseline-iterations",
        type=int,
        default=1200,
    )

    parser.add_argument(
        "--baseline-restarts",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--boundary-weight",
        type=float,
        default=0.08,
    )

    parser.add_argument(
        "--boundary-alpha",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--refine-iterations",
        type=int,
        default=0,
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "mb33_structural_learning_results.json",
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

    if args.refine_iterations < 0:
        parser.error("--refine-iterations cannot be negative")

    if args.boundary_weight < 0:
        parser.error("--boundary-weight cannot be negative")

    if args.boundary_alpha <= 0:
        parser.error("--boundary-alpha must be positive")

    episodes = mb25.read_jsonl(args.episodes)

    # Only training support plaintext is used to learn the model.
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
        raise ValueError(
            f"No episodes found for split={args.split}"
        )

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
            "refine_iterations": args.refine_iterations,
            "seed": args.seed + index * 1009,
        })

    print("=" * 76)
    print("FLYCIPHER MB-3.3 — STRUCTURAL BOUNDARY LEARNING")
    print("=" * 76)
    print(f"Split: {args.split}")
    print(f"Episodes: {len(tasks)}")
    print(f"Workers: {args.workers}")
    print(f"Boundary weight: {args.boundary_weight}")
    print(f"Boundary alpha: {args.boundary_alpha}")
    print(f"Refinement iterations: {args.refine_iterations}")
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
        ),
    ) as pool:

        futures = {
            pool.submit(predict_episode, task): task["episode_id"]
            for task in tasks
        }

        for future in as_completed(futures):
            item = future.result()
            predictions.append(item)

            print(
                f"{item['episode_id']} | "
                f"{item['chosen_method']} | "
                f"{item['baseline_score']:.5f} -> "
                f"{item['score']:.5f} | "
                f"boundary="
                f"{item['score_components']['mb33_boundary']:.5f} | "
                f"{item['runtime_seconds']:.1f}s"
            )

    predictions.sort(key=lambda x: x["episode_id"])

    # --------------------------------------------------------
    # Query labels are loaded only after every prediction.
    # --------------------------------------------------------

    print("\nPhase 2: predictions complete.")
    print("Loading query labels for evaluation.")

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
        raise KeyError(
            f"Missing labels for episodes: {missing[:5]}"
        )

    baseline_metrics = mb30.evaluate(
        predictions,
        labels,
        "baseline_prediction",
        "baseline_mapping",
    )

    mb33_metrics = mb30.evaluate(
        predictions,
        labels,
        "prediction",
        "mapping",
    )

    output = {
        "model": "FlyCipher MB-3.3 Structural Boundary Learning",

        "baseline": "Frozen MB-2.5 optimiser",

        "split": args.split,
        "workers": args.workers,

        "baseline_iterations": args.baseline_iterations,
        "baseline_restarts": args.baseline_restarts,

        "boundary_weight": args.boundary_weight,
        "boundary_alpha": args.boundary_alpha,

        "refine_iterations": args.refine_iterations,
        "seed": args.seed,

        "training_source": "Training episode support_plaintext only",

        "support_mappings_fixed": True,
        "global_bijection_preserved": True,

        "query_labels_loaded_after_prediction": True,

        "episode_level_parallelism": True,
        "nested_parallelism": False,

        "structural_method": (
            "Smoothed conditional likelihood-ratio evidence "
            "for punctuation and newline using neighbouring "
            "character classes"
        ),

        "assignment": (
            "MB-3.0 rectangular Hungarian maximum-weight "
            "assignment using MB-3.3 composite score deltas"
        ),

        "refinement": (
            "Disabled in primary experiment"
            if args.refine_iterations == 0
            else "Optional MB-3.0 full-text simulated-annealing swaps"
        ),

        "baseline_metrics": baseline_metrics,
        "mb33_metrics": mb33_metrics,

        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("BENCHMARK SUMMARY")
    print("=" * 76)

    for title, metrics in (
        ("MB-2.5 BASELINE", baseline_metrics),
        ("MB-3.3", mb33_metrics),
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

    print(f"\nSaved results: {args.output}")
    print("=" * 76)


if __name__ == "__main__":
    main()
