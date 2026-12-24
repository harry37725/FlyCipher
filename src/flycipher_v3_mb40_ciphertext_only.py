#!/usr/bin/env python3
"""FlyCipher V3 — MB-4.0 zero-support ciphertext-only cryptanalysis.

Prediction protocol
-------------------
* Target input is the complete ciphertext passage:
      support_ciphertext + query_ciphertext
* No target support plaintext is read by prediction code or passed to workers.
* No target query plaintext is loaded until all predictions have finished.
* The English prior is trained from complete plaintext passages in the separate
  TRAIN split only. This is external training data, not target-episode support.
* Each worker attacks one episode independently; no nested parallelism.

Search arms
-----------
1. Frequency-only seed (diagnostic baseline).
2. Balanced MB-2.5 multi-signal annealing.
3. Character-context-heavy annealing.
4. Lexical-heavy annealing.
5. MB-3.0-inspired unary global assignment followed by balanced annealing.

This is a computational search engine using the frozen MB-2.5 language/role
scorer. It is not yet a claim that FlyWire anatomy itself solves the key.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

for _name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import flycipher_v3_mb25_punctuation as mb25  # frozen scorer / seed helper

try:
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    HAVE_SCIPY = True
except Exception:  # pragma: no cover - fallback is exercised on lean installs
    np = None
    linear_sum_assignment = None
    HAVE_SCIPY = False


PROFILES = {
    "balanced": {
        "word": 0.36, "character": 0.28, "class_role": 0.18,
        "formatting": 0.08, "punctuation_context": 0.10,
    },
    "character_context": {
        "word": 0.10, "character": 0.55, "class_role": 0.20,
        "formatting": 0.05, "punctuation_context": 0.10,
    },
    "lexical": {
        "word": 0.55, "character": 0.30, "class_role": 0.08,
        "formatting": 0.02, "punctuation_context": 0.05,
    },
}

_WORKER_MODEL = None


def read_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def read_labels_for_ids(path: Path, wanted_ids: set[str]) -> Dict[str, str]:
    """Load only requested labels; the caller controls train/evaluation phase."""
    found: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            episode_id = row.get("episode_id")
            if episode_id in wanted_ids:
                if episode_id in found:
                    raise ValueError(f"Duplicate label for {episode_id}")
                found[episode_id] = row["query_plaintext"]
    missing = wanted_ids - set(found)
    if missing:
        raise ValueError(f"Missing labels for {len(missing)} requested episodes: {sorted(missing)[:8]}")
    return found


def decode(ciphertext: str, mapping: Mapping[str, str]) -> str:
    try:
        return "".join(mapping[c] for c in ciphertext)
    except KeyError as exc:
        raise ValueError(f"Incomplete mapping for ciphertext symbol {exc.args[0]!r}") from exc


class WeightedScorer:
    """Expose MB-2.5 features with an alternate normalized objective profile."""
    def __init__(self, base_model, weights: Mapping[str, float]):
        self.base_model = base_model
        self.weights = dict(weights)
        self.char_unigrams = base_model.char_unigrams

    def score(self, text: str):
        _base_total, parts = self.base_model.score(text)
        total = sum(self.weights[name] * parts[name] for name in self.weights)
        return total, parts


def make_frequency_seed(ciphertext: str, model, seed: int) -> Dict[str, str]:
    rng = random.Random(seed)
    mapping, _unknown = mb25.initial_mapping(ciphertext, {}, model, rng)
    return mapping


def anneal_from_mapping(
    ciphertext: str,
    start_mapping: Mapping[str, str],
    scorer,
    iterations: int,
    seed: int,
) -> Tuple[Dict[str, str], float, dict]:
    """Anneal swaps over observed cipher symbols, preserving injectivity."""
    rng = random.Random(seed)
    symbols = sorted(set(ciphertext), key=ord)
    if set(start_mapping) != set(symbols):
        raise ValueError("Starting mapping must cover exactly the observed ciphertext alphabet")
    if len(set(start_mapping.values())) != len(start_mapping):
        raise ValueError("Starting mapping is not injective")

    mapping = dict(start_mapping)
    decoded = decode(ciphertext, mapping)
    current_score, current_parts = scorer.score(decoded)
    best_mapping = dict(mapping)
    best_score = current_score
    best_parts = dict(current_parts)

    if len(symbols) < 2:
        return best_mapping, best_score, best_parts

    start_temp = 0.035
    end_temp = 0.0005
    for step in range(iterations):
        frac = step / max(1, iterations - 1)
        temperature = start_temp * (end_temp / start_temp) ** frac
        a, b = rng.sample(symbols, 2)
        pa, pb = mapping[a], mapping[b]
        mapping[a], mapping[b] = pb, pa

        candidate = decode(ciphertext, mapping)
        candidate_score, candidate_parts = scorer.score(candidate)
        delta = candidate_score - current_score
        accept = delta >= 0 or rng.random() < math.exp(
            max(-700.0, delta / max(temperature, 1e-12))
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


def unary_global_assignment(ciphertext: str, seed_mapping: Mapping[str, str], scorer):
    """MB-3.0-inspired unary assignment over all observed cipher symbols."""
    if not HAVE_SCIPY:
        return None, {"available": False, "reason": "SciPy not installed"}

    symbols = sorted(set(ciphertext), key=ord)
    alphabet = list(mb25.ALPHABET)
    base_decoded = decode(ciphertext, seed_mapping)
    base_score, _ = scorer.score(base_decoded)
    positions = {c: [] for c in symbols}
    for i, c in enumerate(ciphertext):
        positions[c].append(i)

    matrix = np.empty((len(symbols), len(alphabet)), dtype=np.float64)
    for row_idx, cipher_symbol in enumerate(symbols):
        pos = positions[cipher_symbol]
        for col_idx, plain_symbol in enumerate(alphabet):
            candidate = list(base_decoded)
            for p in pos:
                candidate[p] = plain_symbol
            score, _ = scorer.score("".join(candidate))
            matrix[row_idx, col_idx] = score - base_score

    row_idx, col_idx = linear_sum_assignment(-matrix)
    mapping = {
        symbols[r]: alphabet[c]
        for r, c in zip(row_idx.tolist(), col_idx.tolist())
    }
    valid = len(mapping) == len(symbols) and len(set(mapping.values())) == len(symbols)
    if not valid:
        raise RuntimeError("Global assignment failed injectivity check")
    assigned_score, _ = scorer.score(decode(ciphertext, mapping))
    return mapping, {
        "available": True,
        "symbols_assigned": len(mapping),
        "seed_score": base_score,
        "assignment_score": assigned_score,
        "assignment_delta": assigned_score - base_score,
        "bijection_valid": True,
    }


def initialise_worker(training_texts: Sequence[str]):
    global _WORKER_MODEL
    _WORKER_MODEL = mb25.StructuralConstraintModel(training_texts, alpha=0.15)


def predict_episode(task: dict) -> dict:
    """Workers receive ciphertext and episode metadata only."""
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker language model was not initialized")

    started = time.perf_counter()
    ciphertext = task["ciphertext"]
    if not ciphertext:
        raise ValueError(f"{task['episode_id']}: empty ciphertext")
    mb25.validate_ascii(ciphertext, "Target ciphertext")

    # Frequency-only diagnostic candidate.
    frequency_seed = make_frequency_seed(
        ciphertext, _WORKER_MODEL, task["seed"] + 11
    )
    frequency_plain = decode(ciphertext, frequency_seed)
    frequency_score, frequency_parts = _WORKER_MODEL.score(frequency_plain)

    candidates = [{
        "method": "frequency_only",
        "mapping": frequency_seed,
        "canonical_score": frequency_score,
        "score_parts": frequency_parts,
        "objective_score": frequency_score,
    }]
    arm_summaries = {}
    arm_winners = {}

    # Three independent objective profiles. Each restart gets a deterministic seed.
    for arm_index, (arm_name, weights) in enumerate(PROFILES.items()):
        scorer = WeightedScorer(_WORKER_MODEL, weights)
        arm_best = None
        scores = []
        for restart in range(task["restarts"]):
            seed = task["seed"] + 100_003 * (arm_index + 1) + 7_919 * restart
            start = make_frequency_seed(ciphertext, _WORKER_MODEL, seed)
            mapping, objective_score, _parts = anneal_from_mapping(
                ciphertext, start, scorer, task["iterations"], seed + 31
            )
            plaintext = decode(ciphertext, mapping)
            canonical_score, canonical_parts = _WORKER_MODEL.score(plaintext)
            scores.append(canonical_score)
            candidate = {
                "method": f"{arm_name}_anneal",
                "mapping": mapping,
                "canonical_score": canonical_score,
                "score_parts": canonical_parts,
                "objective_score": objective_score,
            }
            candidates.append(candidate)
            if arm_best is None or objective_score > arm_best["objective_score"]:
                arm_best = candidate

        arm_summaries[arm_name] = {
            "restarts": task["restarts"],
            "best_objective_score": arm_best["objective_score"] if arm_best else None,
            "best_canonical_score": arm_best["canonical_score"] if arm_best else None,
            "mean_canonical_score": sum(scores) / len(scores) if scores else None,
        }
        if arm_best is not None:
            arm_winners[arm_name] = arm_best

    # Assignment starts from the same corpus-frequency prior, then anneals.
    balanced_scorer = WeightedScorer(_WORKER_MODEL, PROFILES["balanced"])
    assignment_mapping, assignment_info = unary_global_assignment(
        ciphertext, frequency_seed, balanced_scorer
    )
    if assignment_mapping is not None:
        assignment_best = None
        for restart in range(task["assignment_restarts"]):
            seed = task["seed"] + 700_001 + 7_919 * restart
            mapping, objective_score, _parts = anneal_from_mapping(
                ciphertext, assignment_mapping, balanced_scorer,
                task["iterations"], seed,
            )
            plaintext = decode(ciphertext, mapping)
            canonical_score, canonical_parts = _WORKER_MODEL.score(plaintext)
            candidate = {
                "method": "global_assignment_balanced_anneal",
                "mapping": mapping,
                "canonical_score": canonical_score,
                "score_parts": canonical_parts,
                "objective_score": objective_score,
            }
            candidates.append(candidate)
            if assignment_best is None or objective_score > assignment_best["objective_score"]:
                assignment_best = candidate
        if assignment_best is not None:
            arm_winners["global_assignment"] = assignment_best

    # Select across all arms using one fixed, predeclared MB-2.5 canonical score.
    winner = max(candidates, key=lambda item: item["canonical_score"])
    mapping = winner["mapping"]
    prediction = decode(ciphertext, mapping)

    variant_candidates = {"frequency_only": candidates[0], **arm_winners}
    variants = {}
    for variant_name, candidate in variant_candidates.items():
        variants[variant_name] = {
            "prediction": decode(ciphertext, candidate["mapping"]),
            "mapping": {str(ord(k)): ord(v) for k, v in candidate["mapping"].items()},
            "canonical_score": candidate["canonical_score"],
            "method": candidate["method"],
        }

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "ciphertext": ciphertext,
        "prediction": prediction,
        "mapping": {str(ord(k)): ord(v) for k, v in mapping.items()},
        "variants": variants,
        "method": winner["method"],
        "canonical_score": winner["canonical_score"],
        "score_components": winner["score_parts"],
        "candidate_count": len(candidates),
        "candidate_scores": [
            {"method": c["method"], "canonical_score": c["canonical_score"]}
            for c in candidates
        ],
        "arm_summaries": arm_summaries,
        "global_assignment": assignment_info,
        "observed_cipher_symbols": len(set(ciphertext)),
        "bijection_valid": (
            len(mapping) == len(set(mapping.values()))
            and set(mapping) == set(ciphertext)
        ),
        "runtime_seconds": time.perf_counter() - started,
    }


def evaluate_predictions(
    predictions: Sequence[dict],
    eval_support_plaintext: Mapping[str, str],
    eval_query_plaintext: Mapping[str, str],
) -> dict:
    totals = {}

    def ensure(name):
        if name not in totals:
            totals[name] = {
                "correct_chars": 0, "total_chars": 0,
                "correct_symbols": 0, "total_symbols": 0,
                "exact_text": 0, "exact_key": 0, "episodes": 0,
                "per_episode": [],
            }
        return totals[name]

    for item in predictions:
        eid = item["episode_id"]
        truth = eval_support_plaintext[eid] + eval_query_plaintext[eid]
        ciphertext = item["ciphertext"]
        if len(truth) != len(ciphertext):
            raise ValueError(f"{eid}: full-text length mismatch")

        true_mapping = {}
        for c, p in zip(ciphertext, truth):
            if c in true_mapping and true_mapping[c] != p:
                raise ValueError(f"{eid}: target truth is not a monoalphabetic mapping")
            true_mapping[c] = p

        variants = {"selected": {"prediction": item["prediction"], "mapping": item["mapping"]}}
        variants.update(item.get("variants", {}))
        for variant_name, candidate in variants.items():
            prediction = candidate["prediction"]
            if len(prediction) != len(ciphertext):
                raise ValueError(f"{eid}/{variant_name}: prediction length mismatch")
            char_correct = sum(a == b for a, b in zip(prediction, truth))
            pred_mapping = {chr(int(k)): chr(v) for k, v in candidate["mapping"].items()}
            symbol_correct = sum(pred_mapping.get(c) == p for c, p in true_mapping.items())
            symbol_total = len(true_mapping)
            is_exact_text = prediction == truth
            is_exact_key = symbol_correct == symbol_total

            acc = ensure(variant_name)
            acc["correct_chars"] += char_correct
            acc["total_chars"] += len(truth)
            acc["correct_symbols"] += symbol_correct
            acc["total_symbols"] += symbol_total
            acc["exact_text"] += int(is_exact_text)
            acc["exact_key"] += int(is_exact_key)
            acc["episodes"] += 1
            acc["per_episode"].append({
                "episode_id": eid,
                "character_accuracy": char_correct / max(1, len(truth)),
                "mapping_accuracy": symbol_correct / max(1, symbol_total),
                "exact_plaintext": is_exact_text,
                "exact_observed_key": is_exact_key,
            })

    summary = {}
    for name, acc in totals.items():
        summary[name] = {
            "episodes": acc["episodes"],
            "micro_character_accuracy": acc["correct_chars"] / max(1, acc["total_chars"]),
            "observed_mapping_accuracy": acc["correct_symbols"] / max(1, acc["total_symbols"]),
            "exact_plaintext_episodes": acc["exact_text"],
            "exact_observed_key_episodes": acc["exact_key"],
            "total_characters": acc["total_chars"],
            "total_observed_cipher_symbols": acc["total_symbols"],
            "per_episode": acc["per_episode"],
        }

    selected = summary["selected"]
    selected["mean_runtime_seconds"] = sum(
        row["runtime_seconds"] for row in predictions
    ) / max(1, len(predictions))
    selected["variants"] = {k: v for k, v in summary.items() if k != "selected"}
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    parser.add_argument("--split", choices=("validation", "test", "benchmark"), default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=1600)
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--assignment-restarts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if min(args.workers, args.iterations, args.restarts, args.assignment_restarts) < 1:
        parser.error("workers, iterations and restart counts must be positive")

    episodes_path = args.episodes.expanduser().resolve()
    labels_path = args.labels.expanduser().resolve()
    raw_rows = read_jsonl(episodes_path)

    # Keep full records only for TRAIN. Target-side records are reduced to
    # ciphertext and metadata, excluding support_plaintext from prediction state.
    train_rows = [row for row in raw_rows if row["split"] == "train"]
    eval_rows = [
        {
            "episode_id": row["episode_id"],
            "split": row["split"],
            "source_file": row.get("source_file"),
            "support_ciphertext": row["support_ciphertext"],
            "query_ciphertext": row["query_ciphertext"],
        }
        for row in raw_rows if row["split"] == args.split
    ]
    del raw_rows
    if not train_rows or not eval_rows:
        raise RuntimeError("Training or selected evaluation split is empty")
    if args.limit:
        eval_rows = eval_rows[:args.limit]

    # Prevent source-document leakage: a file used for training cannot also
    # contribute any plaintext to the target split.
    eval_sources = {row.get("source_file") for row in eval_rows if row.get("source_file")}
    train_sources = {row.get("source_file") for row in train_rows if row.get("source_file")}
    overlapping_sources = eval_sources & train_sources
    if overlapping_sources:
        train_rows = [row for row in train_rows if row.get("source_file") not in overlapping_sources]
        print(
            f"Source-overlap guard: excluded {len(overlapping_sources)} TRAIN source file(s) "
            f"that also appear in {args.split}."
        )
    if not train_rows:
        raise RuntimeError("No source-disjoint TRAIN passages remain after leakage guard")

    train_ids = {row["episode_id"] for row in train_rows}
    eval_ids = {row["episode_id"] for row in eval_rows}
    if train_ids & eval_ids:
        raise RuntimeError("Training and target episode IDs overlap")

    print("=" * 92)
    print("FLYCIPHER V3 — MB-4.0 ZERO-SUPPORT CIPHERTEXT-ONLY CRYPTANALYSIS")
    print("=" * 92)
    print(f"Target split: {args.split} | episodes: {len(eval_rows)} | workers: {args.workers}")
    print(f"Search: {args.iterations} iterations × {args.restarts} restarts × 3 profiles")
    print(f"Global assignment refinement restarts: {args.assignment_restarts}")
    print("Target input: complete ciphertext passage")
    print("Target support plaintext used: NO")
    print("Target query plaintext loaded before prediction: NO")
    print("External prior: complete source-disjoint TRAIN passages only")
    print(f"Source files: train={len({r.get('source_file') for r in train_rows})} | target={len(eval_sources)} | overlap after guard=0")
    print("Parallelism: episode-level; nested parallelism disabled")

    # Read only TRAIN labels to construct an independent plaintext language corpus.
    train_query_labels = read_labels_for_ids(labels_path, train_ids)
    training_texts: List[str] = []
    training_characters = 0
    for row in train_rows:
        eid = row["episode_id"]
        support_plain = row["support_plaintext"]  # TRAIN split only
        query_plain = train_query_labels[eid]
        ciphertext = row["support_ciphertext"] + row["query_ciphertext"]
        plaintext = support_plain + query_plain
        mb25.validate_ascii(plaintext, f"TRAIN plaintext {eid}")
        if len(ciphertext) != len(plaintext):
            raise ValueError(f"TRAIN episode {eid}: ciphertext/plaintext length mismatch")
        training_texts.append(plaintext)
        training_characters += len(plaintext)
    if not training_texts or not training_characters:
        raise RuntimeError("No usable external training corpus")

    # Prediction tasks contain exactly ciphertext + non-sensitive episode metadata.
    tasks = []
    for row in eval_rows:
        ciphertext = row["support_ciphertext"] + row["query_ciphertext"]
        mb25.validate_ascii(ciphertext, f"Target ciphertext {row['episode_id']}")
        tasks.append({
            "episode_id": row["episode_id"],
            "split": row["split"],
            "ciphertext": ciphertext,
            "iterations": args.iterations,
            "restarts": args.restarts,
            "assignment_restarts": args.assignment_restarts,
            "seed": args.seed + len(tasks) * 104729,
        })

    print(f"Training corpus: {len(training_texts)} passages, {training_characters:,} plaintext characters")
    print("\nPHASE 1 — CIPHERTEXT-ONLY PREDICTION (target labels closed)")
    predictions = []
    started = time.perf_counter()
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
            preview = result["prediction"][:92].replace("\n", "\\n")
            print(
                f"{result['episode_id']} | symbols={result['observed_cipher_symbols']:3d} | "
                f"method={result['method']:<37} | "
                f"score={result['canonical_score']:.4f} | {preview}"
            )
    predictions.sort(key=lambda x: x["episode_id"])
    prediction_seconds = time.perf_counter() - started

    print("\nAll target predictions are complete. Only now opening target labels.")
    # Re-open the episode file and touch target support plaintext only in evaluation.
    eval_rows_after_prediction = {
        row["episode_id"]: row
        for row in read_jsonl(episodes_path)
        if row["episode_id"] in eval_ids
    }
    eval_query_labels = read_labels_for_ids(labels_path, eval_ids)
    eval_support_plain = {
        eid: row["support_plaintext"]
        for eid, row in eval_rows_after_prediction.items()
    }
    metrics = evaluate_predictions(predictions, eval_support_plain, eval_query_labels)

    output_path = args.output or (DATA / f"mb40_ciphertext_only_{args.split}.json")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "model": "FlyCipher MB-4.0 Zero-Support Ciphertext-Only",
        "split": args.split,
        "target_plaintext_support_characters": 0,
        "target_plaintext_support_used_for_prediction": False,
        "target_query_labels_loaded_after_prediction": True,
        "training_source": "complete plaintext passages from disjoint TRAIN split",
        "training_passages": len(training_texts),
        "training_characters": training_characters,
        "training_source_files": len({r.get("source_file") for r in train_rows}),
        "excluded_overlapping_training_source_files": len(overlapping_sources),
        "workers": args.workers,
        "iterations_per_restart": args.iterations,
        "restarts_per_profile": args.restarts,
        "assignment_restarts": args.assignment_restarts,
        "profiles": PROFILES,
        "global_assignment_available": HAVE_SCIPY,
        "prediction_runtime_seconds": prediction_seconds,
        "metrics": metrics,
        "predictions": predictions,
    }
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=True), encoding="utf-8")

    print("\n" + "=" * 92)
    print("MB-4.0 RESULTS")
    print("=" * 92)
    print(f"Episodes:                    {metrics['episodes']}")
    print(f"Character accuracy:          {metrics['micro_character_accuracy']:.3%}")
    print(f"Observed mapping accuracy:   {metrics['observed_mapping_accuracy']:.3%}")
    print(f"Exact plaintext recoveries:  {metrics['exact_plaintext_episodes']}/{metrics['episodes']}")
    print(f"Exact observed keys:         {metrics['exact_observed_key_episodes']}/{metrics['episodes']}")
    print(f"Prediction runtime:          {prediction_seconds:.1f}s")
    print(f"Mean episode runtime:        {metrics['mean_runtime_seconds']:.1f}s")
    print("\nVARIANT COMPARISON")
    print(f"{'Variant':<22} {'Character':>11} {'Mapping':>11} {'Exact':>10}")
    for name, result in metrics["variants"].items():
        print(
            f"{name:<22} {result['micro_character_accuracy']:>10.3%} "
            f"{result['observed_mapping_accuracy']:>10.3%} "
            f"{result['exact_plaintext_episodes']:>4}/{result['episodes']:<5}"
        )
    print(f"Results saved:               {output_path}")


if __name__ == "__main__":
    main()
