#!/usr/bin/env python3
"""FlyCipher V3 — MB-4.1 zero-support open-alphabet cryptanalysis.

MB-4.1 follows the MB-4.0 result: character-context scoring was the strongest
arm, while MB-3-style unary assignment performed catastrophically.

Changes from MB-4.0
-------------------
1. Removes unary global assignment from the prediction path.
2. Keeps the MB-4.0 character-context search as a fixed-active-set control.
3. Adds OPEN-ALPHABET annealing. The key is represented as a full 128-symbol
   permutation; swaps may involve an observed cipher symbol and an unobserved
   cipher symbol. This lets an observed symbol adopt a plaintext character that
   was not in the initial frequency seed's active plaintext set.
4. Adds a more character-dominant open-alphabet objective.
5. Selects the final candidate using the predeclared character-context score,
   not the old MB-2.5 canonical score. All arms are still reported separately.
6. Uses source-disjoint TRAIN plaintext as the language prior. No target-episode
   plaintext is passed to prediction workers or loaded before predictions end.

The search is heuristic. Exact recovery is an empirical objective, not a
mathematical guarantee for every ciphertext-only finite passage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Mapping, Sequence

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

import flycipher_v3_mb25_punctuation as mb25

ALPHABET = tuple(chr(i) for i in range(128))

PROFILES = {
    "character_context": {
        "word": 0.10, "character": 0.55, "class_role": 0.20,
        "formatting": 0.05, "punctuation_context": 0.10,
    },
    "character_dominant": {
        "word": 0.05, "character": 0.72, "class_role": 0.18,
        "formatting": 0.025, "punctuation_context": 0.025,
    },
}

_WORKER_MODEL = None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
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
    found: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            eid = row.get("episode_id")
            if eid in wanted_ids:
                if eid in found:
                    raise ValueError(f"Duplicate label for {eid} at {path}:{line_no}")
                found[eid] = row["query_plaintext"]
    missing = wanted_ids - set(found)
    if missing:
        raise ValueError(f"Missing labels for {len(missing)} requested episodes: {sorted(missing)[:8]}")
    return found


def decode(ciphertext: str, mapping: Mapping[str, str]) -> str:
    try:
        return "".join(mapping[c] for c in ciphertext)
    except KeyError as exc:
        raise ValueError(f"Incomplete mapping for {exc.args[0]!r}") from exc


class WeightedScorer:
    def __init__(self, base_model, weights: Mapping[str, float]):
        self.base_model = base_model
        self.weights = dict(weights)

    def score(self, text: str):
        _total, parts = self.base_model.score(text)
        total = sum(self.weights[name] * parts[name] for name in self.weights)
        return total, parts


def make_frequency_seed(ciphertext: str, model, seed: int) -> Dict[str, str]:
    rng = random.Random(seed)
    mapping, _unknown = mb25.initial_mapping(ciphertext, {}, model, rng)
    return mapping


def make_full_key(ciphertext: str, model, seed: int) -> Dict[str, str]:
    """Complete an observed-symbol frequency seed to a 128-to-128 permutation."""
    rng = random.Random(seed)
    observed = set(ciphertext)
    mapping = make_frequency_seed(ciphertext, model, seed + 17)
    remaining_cipher = [c for c in ALPHABET if c not in observed]
    remaining_plain = [p for p in ALPHABET if p not in set(mapping.values())]
    if len(remaining_cipher) != len(remaining_plain):
        raise RuntimeError("Cannot complete full substitution permutation")
    rng.shuffle(remaining_cipher)
    rng.shuffle(remaining_plain)
    mapping.update(zip(remaining_cipher, remaining_plain))
    if len(mapping) != 128 or len(set(mapping.values())) != 128:
        raise RuntimeError("Full key is not a permutation of ASCII 0..127")
    return mapping


def anneal(
    ciphertext: str,
    model,
    weights: Mapping[str, float],
    iterations: int,
    seed: int,
    allow_open_alphabet: bool,
) -> dict:
    """Swap-anneal either the observed mappings or the full 128-symbol key."""
    rng = random.Random(seed)
    observed = sorted(set(ciphertext), key=ord)
    dormant = [c for c in ALPHABET if c not in set(observed)]
    if len(observed) < 2:
        raise ValueError("Ciphertext must contain at least two distinct symbols")

    if allow_open_alphabet:
        mapping = make_full_key(ciphertext, model, seed)
    else:
        mapping = make_frequency_seed(ciphertext, model, seed)

    scorer = WeightedScorer(model, weights)
    decoded = decode(ciphertext, mapping)
    current_score, current_parts = scorer.score(decoded)
    best_score = current_score
    best_mapping = dict(mapping)
    best_parts = dict(current_parts)

    start_temp, end_temp = 0.035, 0.00035
    for step in range(iterations):
        fraction = step / max(1, iterations - 1)
        temperature = start_temp * (end_temp / start_temp) ** fraction

        if allow_open_alphabet and dormant and rng.random() < 0.40:
            a = rng.choice(observed)
            b = rng.choice(dormant)
        else:
            a, b = rng.sample(observed, 2)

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

    plaintext = decode(ciphertext, best_mapping)
    context_scorer = WeightedScorer(model, PROFILES["character_context"])
    context_score, context_parts = context_scorer.score(plaintext)
    return {
        "mapping": best_mapping,
        "prediction": plaintext,
        "optimisation_score": best_score,
        "optimisation_parts": best_parts,
        "character_context_score": context_score,
        "character_context_parts": context_parts,
        "open_alphabet": allow_open_alphabet,
        "full_key_bijection": (
            len(best_mapping) == 128 and len(set(best_mapping.values())) == 128
        ) if allow_open_alphabet else None,
    }


def initialise_worker(training_texts: Sequence[str]):
    global _WORKER_MODEL
    _WORKER_MODEL = mb25.StructuralConstraintModel(training_texts, alpha=0.15)


def serialise_mapping(mapping: Mapping[str, str]) -> dict:
    return {str(ord(k)): ord(v) for k, v in mapping.items()}


def predict_episode(task: dict) -> dict:
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker language model was not initialized")
    started = time.perf_counter()
    ciphertext = task["ciphertext"]
    mb25.validate_ascii(ciphertext, "Target ciphertext")
    observed = set(ciphertext)

    frequency_mapping = make_frequency_seed(
        ciphertext, _WORKER_MODEL, task["seed"] + 3
    )
    frequency_prediction = decode(ciphertext, frequency_mapping)
    context_scorer = WeightedScorer(_WORKER_MODEL, PROFILES["character_context"])
    frequency_context_score, _ = context_scorer.score(frequency_prediction)

    variants = {
        "frequency_only": {
            "prediction": frequency_prediction,
            "mapping": serialise_mapping(frequency_mapping),
            "character_context_score": frequency_context_score,
            "method": "frequency_seed",
        }
    }
    candidates = []
    arm_summaries = {}

    # Matched-budget fixed-active and open-alphabet arms under character_context.
    arms = [
        ("fixed_char_context", PROFILES["character_context"], False),
        ("open_char_context", PROFILES["character_context"], True),
        ("open_character_dominant", PROFILES["character_dominant"], True),
    ]
    for arm_index, (arm_name, weights, open_alphabet) in enumerate(arms):
        best = None
        restart_scores = []
        for restart in range(task["restarts"]):
            seed = task["seed"] + (arm_index + 1) * 200_003 + restart * 15_485_863
            result = anneal(
                ciphertext, _WORKER_MODEL, weights,
                task["iterations"], seed, open_alphabet,
            )
            restart_scores.append(result["character_context_score"])
            result["method"] = arm_name
            if best is None or result["character_context_score"] > best["character_context_score"]:
                best = result
            candidates.append(result)
        assert best is not None
        variants[arm_name] = {
            "prediction": best["prediction"],
            "mapping": serialise_mapping({k: v for k, v in best["mapping"].items() if k in observed}),
            "character_context_score": best["character_context_score"],
            "optimisation_score": best["optimisation_score"],
            "method": arm_name,
            "open_alphabet": open_alphabet,
            "full_key_bijection": best["full_key_bijection"],
        }
        arm_summaries[arm_name] = {
            "restarts": task["restarts"],
            "best_character_context_score": best["character_context_score"],
            "mean_character_context_score": sum(restart_scores) / len(restart_scores),
            "best_optimisation_score": best["optimisation_score"],
        }

    # Predeclared selection rule: compare every candidate by the same
    # character_context objective. Do not select via MB-2.5's old canonical
    # word-heavy score, which selected a 30.5% decoder in MB-4.0.
    winner = max(candidates, key=lambda item: item["character_context_score"])
    variants["selected_by_character_context"] = {
        "prediction": winner["prediction"],
        "mapping": serialise_mapping({k: v for k, v in winner["mapping"].items() if k in observed}),
        "character_context_score": winner["character_context_score"],
        "optimisation_score": winner["optimisation_score"],
        "method": winner["method"],
        "open_alphabet": winner["open_alphabet"],
        "full_key_bijection": winner["full_key_bijection"],
    }
    selected_mapping = {chr(int(k)): chr(v) for k, v in variants["selected_by_character_context"]["mapping"].items()}
    selected_prediction = variants["selected_by_character_context"]["prediction"]

    if set(selected_mapping) != observed or len(set(selected_mapping.values())) != len(selected_mapping):
        raise RuntimeError(f"{task['episode_id']}: selected observed mapping is not injective/complete")

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "ciphertext": ciphertext,
        "prediction": selected_prediction,
        "mapping": variants["selected_by_character_context"]["mapping"],
        "method": winner["method"],
        "character_context_score": winner["character_context_score"],
        "candidate_count": len(candidates) + 1,
        "observed_cipher_symbols": len(observed),
        "observed_mapping_injective": True,
        "variants": variants,
        "arm_summaries": arm_summaries,
        "runtime_seconds": time.perf_counter() - started,
    }


def evaluate_predictions(predictions, support_truth: Mapping[str, str], query_truth: Mapping[str, str]) -> dict:
    totals = {}

    def slot(name):
        return totals.setdefault(name, {
            "correct_chars": 0, "total_chars": 0,
            "correct_symbols": 0, "total_symbols": 0,
            "exact_text": 0, "exact_key": 0, "episodes": 0,
            "per_episode": [],
        })

    for item in predictions:
        eid = item["episode_id"]
        truth = support_truth[eid] + query_truth[eid]
        ciphertext = item["ciphertext"]
        if len(truth) != len(ciphertext):
            raise ValueError(f"{eid}: full-text length mismatch")
        true_mapping = {}
        for c, p in zip(ciphertext, truth):
            if c in true_mapping and true_mapping[c] != p:
                raise ValueError(f"{eid}: target is not a monoalphabetic substitution")
            true_mapping[c] = p

        variants = {"selected": {"prediction": item["prediction"], "mapping": item["mapping"]}}
        variants.update(item["variants"])
        for name, candidate in variants.items():
            pred = candidate["prediction"]
            pred_mapping = {chr(int(k)): chr(v) for k, v in candidate["mapping"].items()}
            char_correct = sum(a == b for a, b in zip(pred, truth))
            symbol_correct = sum(pred_mapping.get(c) == p for c, p in true_mapping.items())
            symbol_total = len(true_mapping)
            exact_text = pred == truth
            exact_key = symbol_correct == symbol_total
            acc = slot(name)
            acc["correct_chars"] += char_correct
            acc["total_chars"] += len(truth)
            acc["correct_symbols"] += symbol_correct
            acc["total_symbols"] += symbol_total
            acc["exact_text"] += int(exact_text)
            acc["exact_key"] += int(exact_key)
            acc["episodes"] += 1
            acc["per_episode"].append({
                "episode_id": eid,
                "character_accuracy": char_correct / max(1, len(truth)),
                "mapping_accuracy": symbol_correct / max(1, symbol_total),
                "exact_plaintext": exact_text,
                "exact_observed_key": exact_key,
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
    selected["mean_episode_runtime_seconds"] = sum(x["runtime_seconds"] for x in predictions) / max(1, len(predictions))
    selected["variants"] = {k: v for k, v in summary.items() if k != "selected"}
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    parser.add_argument("--split", choices=("validation", "test", "benchmark"), default="validation")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=1600)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if min(args.workers, args.iterations, args.restarts) < 1:
        parser.error("workers, iterations and restarts must be positive")

    episodes_path = args.episodes.expanduser().resolve()
    labels_path = args.labels.expanduser().resolve()
    rows = read_jsonl(episodes_path)
    train_rows = [r for r in rows if r["split"] == "train"]
    target_rows = [
        {
            "episode_id": r["episode_id"], "split": r["split"],
            "source_file": r.get("source_file"),
            "support_ciphertext": r["support_ciphertext"],
            "query_ciphertext": r["query_ciphertext"],
        }
        for r in rows if r["split"] == args.split
    ]
    del rows
    if not train_rows or not target_rows:
        raise RuntimeError("Training or target split is empty")
    if args.limit:
        target_rows = target_rows[:args.limit]

    target_sources = {r.get("source_file") for r in target_rows if r.get("source_file")}
    train_sources = {r.get("source_file") for r in train_rows if r.get("source_file")}
    overlap = target_sources & train_sources
    if overlap:
        train_rows = [r for r in train_rows if r.get("source_file") not in overlap]
    if not train_rows:
        raise RuntimeError("No source-disjoint TRAIN passages remain")

    train_ids = {r["episode_id"] for r in train_rows}
    target_ids = {r["episode_id"] for r in target_rows}
    if train_ids & target_ids:
        raise RuntimeError("TRAIN and target episode IDs overlap")

    print("=" * 92)
    print("FLYCIPHER V3 — MB-4.1 OPEN-ALPHABET CIPHERTEXT-ONLY SEARCH")
    print("=" * 92)
    print(f"Target split: {args.split} | episodes: {len(target_rows)} | workers: {args.workers}")
    print(f"Iterations/restart: {args.iterations} | restarts/profile: {args.restarts} | profiles: {len(PROFILES)}")
    print("Target plaintext support used: NO")
    print("Target query labels loaded before prediction: NO")
    print("Training prior: source-disjoint TRAIN plaintext only")
    print("Search arms: fixed active alphabet; open alphabet; open character-dominant")
    print("Open-alphabet move: swap observed cipher symbol with an unobserved cipher symbol")
    print("Selection: highest common character-context objective (not MB-2.5 canonical score)")
    print(f"Source files: train={len({r.get('source_file') for r in train_rows})} | target={len(target_sources)} | excluded overlaps={len(overlap)}")

    train_query = read_labels_for_ids(labels_path, train_ids)
    training_texts = []
    training_chars = 0
    for row in train_rows:
        plain = row["support_plaintext"] + train_query[row["episode_id"]]
        cipher = row["support_ciphertext"] + row["query_ciphertext"]
        mb25.validate_ascii(plain, f"TRAIN plaintext {row['episode_id']}")
        if len(cipher) != len(plain):
            raise ValueError(f"TRAIN length mismatch: {row['episode_id']}")
        training_texts.append(plain)
        training_chars += len(plain)

    tasks = []
    for row in target_rows:
        cipher = row["support_ciphertext"] + row["query_ciphertext"]
        mb25.validate_ascii(cipher, f"Target ciphertext {row['episode_id']}")
        tasks.append({
            "episode_id": row["episode_id"], "split": row["split"],
            "ciphertext": cipher, "iterations": args.iterations,
            "restarts": args.restarts,
            "seed": args.seed + len(tasks) * 104729,
        })

    print(f"Training prior: {len(training_texts)} passages, {training_chars:,} characters")
    print("\nPHASE 1 — PREDICTION (target labels closed)")
    predictions = []
    prediction_start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(training_texts,),
    ) as pool:
        futures = {pool.submit(predict_episode, task): task["episode_id"] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            predictions.append(result)
            preview = result["prediction"][:80].replace("\n", "\\n")
            print(
                f"{result['episode_id']} | symbols={result['observed_cipher_symbols']:3d} | "
                f"winner={result['method']:<25} | score={result['character_context_score']:.4f} | {preview}"
            )
    predictions.sort(key=lambda x: x["episode_id"])
    prediction_seconds = time.perf_counter() - prediction_start

    print("\nPredictions complete. Loading target labels for evaluation only.")
    target_full_rows = {r["episode_id"]: r for r in read_jsonl(episodes_path) if r["episode_id"] in target_ids}
    target_query = read_labels_for_ids(labels_path, target_ids)
    target_support = {eid: row["support_plaintext"] for eid, row in target_full_rows.items()}
    metrics = evaluate_predictions(predictions, target_support, target_query)

    output_path = args.output or DATA / f"mb41_open_alphabet_{args.split}.json"
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "model": "FlyCipher MB-4.1 Open-Alphabet Zero-Support Search",
        "split": args.split,
        "target_plaintext_support_characters": 0,
        "target_plaintext_support_used_for_prediction": False,
        "target_query_labels_loaded_after_prediction": True,
        "training_source": "complete source-disjoint TRAIN plaintext passages",
        "training_passages": len(training_texts),
        "training_characters": training_chars,
        "training_source_files": len({r.get('source_file') for r in train_rows}),
        "excluded_overlapping_training_source_files": len(overlap),
        "workers": args.workers,
        "iterations_per_restart": args.iterations,
        "restarts_per_profile": args.restarts,
        "profiles": PROFILES,
        "selection_rule": "maximum character_context score across all candidates",
        "prediction_runtime_seconds": prediction_seconds,
        "metrics": metrics,
        "predictions": predictions,
    }
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=True), encoding="utf-8")

    print("\n" + "=" * 92)
    print("MB-4.1 RESULTS")
    print("=" * 92)
    print(f"Episodes:                    {metrics['episodes']}")
    print(f"Selected character accuracy: {metrics['micro_character_accuracy']:.3%}")
    print(f"Selected mapping accuracy:   {metrics['observed_mapping_accuracy']:.3%}")
    print(f"Exact plaintext recoveries:  {metrics['exact_plaintext_episodes']}/{metrics['episodes']}")
    print(f"Exact observed keys:         {metrics['exact_observed_key_episodes']}/{metrics['episodes']}")
    print(f"Prediction runtime:          {prediction_seconds:.1f}s")
    print(f"Mean episode runtime:        {metrics['mean_episode_runtime_seconds']:.1f}s")
    print("\nVARIANT COMPARISON")
    print(f"{'Variant':<30} {'Character':>11} {'Mapping':>11} {'Exact':>10}")
    for name, result in metrics["variants"].items():
        print(
            f"{name:<30} {result['micro_character_accuracy']:>10.3%} "
            f"{result['observed_mapping_accuracy']:>10.3%} "
            f"{result['exact_plaintext_episodes']:>4}/{result['episodes']:<5}"
        )
    print(f"Results saved:               {output_path}")


if __name__ == "__main__":
    main()
