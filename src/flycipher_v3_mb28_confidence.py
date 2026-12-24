#!/usr/bin/env python3
"""FlyCipher V3 — MB-2.8 Confidence-Aware Mapping Refinement.

Uses the frozen MB-2.5 StructuralConstraintModel and optimiser as the baseline.
Three post-baseline refiners test incumbent-preserving, globally bijective swaps.
Query labels are opened only after all predictions have completed.

This is computational cryptanalysis using a FlyWire-inspired project context;
it is not a claim that the biological connectome performs this algorithm.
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

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import flycipher_v3_mb25_punctuation as mb25

_WORKER_MODEL = None


def decode(query: str, mapping: dict[str, str]) -> str:
    return "".join(mapping[c] for c in query)


def valid_bijection(mapping: dict[str, str], known: dict[str, str]) -> bool:
    return (all(mapping.get(k) == v for k, v in known.items())
            and len(mapping) == len(set(mapping))
            and len(mapping.values()) == len(set(mapping.values())))


def make_pair_pool(unknown: list[str], mapping: dict[str, str], mode: str,
                   rng: random.Random) -> list[tuple[str, str]]:
    pairs = [(unknown[i], unknown[j])
             for i in range(len(unknown)) for j in range(i + 1, len(unknown))]
    if mode == "random":
        rng.shuffle(pairs)
        return pairs
    if mode == "punctuation":
        punct = set(mb25.PUNCTUATION)
        targeted = [p for p in pairs
                    if mapping[p[0]] in punct or mapping[p[1]] in punct]
        targeted_set = set(targeted)
        other = [p for p in pairs if p not in targeted_set]
        rng.shuffle(targeted)
        rng.shuffle(other)
        return targeted + other
    if mode == "mixed":
        punct = set(mb25.PUNCTUATION)
        targeted = [p for p in pairs
                    if mapping[p[0]] in punct or mapping[p[1]] in punct]
        targeted_set = set(targeted)
        other = [p for p in pairs if p not in targeted_set]
        rng.shuffle(targeted)
        rng.shuffle(other)
        # Interleave targeted and general alternatives to avoid starving either.
        result = []
        while targeted or other:
            if targeted:
                result.append(targeted.pop())
            if other:
                result.append(other.pop())
        return result
    raise ValueError(f"Unknown pair mode: {mode}")


def refine(query: str, known: dict[str, str], start_mapping: dict[str, str],
           model, budget: int, seed: int, mode: str,
           min_accept_delta: float = 1e-12) -> dict:
    """Strict-improvement hill refinement; incumbent is never discarded."""
    rng = random.Random(seed)
    mapping = dict(start_mapping)
    unknown = sorted(set(query) - set(known))
    current_text = decode(query, mapping)
    current_score, current_parts = model.score(current_text)
    best_mapping = dict(mapping)
    best_score = current_score
    best_parts = dict(current_parts)
    evaluations = 1
    accepted = 0
    attempted_passes = 0

    # Reserve one fifth of the budget for a local alternative-margin audit.
    # This makes the confidence diagnostic available instead of spending every
    # evaluation on search. The margin is a score gap, never a probability.
    search_budget = max(1, int(budget * 0.80))

    # Rebuild pair ordering after every accepted swap because the punctuation
    # identities attached to cipher symbols have changed.
    while evaluations < search_budget and len(unknown) >= 2:
        attempted_passes += 1
        pairs = make_pair_pool(unknown, mapping, mode, rng)
        improved = False
        for a, b in pairs:
            if evaluations >= budget:
                break
            pa, pb = mapping[a], mapping[b]
            mapping[a], mapping[b] = pb, pa
            candidate_text = decode(query, mapping)
            candidate_score, candidate_parts = model.score(candidate_text)
            evaluations += 1
            if candidate_score > best_score + min_accept_delta:
                if not valid_bijection(mapping, known):
                    raise AssertionError("Proposed refinement broke bijection/support mapping")
                best_score = candidate_score
                best_mapping = dict(mapping)
                best_parts = dict(candidate_parts)
                current_score = candidate_score
                current_parts = candidate_parts
                accepted += 1
                improved = True
                # Start another pass from the improved incumbent.
                break
            mapping[a], mapping[b] = pa, pb
        if not improved:
            break
        mapping = dict(best_mapping)

    # Confidence diagnostic: smallest observed loss from the final incumbent
    # among one-swap alternatives, approximated using a bounded final scan.
    # This diagnostic is post-prediction and does not use labels.
    confidence = {
        "one_swap_margin": None,
        "confidence_evaluations": 0,
        "interpretation": "not_estimated_budget_exhausted",
    }
    remaining = max(0, budget - evaluations)
    if remaining and len(unknown) >= 2:
        deltas = []
        for a, b in make_pair_pool(unknown, best_mapping, mode, rng):
            if confidence["confidence_evaluations"] >= remaining:
                break
            candidate = dict(best_mapping)
            candidate[a], candidate[b] = candidate[b], candidate[a]
            score, _ = model.score(decode(query, candidate))
            confidence["confidence_evaluations"] += 1
            deltas.append(best_score - score)
        if deltas:
            confidence = {
                "one_swap_margin": float(min(deltas)),
                "confidence_evaluations": len(deltas),
                "interpretation": "minimum observed objective loss among sampled legal swaps; not a calibrated probability",
            }
        evaluations += confidence["confidence_evaluations"]

    return {
        "mapping": best_mapping,
        "score": best_score,
        "score_components": best_parts,
        "objective_evaluations": evaluations,
        "accepted_swaps": accepted,
        "passes": attempted_passes,
        "confidence": confidence,
        "bijection_valid": valid_bijection(best_mapping, known),
    }


def initialise_worker(training_texts):
    global _WORKER_MODEL
    _WORKER_MODEL = mb25.StructuralConstraintModel(training_texts)


def predict_episode(task: dict) -> dict:
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker scoring model was not initialised")
    query = task["query_ciphertext"]
    known = mb25.build_known_mapping(task["support_ciphertext"], task["support_plaintext"])
    base_mapping, base_score, base_parts = mb25.optimise(
        query, known, _WORKER_MODEL, task["iterations"], task["restarts"], task["seed"])
    base_result = {
        "mapping": base_mapping, "score": base_score,
        "score_components": base_parts,
        "objective_evaluations": task["iterations"] * task["restarts"],
        "accepted_swaps": None, "passes": None,
        "confidence": {"one_swap_margin": None,
                       "interpretation": "baseline search; no margin scan"},
        "bijection_valid": valid_bijection(base_mapping, known),
    }
    methods = {"baseline": base_result}
    # Paired methods all start from the exact same baseline mapping and score.
    for offset, (name, mode) in enumerate((
        ("confidence_selective", "random"),
        ("punctuation_targeted", "punctuation"),
        ("combined_refinement", "mixed"),
    ), 1):
        started = time.perf_counter()
        threshold = 0.00005 if name == "confidence_selective" else 1e-12
        result = refine(query, known, base_mapping, _WORKER_MODEL,
                        task["refine_evaluations"],
                        task["seed"] + offset * 1000003, mode,
                        min_accept_delta=threshold)
        result["runtime_seconds"] = time.perf_counter() - started
        methods[name] = result

    majority = Counter(task["support_plaintext"]).most_common(1)[0][0]
    unseen = sorted(set(query) - set(known))
    packed = {}
    for name, result in methods.items():
        mapping = result["mapping"]
        packed[name] = {
            "prediction": decode(query, mapping),
            "mapping": {str(ord(k)): ord(v) for k, v in mapping.items()},
            "score": result["score"],
            "score_components": result["score_components"],
            "objective_evaluations": result["objective_evaluations"],
            "accepted_swaps": result["accepted_swaps"],
            "passes": result["passes"],
            "confidence": result["confidence"],
            "bijection_valid": result["bijection_valid"],
            "runtime_seconds": result.get("runtime_seconds", 0.0),
        }
    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "known_mapping": {str(ord(k)): ord(v) for k, v in known.items()},
        "unseen_cipher_symbols": [repr(c) for c in unseen],
        "unseen_mask": [c not in known for c in query],
        "query_ciphertext": query,
        "direct_prediction": "".join(known.get(c, majority) for c in query),
        "methods": packed,
    }


def evaluate(predictions: list[dict], labels: dict[str, str]) -> dict:
    report = {}
    for method in ("baseline", "confidence_selective", "punctuation_targeted", "combined_refinement"):
        chars = correct = unseen_chars = unseen_correct = 0
        mapping_total = mapping_correct = unseen_map_total = unseen_map_correct = 0
        exact_plain = exact_mapping = bijection_count = 0
        episode_rows = []
        for item in predictions:
            eid = item["episode_id"]
            truth = labels[eid]
            pred_data = item["methods"][method]
            prediction = pred_data["prediction"]
            query = item["query_ciphertext"]
            if len(truth) != len(prediction) or len(query) != len(truth):
                raise ValueError(f"{eid}: query/prediction/truth length mismatch")
            true_map = {}
            for c, p in zip(query, truth):
                if c in true_map and true_map[c] != p:
                    raise ValueError(f"{eid}: query truth violates substitution consistency")
                true_map[c] = p
            pred_map = {chr(int(k)): chr(v) for k, v in pred_data["mapping"].items()}
            known = {chr(int(k)): chr(v) for k, v in item["known_mapping"].items()}
            unseen = set(true_map) - set(known)
            n_correct = sum(a == b for a, b in zip(prediction, truth))
            u_positions = item["unseen_mask"]
            u_total = sum(u_positions)
            u_correct = sum(a == b for a, b, flag in zip(prediction, truth, u_positions) if flag)
            m_correct = sum(pred_map.get(c) == p for c, p in true_map.items())
            um_correct = sum(pred_map.get(c) == true_map[c] for c in unseen)
            chars += len(truth); correct += n_correct
            unseen_chars += u_total; unseen_correct += u_correct
            mapping_total += len(true_map); mapping_correct += m_correct
            unseen_map_total += len(unseen); unseen_map_correct += um_correct
            is_exact = prediction == truth
            is_exact_map = all(pred_map.get(c) == p for c, p in true_map.items())
            exact_plain += int(is_exact); exact_mapping += int(is_exact_map)
            bijection_count += int(pred_data["bijection_valid"])
            episode_rows.append({
                "episode_id": eid,
                "character_accuracy": n_correct / max(1, len(truth)),
                "unseen_character_accuracy": u_correct / max(1, u_total),
                "mapping_accuracy": m_correct / max(1, len(true_map)),
                "unseen_mapping_accuracy": um_correct / max(1, len(unseen)),
                "exact_plaintext": is_exact,
                "exact_query_mapping": is_exact_map,
                "bijection_valid": pred_data["bijection_valid"],
                "objective_score": pred_data["score"],
                "objective_evaluations": pred_data["objective_evaluations"],
                "accepted_swaps": pred_data["accepted_swaps"],
            })
        report[method] = {
            "micro_character_accuracy": correct / max(1, chars),
            "unseen_character_accuracy": unseen_correct / max(1, unseen_chars),
            "mapping_accuracy": mapping_correct / max(1, mapping_total),
            "unseen_mapping_accuracy": unseen_map_correct / max(1, unseen_map_total),
            "exact_plaintext_recoveries": exact_plain,
            "exact_query_mapping_recoveries": exact_mapping,
            "bijection_valid_episodes": bijection_count,
            "episodes": len(episode_rows),
            "characters": chars,
            "unseen_characters": unseen_chars,
            "mean_objective_evaluations": sum(x["objective_evaluations"] for x in episode_rows) / max(1, len(episode_rows)),
            "per_episode": episode_rows,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description="FlyCipher MB-2.8 confidence-aware mapping refinement")
    parser.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    parser.add_argument("--split", default="train", choices=("train", "validation", "test", "benchmark"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--refine-evaluations", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DATA / "mb28_confidence_results.json")
    args = parser.parse_args()
    if min(args.workers, args.iterations, args.restarts, args.refine_evaluations) < 1:
        parser.error("workers, iterations, restarts and refine-evaluations must be positive")

    episodes = mb25.read_jsonl(args.episodes)
    training_texts = [r["support_plaintext"] for r in episodes if r["split"] == "train"]
    selected = [r for r in episodes if r["split"] == args.split]
    if args.limit:
        selected = selected[:args.limit]
    if not training_texts or not selected:
        raise ValueError("Training support corpus or selected episode set is empty")

    tasks = []
    for row in selected:
        for field in ("support_ciphertext", "support_plaintext", "query_ciphertext"):
            mb25.validate_ascii(row[field], field)
        tasks.append({
            "episode_id": row["episode_id"], "split": row["split"],
            "support_ciphertext": row["support_ciphertext"],
            "support_plaintext": row["support_plaintext"],
            "query_ciphertext": row["query_ciphertext"],
            "iterations": args.iterations, "restarts": args.restarts,
            "refine_evaluations": args.refine_evaluations,
            "seed": args.seed + len(tasks) * 7919,
        })

    print("=" * 78)
    print("FLYCIPHER MB-2.8 — CONFIDENCE-AWARE MAPPING REFINEMENT")
    print("=" * 78)
    print(f"Episodes: {len(tasks)} | workers: {args.workers} | baseline evaluations: {args.iterations * args.restarts}")
    print(f"Refinement budget per method/episode: {args.refine_evaluations}")
    print("PHASE 1 — PREDICTION (query labels closed)")
    predictions = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise_worker,
                             initargs=(training_texts,)) as pool:
        futures = {pool.submit(predict_episode, task): task["episode_id"] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            predictions.append(result)
            print(f"Predicted {result['episode_id']}")
    predictions.sort(key=lambda x: x["episode_id"])
    print("All predictions complete. Opening query labels for Phase 2 only.")

    label_rows = mb25.read_jsonl(args.labels)
    labels = {r["episode_id"]: r["query_plaintext"] for r in label_rows}
    missing = [x["episode_id"] for x in predictions if x["episode_id"] not in labels]
    if missing:
        raise ValueError(f"Missing query labels for {len(missing)} episodes: {missing[:5]}")
    metrics = evaluate(predictions, labels)

    print("\n" + "=" * 78)
    print("MB-2.8 COMPARISON")
    print("=" * 78)
    for name, m in metrics.items():
        print(f"\n{name.upper()}")
        print(f"  Character accuracy:       {m['micro_character_accuracy']:.2%}")
        print(f"  Unseen character accuracy:{m['unseen_character_accuracy']:.2%}")
        print(f"  Unseen mapping accuracy:  {m['unseen_mapping_accuracy']:.2%}")
        print(f"  Exact plaintext:          {m['exact_plaintext_recoveries']}/{m['episodes']}")
        print(f"  Exact query mapping:      {m['exact_query_mapping_recoveries']}/{m['episodes']}")
        print(f"  Bijection valid:          {m['bijection_valid_episodes']}/{m['episodes']}")

    output = {
        "model": "FlyCipher MB-2.8",
        "scoring_model": "unchanged MB-2.5 StructuralConstraintModel",
        "split": args.split,
        "workers": args.workers,
        "iterations": args.iterations,
        "restarts": args.restarts,
        "refine_evaluations_per_method_episode": args.refine_evaluations,
        "methods": ["baseline", "confidence_selective", "punctuation_targeted", "combined_refinement"],
        "support_mappings_fixed": True,
        "global_bijection_preserved": True,
        "query_labels_loaded_after_prediction": True,
        "episode_level_parallelism": True,
        "metrics": metrics,
        "predictions": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\nResults saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
