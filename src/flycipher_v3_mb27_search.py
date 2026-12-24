#!/usr/bin/env python3
"""FlyCipher V3 — MB-2.7 Search Optimisation.

Uses the exact MB-2.5 StructuralConstraintModel and support-mapping logic.
Compares four search strategies under an equal objective-evaluation budget:
  baseline, multi-start, candidate-guided, hybrid.

Prediction workers never load query labels. Labels are opened only after all
predictions from every strategy have completed. Episode-level multiprocessing
is used; strategies run sequentially within each worker (no nested pools).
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

# Import the original, unchanged MB-2.5 scoring and data functions.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from flycipher_v3_mb25_punctuation import (  # noqa: E402
    ALPHABET, StructuralConstraintModel, build_known_mapping, read_jsonl,
    validate_ascii,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
_WORKER_MODEL = None
METHODS = ("baseline", "multi_start", "candidate_guided", "hybrid")


def initial_mapping(query, known, model, seed):
    rng = random.Random(seed)
    unknown = sorted(set(query) - set(known))
    used = set(known.values())
    available = [c for c in ALPHABET if c not in used]
    freq = Counter(query)
    rng.shuffle(unknown)
    unknown.sort(key=lambda c: -freq[c])
    plain_freq = Counter(model.char_unigrams)
    rng.shuffle(available)
    available.sort(key=lambda c: -(plain_freq[c] + 0.001))
    mapping = dict(known)
    mapping.update({c: p for c, p in zip(unknown, available)})
    return mapping, unknown


def decode(query, mapping):
    return "".join(mapping[c] for c in query)


def anneal(query, known, model, budget, seed):
    """MB-2.5 proposal/acceptance rule, with one start and exact score budget."""
    rng = random.Random(seed)
    mapping, unknown = initial_mapping(query, known, model, seed)
    score, parts = model.score(decode(query, mapping))
    best_mapping, best_score, best_parts = dict(mapping), score, dict(parts)
    if len(unknown) < 2:
        return best_mapping, best_score, best_parts, 1
    start_temp, end_temp = 0.035, 0.0005
    evaluations = 1
    steps = max(0, budget - 1)
    for step in range(steps):
        fraction = step / max(1, steps - 1)
        temp = start_temp * (end_temp / start_temp) ** fraction
        a, b = rng.sample(unknown, 2)
        pa, pb = mapping[a], mapping[b]
        mapping[a], mapping[b] = pb, pa
        candidate_score, candidate_parts = model.score(decode(query, mapping))
        evaluations += 1
        delta = candidate_score - score
        if delta >= 0 or rng.random() < math.exp(max(-700.0, delta / max(temp, 1e-12))):
            score, parts = candidate_score, candidate_parts
            if score > best_score:
                best_mapping, best_score, best_parts = dict(mapping), score, dict(parts)
        else:
            mapping[a], mapping[b] = pa, pb
    return best_mapping, best_score, best_parts, evaluations


def multi_start(query, known, model, budget, seed, starts):
    """Spend the same total score budget across more independent starts."""
    starts = max(1, min(starts, budget))
    q, rem = divmod(budget, starts)
    best = None
    total_eval = 0
    for i in range(starts):
        local_budget = q + (1 if i < rem else 0)
        result = anneal(query, known, model, local_budget, seed + 100003 * i)
        total_eval += result[3]
        if best is None or result[1] > best[1]:
            best = result
    return best[0], best[1], best[2], total_eval


def guided_search(query, known, model, budget, seed, guided_probability):
    """Anneal, but bias proposals toward symbols implicated by good scout swaps.

    Scout swaps are scored using the same MB-2.5 objective. Their evaluations
    count against the method's total budget. No labels or oracle information
    are used. Pair swaps preserve the bijection by construction.
    """
    rng = random.Random(seed)
    mapping, unknown = initial_mapping(query, known, model, seed)
    current, parts = model.score(decode(query, mapping))
    best_mapping, best_score, best_parts = dict(mapping), current, dict(parts)
    evaluations = 1
    if len(unknown) < 2 or budget <= 1:
        return best_mapping, best_score, best_parts, evaluations

    # Score a deterministic-size random scout set; count it in the budget.
    scout_budget = min(max(1, 4 * len(unknown)), max(0, (budget - 1) // 5))
    priority = Counter()
    for _ in range(scout_budget):
        a, b = rng.sample(unknown, 2)
        pa, pb = mapping[a], mapping[b]
        mapping[a], mapping[b] = pb, pa
        s, _ = model.score(decode(query, mapping))
        evaluations += 1
        gain = s - current
        if gain > 0:
            priority[a] += gain
            priority[b] += gain
        mapping[a], mapping[b] = pa, pb

    ranked = [c for c, _ in priority.most_common()]
    if not ranked:
        ranked = list(unknown)
    remaining = budget - evaluations
    start_temp, end_temp = 0.035, 0.0005
    for step in range(remaining):
        fraction = step / max(1, remaining - 1)
        temp = start_temp * (end_temp / start_temp) ** fraction
        if rng.random() < guided_probability and ranked:
            a = rng.choice(ranked[:max(2, min(8, len(ranked)))])
            b = rng.choice(unknown)
            while b == a:
                b = rng.choice(unknown)
        else:
            a, b = rng.sample(unknown, 2)
        pa, pb = mapping[a], mapping[b]
        mapping[a], mapping[b] = pb, pa
        s, candidate_parts = model.score(decode(query, mapping))
        evaluations += 1
        delta = s - current
        if delta >= 0 or rng.random() < math.exp(max(-700.0, delta / max(temp, 1e-12))):
            current, parts = s, candidate_parts
            if s > best_score:
                best_mapping, best_score, best_parts = dict(mapping), s, dict(candidate_parts)
                # Update guidance online from successful objective improvements.
                priority[a] += max(delta, 1e-12)
                priority[b] += max(delta, 1e-12)
                ranked = [c for c, _ in priority.most_common()]
        else:
            mapping[a], mapping[b] = pa, pb
    return best_mapping, best_score, best_parts, evaluations


def run_method(method, query, known, model, budget, seed, restarts):
    if method == "baseline":
        # Reproduce MB-2.5's original independent-restart structure while
        # keeping the total number of objective evaluations fixed.
        return multi_start(query, known, model, budget, seed, starts=restarts)
    if method == "multi_start":
        return multi_start(query, known, model, budget, seed, starts=max(2, restarts * 2))
    if method == "candidate_guided":
        return guided_search(query, known, model, budget, seed, guided_probability=0.75)
    if method == "hybrid":
        return guided_search(query, known, model, budget, seed, guided_probability=0.35)
    raise ValueError(method)


def initialise_worker(training_texts):
    global _WORKER_MODEL
    _WORKER_MODEL = StructuralConstraintModel(training_texts)


def predict_episode(task):
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker scoring model was not initialised")
    known = build_known_mapping(task["support_ciphertext"], task["support_plaintext"])
    query = task["query_ciphertext"]
    output = {}
    for index, method in enumerate(METHODS):
        started = time.perf_counter()
        mapping, score, parts, evaluations = run_method(
            method, query, known, _WORKER_MODEL, task["budget"],
            task["seed"] + index * 10000019, task["restarts"],
        )
        elapsed = time.perf_counter() - started
        output[method] = {
            "prediction": decode(query, mapping),
            "mapping": {str(ord(k)): ord(v) for k, v in mapping.items()},
            "score": score,
            "score_components": parts,
            "objective_evaluations": evaluations,
            "runtime_seconds": elapsed,
            "bijection_valid": len(set(mapping.values())) == len(mapping),
        }
    majority = Counter(task["support_plaintext"]).most_common(1)[0][0]
    direct = "".join(known.get(c, majority) for c in query)
    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "known_mapping": {str(ord(k)): ord(v) for k, v in known.items()},
        "unseen_cipher_symbols": sorted(set(query) - set(known)),
        "direct_prediction": direct,
        "methods": output,
    }


def evaluate_method(predictions, labels, method):
    chars = correct = unseen_chars = unseen_correct = exact = 0
    mapping_total = mapping_correct = unseen_map_total = unseen_map_correct = 0
    exact_mapping = 0
    per_episode = []
    for item in predictions:
        eid = item["episode_id"]
        truth = labels[eid]
        pred = item["methods"][method]["prediction"]
        if len(pred) != len(truth):
            raise ValueError(f"{eid}: prediction/truth length mismatch")
        n = len(truth)
        c = sum(a == b for a, b in zip(pred, truth))
        mask = [ch in set(item["unseen_cipher_symbols"]) for ch in item["query_ciphertext"]] if "query_ciphertext" in item else None
        # Derive unseen character positions from the recorded ciphertext in task output.
        # `unseen_positions` is stored by the worker in the current output format.
        mask = item["unseen_positions"]
        uc = sum(a == b for a, b, unseen in zip(pred, truth, mask) if unseen)
        ut = sum(mask)
        pred_map = item["methods"][method]["mapping"]
        known_map = item["known_mapping"]
        truth_map = {}
        # Query ciphertext is retained in output for exact symbol-level scoring.
        cipher = item["query_ciphertext"]
        for x, y in zip(cipher, truth):
            if x in truth_map and truth_map[x] != y:
                raise ValueError(f"{eid}: truth is not a consistent substitution")
            truth_map[x] = y
        emap = [x for x in truth_map if x not in {chr(int(k)) for k in known_map}]
        mt = len(truth_map)
        mc = sum(pred_map.get(str(ord(x))) == ord(y) for x, y in truth_map.items())
        umc = sum(pred_map.get(str(ord(x))) == ord(truth_map[x]) for x in emap)
        chars += n; correct += c; unseen_chars += ut; unseen_correct += uc
        mapping_total += mt; mapping_correct += mc
        unseen_map_total += len(emap); unseen_map_correct += umc
        exact += int(pred == truth)
        exact_mapping += int(mc == mt)
        per_episode.append({
            "episode_id": eid, "accuracy": c / max(1, n),
            "unseen_character_accuracy": uc / ut if ut else None,
            "mapping_accuracy": mc / max(1, mt),
            "unseen_mapping_accuracy": umc / len(emap) if emap else None,
            "exact_plaintext": pred == truth,
            "exact_query_mapping": mc == mt,
            "runtime_seconds": item["methods"][method]["runtime_seconds"],
            "objective_evaluations": item["methods"][method]["objective_evaluations"],
            "bijection_valid": item["methods"][method]["bijection_valid"],
        })
    return {
        "micro_character_accuracy": correct / max(1, chars),
        "unseen_character_accuracy": unseen_correct / max(1, unseen_chars),
        "mapping_accuracy": mapping_correct / max(1, mapping_total),
        "unseen_mapping_accuracy": unseen_map_correct / max(1, unseen_map_total),
        "exact_plaintext_recoveries": exact,
        "exact_query_mapping_recoveries": exact_mapping,
        "bijection_valid_episodes": sum(r["bijection_valid"] for r in per_episode),
        "episodes": len(per_episode), "characters": chars,
        "unseen_characters": unseen_chars,
        "mean_runtime_seconds": sum(r["runtime_seconds"] for r in per_episode) / max(1, len(per_episode)),
        "mean_objective_evaluations": sum(r["objective_evaluations"] for r in per_episode) / max(1, len(per_episode)),
        "per_episode": per_episode,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    p.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    p.add_argument("--split", choices=("train", "validation", "test", "benchmark"), default="train")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--iterations", type=int, default=1200,
                   help="MB-2.5-equivalent iterations per restart; total budget = iterations × restarts")
    p.add_argument("--restarts", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=DATA / "mb27_search_results.json")
    args = p.parse_args()
    if min(args.workers, args.iterations, args.restarts) < 1:
        p.error("workers, iterations and restarts must be positive")

    print("=" * 76)
    print("FLYCIPHER V3 — MB-2.7 SEARCH OPTIMISATION")
    print("=" * 76)
    episodes = read_jsonl(args.episodes)
    training_texts = [r["support_plaintext"] for r in episodes if r["split"] == "train"]
    selected = [r for r in episodes if r["split"] == args.split]
    if args.limit:
        selected = selected[:args.limit]
    if not training_texts or not selected:
        raise ValueError("Training corpus or selected episode set is empty")
    tasks = []
    for row in selected:
        for field in ("support_ciphertext", "support_plaintext", "query_ciphertext"):
            validate_ascii(row[field], field)
        known = build_known_mapping(row["support_ciphertext"], row["support_plaintext"])
        tasks.append({
            "episode_id": row["episode_id"], "split": row["split"],
            "support_ciphertext": row["support_ciphertext"],
            "support_plaintext": row["support_plaintext"],
            "query_ciphertext": row["query_ciphertext"],
            "unseen_positions": [c not in known for c in row["query_ciphertext"]],
            "budget": args.iterations * args.restarts,
            "restarts": args.restarts, "seed": args.seed,
        })
    print(f"Split: {args.split} | episodes: {len(tasks)} | workers: {args.workers}")
    print(f"Equal objective budget per method/episode: {args.iterations * args.restarts:,}")
    print("Methods:", ", ".join(METHODS))
    print("\nPHASE 1 — PREDICTION (query labels not loaded)")
    predictions = []
    with ProcessPoolExecutor(max_workers=args.workers,
                             initializer=initialise_worker,
                             initargs=(training_texts,)) as pool:
        futures = {pool.submit(predict_episode, t): t["episode_id"] for t in tasks}
        for future in as_completed(futures):
            item = future.result()
            # Keep only required position mask and ciphertext for later audit.
            task = next(t for t in tasks if t["episode_id"] == item["episode_id"])
            item["unseen_positions"] = task["unseen_positions"]
            item["query_ciphertext"] = task["query_ciphertext"]
            predictions.append(item)
            print(f"Completed {item['episode_id']} | " + " | ".join(
                f"{m}={item['methods'][m]['score']:.4f}" for m in METHODS))
    predictions.sort(key=lambda x: x["episode_id"])

    print("\nPHASE 2 — EVALUATION (labels opened only now)")
    label_rows = read_jsonl(args.labels)
    labels = {r["episode_id"]: r["query_plaintext"] for r in label_rows}
    missing = [x["episode_id"] for x in predictions if x["episode_id"] not in labels]
    if missing:
        raise ValueError(f"Missing query labels for {len(missing)} selected episodes")
    metrics = {m: evaluate_method(predictions, labels, m) for m in METHODS}
    direct_chars = direct_correct = 0
    for item in predictions:
        truth = labels[item["episode_id"]]
        direct_chars += len(truth)
        direct_correct += sum(a == b for a, b in zip(item["direct_prediction"], truth))
    output = {
        "model": "FlyCipher MB-2.7", "scoring_model": "unchanged MB-2.5 StructuralConstraintModel",
        "split": args.split, "budget_per_method_episode": args.iterations * args.restarts,
        "base_iterations": args.iterations, "base_restarts": args.restarts,
        "workers": args.workers, "seed": args.seed,
        "methods": list(METHODS), "direct_lookup_micro_accuracy": direct_correct / max(1, direct_chars),
        "metrics": metrics, "predictions": predictions,
        "methodology": {
            "equal_objective_evaluation_budget": True,
            "support_mappings_fixed": True, "global_bijection_preserved_by_swaps": True,
            "query_labels_loaded_after_prediction": True,
            "episode_level_parallelism": True,
            "candidate_guidance_uses_only_model_score_deltas": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=True), encoding="utf-8")
    print("\n" + "=" * 76)
    print("MB-2.7 COMPARISON")
    print("=" * 76)
    print(f"Direct lookup character accuracy: {output['direct_lookup_micro_accuracy']:.2%}")
    for m in METHODS:
        x = metrics[m]
        print(f"\n{m.upper()}")
        print(f"  Character accuracy:      {x['micro_character_accuracy']:.2%}")
        print(f"  Unseen character accuracy:{x['unseen_character_accuracy']:.2%}")
        print(f"  Unseen mapping accuracy: {x['unseen_mapping_accuracy']:.2%}")
        print(f"  Exact plaintext:         {x['exact_plaintext_recoveries']}/{x['episodes']}")
        print(f"  Exact query mapping:     {x['exact_query_mapping_recoveries']}/{x['episodes']}")
        print(f"  Bijection valid:         {x['bijection_valid_episodes']}/{x['episodes']}")
        print(f"  Mean runtime:            {x['mean_runtime_seconds']:.2f}s")
        print(f"  Mean score evaluations:  {x['mean_objective_evaluations']:.0f}")
    print(f"\nResults saved: {args.output}")

if __name__ == "__main__":
    main()
