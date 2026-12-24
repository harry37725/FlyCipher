#!/usr/bin/env python3
"""FlyCipher V3 — MB-4.2 candidate ensemble and mapping-stability analysis.

Prediction uses ciphertext only for target episodes. TRAIN plaintext is used to
fit the language prior. Validation/test labels are opened only after all target
predictions and candidate selection have been frozen.

MB-4.1 remains untouched. This script imports its scorer/annealer and retains
every restart candidate instead of discarding all but the best restart.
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
from typing import Mapping, Sequence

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

import numpy as np
from scipy.optimize import linear_sum_assignment
import flycipher_v3_mb41_open_alphabet as mb41
import flycipher_v3_mb25_punctuation as mb25

ALPHABET = tuple(chr(i) for i in range(128))
CONTEXT_WEIGHTS = mb41.PROFILES["character_context"]
_WORKER_MODEL = None


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def read_labels_for_ids(path: Path, wanted_ids: set[str]) -> dict[str, str]:
    found = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            eid = row.get("episode_id")
            if eid in wanted_ids:
                if eid in found:
                    raise ValueError(f"Duplicate label for {eid} at line {line_no}")
                found[eid] = row["query_plaintext"]
    missing = wanted_ids - set(found)
    if missing:
        raise ValueError(f"Missing labels for IDs: {sorted(missing)[:10]}")
    return found


def serialise_mapping(mapping: Mapping[str, str]) -> dict[str, int]:
    return {str(ord(k)): ord(v) for k, v in sorted(mapping.items(), key=lambda kv: ord(kv[0]))}


def deserialise_mapping(mapping: Mapping[str, int]) -> dict[str, str]:
    return {chr(int(k)): chr(v) for k, v in mapping.items()}


def initialise_worker(training_texts: Sequence[str]) -> None:
    global _WORKER_MODEL
    _WORKER_MODEL = mb25.StructuralConstraintModel(training_texts, alpha=0.15)


def score_mapping(ciphertext: str, mapping: Mapping[str, str]) -> float:
    decoded = mb41.decode(ciphertext, mapping)
    scorer = mb41.WeightedScorer(_WORKER_MODEL, CONTEXT_WEIGHTS)
    score, _ = scorer.score(decoded)
    return float(score)


def candidate_weighted_votes(candidates: list[dict], observed: list[str]) -> tuple[np.ndarray, list[float]]:
    """Rank-weighted votes; no target truth is involved."""
    # Stable ranking by common character-context objective.
    ordered = sorted(candidates, key=lambda c: c["character_context_score"], reverse=True)
    n = len(ordered)
    # Smooth rank weights avoid allowing one numerically extreme restart to
    # erase agreement information from all other independent restarts.
    raw = np.asarray([1.0 / math.sqrt(rank + 1.0) for rank in range(n)], dtype=np.float64)
    raw /= raw.sum()
    votes = np.zeros((len(observed), 128), dtype=np.float64)
    for weight, candidate in zip(raw, ordered):
        mapping = candidate["mapping"]
        for i, cipher_symbol in enumerate(observed):
            plain_symbol = mapping[cipher_symbol]
            votes[i, ord(plain_symbol)] += weight
    return votes, raw.tolist()


def make_consensus_mapping(votes: np.ndarray, observed: list[str]) -> dict[str, str]:
    # Rectangular Hungarian assignment: every observed symbol receives a
    # distinct ASCII plaintext symbol; unused plaintext symbols remain free.
    row_ind, col_ind = linear_sum_assignment(-votes)
    if len(row_ind) != len(observed):
        raise RuntimeError("Consensus assignment did not cover every observed symbol")
    mapping = {observed[int(i)]: chr(int(j)) for i, j in zip(row_ind, col_ind)}
    if len(set(mapping.values())) != len(mapping):
        raise RuntimeError("Consensus mapping is not injective")
    return mapping


def refine_mapping(
    ciphertext: str,
    start_mapping: Mapping[str, str],
    iterations: int,
    seed: int,
) -> tuple[dict[str, str], float, int]:
    """Refine a consensus key using only the common character-context score."""
    rng = random.Random(seed)
    observed = sorted(set(ciphertext), key=ord)
    mapping = dict(start_mapping)
    if set(mapping) != set(observed):
        raise ValueError("Refinement start mapping does not cover observed alphabet")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Refinement start mapping is not injective")

    used_plain = set(mapping.values())
    unused_plain = [p for p in ALPHABET if p not in used_plain]
    current_score = score_mapping(ciphertext, mapping)
    best_score = current_score
    best_mapping = dict(mapping)
    accepted = 0

    start_temp, end_temp = 0.025, 0.0002
    for step in range(iterations):
        fraction = step / max(1, iterations - 1)
        temp = start_temp * (end_temp / start_temp) ** fraction
        proposal_type = rng.random()

        if proposal_type < 0.78 and len(observed) >= 2:
            a, b = rng.sample(observed, 2)
            mapping[a], mapping[b] = mapping[b], mapping[a]
            undo = ("swap", a, b, None)
        elif unused_plain:
            a = rng.choice(observed)
            old = mapping[a]
            new = rng.choice(unused_plain)
            mapping[a] = new
            unused_plain.remove(new)
            unused_plain.append(old)
            undo = ("replace", a, None, old)
        else:
            a, b = rng.sample(observed, 2)
            mapping[a], mapping[b] = mapping[b], mapping[a]
            undo = ("swap", a, b, None)

        candidate_score = score_mapping(ciphertext, mapping)
        delta = candidate_score - current_score
        accept = delta >= 0 or rng.random() < math.exp(max(-700.0, delta / max(temp, 1e-12)))
        if accept:
            accepted += 1
            current_score = candidate_score
            if candidate_score > best_score:
                best_score = candidate_score
                best_mapping = dict(mapping)
        else:
            if undo[0] == "swap":
                _, a, b, _ = undo
                mapping[a], mapping[b] = mapping[b], mapping[a]
            else:
                _, a, _, old = undo
                rejected_new = mapping[a]
                mapping[a] = old
                unused_plain.remove(old)
                unused_plain.append(rejected_new)

    return best_mapping, best_score, accepted


def stability_report(candidates: list[dict], observed: list[str]) -> list[dict]:
    report = []
    for symbol in observed:
        counts: dict[str, int] = {}
        scores: dict[str, list[float]] = {}
        for candidate in candidates:
            plain = candidate["mapping"][symbol]
            counts[plain] = counts.get(plain, 0) + 1
            scores.setdefault(plain, []).append(candidate["character_context_score"])
        ranked = sorted(counts, key=lambda p: (-counts[p], ord(p)))
        total = len(candidates)
        top = ranked[0]
        report.append({
            "cipher_ascii": ord(symbol),
            "cipher_repr": repr(symbol),
            "top_plain_ascii": ord(top),
            "top_plain_repr": repr(top),
            "top_vote_count": counts[top],
            "candidate_count": total,
            "stability": counts[top] / total,
            "alternatives": [
                {
                    "plain_ascii": ord(p),
                    "plain_repr": repr(p),
                    "votes": counts[p],
                    "vote_fraction": counts[p] / total,
                    "mean_candidate_score": sum(scores[p]) / len(scores[p]),
                }
                for p in ranked[:8]
            ],
        })
    return report


def predict_episode(task: dict) -> dict:
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model not initialized")
    started = time.perf_counter()
    ciphertext = task["ciphertext"]
    mb25.validate_ascii(ciphertext, f"target ciphertext {task['episode_id']}")
    observed = sorted(set(ciphertext), key=ord)

    candidates: list[dict] = []
    # Include the deterministic frequency seed as a candidate, then preserve
    # every independent restart from all three MB-4.1 arms.
    frequency_mapping = mb41.make_frequency_seed(ciphertext, _WORKER_MODEL, task["seed"] + 3)
    frequency_score = score_mapping(ciphertext, frequency_mapping)
    candidates.append({
        "candidate_id": "frequency_seed",
        "arm": "frequency_seed",
        "restart": -1,
        "mapping": frequency_mapping,
        "character_context_score": frequency_score,
        "optimisation_score": frequency_score,
        "open_alphabet": False,
    })

    arms = [
        ("fixed_char_context", CONTEXT_WEIGHTS, False),
        ("open_char_context", CONTEXT_WEIGHTS, True),
        ("open_character_dominant", mb41.PROFILES["character_dominant"], True),
    ]
    arm_summary = {}
    for arm_index, (arm_name, weights, open_alphabet) in enumerate(arms):
        scores = []
        for restart in range(task["restarts"]):
            seed = task["seed"] + (arm_index + 1) * 200_003 + restart * 15_485_863
            result = mb41.anneal(
                ciphertext, _WORKER_MODEL, weights,
                task["iterations"], seed, open_alphabet,
            )
            candidate = {
                "candidate_id": f"{arm_name}_r{restart:02d}",
                "arm": arm_name,
                "restart": restart,
                "mapping": {c: result["mapping"][c] for c in observed},
                "character_context_score": float(result["character_context_score"]),
                "optimisation_score": float(result["optimisation_score"]),
                "open_alphabet": open_alphabet,
            }
            candidates.append(candidate)
            scores.append(candidate["character_context_score"])
        arm_summary[arm_name] = {
            "restarts": len(scores),
            "best_context_score": max(scores),
            "mean_context_score": sum(scores) / len(scores),
            "worst_context_score": min(scores),
        }

    # The best individual candidate is retained as a safety fallback.
    best_individual = max(candidates, key=lambda c: c["character_context_score"])
    votes, rank_weights = candidate_weighted_votes(candidates, observed)
    consensus = make_consensus_mapping(votes, observed)
    consensus_score = score_mapping(ciphertext, consensus)

    refined, refined_score, accepted = refine_mapping(
        ciphertext, consensus, task["refine_iterations"], task["seed"] + 9_999_991
    )

    choices = [
        ("best_individual", best_individual["mapping"], best_individual["character_context_score"]),
        ("ensemble_consensus", consensus, consensus_score),
        ("ensemble_refined", refined, refined_score),
    ]
    winner_name, winner_mapping, winner_score = max(choices, key=lambda x: x[2])

    # Keep the ensemble candidate pool and stability data. Mapping keys are
    # ASCII ordinals to preserve control characters safely in JSON.
    candidate_records = []
    for c in sorted(candidates, key=lambda x: x["candidate_id"]):
        candidate_records.append({
            "candidate_id": c["candidate_id"],
            "arm": c["arm"],
            "restart": c["restart"],
            "character_context_score": c["character_context_score"],
            "optimisation_score": c["optimisation_score"],
            "open_alphabet": c["open_alphabet"],
            "mapping": serialise_mapping(c["mapping"]),
        })

    vote_records = []
    for i, cipher_symbol in enumerate(observed):
        order = np.argsort(votes[i])[::-1][:8]
        vote_records.append({
            "cipher_ascii": ord(cipher_symbol),
            "alternatives": [
                {"plain_ascii": int(j), "vote_weight": float(votes[i, j])}
                for j in order if votes[i, j] > 0
            ],
        })

    prediction = mb41.decode(ciphertext, winner_mapping)
    if len(winner_mapping) != len(observed) or len(set(winner_mapping.values())) != len(observed):
        raise RuntimeError("Final key is incomplete or non-injective")

    return {
        "episode_id": task["episode_id"],
        "split": task["split"],
        "ciphertext": ciphertext,
        "prediction": prediction,
        "mapping": serialise_mapping(winner_mapping),
        "winner": winner_name,
        "character_context_score": winner_score,
        "best_individual": {
            "candidate_id": best_individual["candidate_id"],
            "score": best_individual["character_context_score"],
            "mapping": serialise_mapping(best_individual["mapping"]),
        },
        "ensemble_consensus": {
            "score": consensus_score,
            "mapping": serialise_mapping(consensus),
        },
        "ensemble_refined": {
            "score": refined_score,
            "mapping": serialise_mapping(refined),
            "accepted_moves": accepted,
            "iterations": task["refine_iterations"],
        },
        "candidate_count": len(candidates),
        "candidate_pool": candidate_records,
        "rank_vote_weights": rank_weights,
        "symbol_votes": vote_records,
        "mapping_stability": stability_report(candidates, observed),
        "arm_summary": arm_summary,
        "runtime_seconds": time.perf_counter() - started,
    }


def evaluate(predictions: list[dict], support_truth: dict[str, str], query_truth: dict[str, str]) -> dict:
    total_chars = correct_chars = total_symbols = correct_symbols = 0
    exact_text = exact_key = 0
    per_episode = []
    for item in predictions:
        eid = item["episode_id"]
        truth = support_truth[eid] + query_truth[eid]
        cipher = item["ciphertext"]
        if len(truth) != len(cipher) or len(item["prediction"]) != len(truth):
            raise ValueError(f"{eid}: text length mismatch")
        true_mapping = {}
        for c, p in zip(cipher, truth):
            if c in true_mapping and true_mapping[c] != p:
                raise ValueError(f"{eid}: non-substitution target")
            true_mapping[c] = p
        pred_mapping = deserialise_mapping(item["mapping"])
        char_ok = sum(a == b for a, b in zip(item["prediction"], truth))
        sym_ok = sum(pred_mapping.get(c) == p for c, p in true_mapping.items())
        is_exact = item["prediction"] == truth
        key_exact = sym_ok == len(true_mapping)
        total_chars += len(truth)
        correct_chars += char_ok
        total_symbols += len(true_mapping)
        correct_symbols += sym_ok
        exact_text += int(is_exact)
        exact_key += int(key_exact)
        per_episode.append({
            "episode_id": eid,
            "character_accuracy": char_ok / max(1, len(truth)),
            "mapping_accuracy": sym_ok / max(1, len(true_mapping)),
            "exact_plaintext": is_exact,
            "exact_observed_key": key_exact,
        })
    return {
        "episodes": len(predictions),
        "micro_character_accuracy": correct_chars / max(1, total_chars),
        "observed_mapping_accuracy": correct_symbols / max(1, total_symbols),
        "exact_plaintext_episodes": exact_text,
        "exact_observed_key_episodes": exact_key,
        "total_characters": total_chars,
        "total_observed_cipher_symbols": total_symbols,
        "per_episode": per_episode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    parser.add_argument("--split", choices=("validation", "test", "benchmark"), default="validation")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=1600)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--refine-iterations", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if min(args.workers, args.iterations, args.restarts, args.refine_iterations) < 1:
        parser.error("workers, iterations, restarts and refine-iterations must be positive")

    episodes_path = args.episodes.expanduser().resolve()
    labels_path = args.labels.expanduser().resolve()
    rows = read_jsonl(episodes_path)
    train_rows = [r for r in rows if r["split"] == "train"]
    # Keep target rows ciphertext-only in memory during prediction. In
    # particular, do not retain support_plaintext or query labels.
    target_rows = [
        {
            "episode_id": r["episode_id"],
            "split": r["split"],
            "source_file": r.get("source_file"),
            "support_ciphertext": r["support_ciphertext"],
            "query_ciphertext": r["query_ciphertext"],
        }
        for r in rows if r["split"] == args.split
    ]
    if args.limit:
        target_rows = target_rows[:args.limit]
    if not train_rows or not target_rows:
        raise RuntimeError("Training or target split is empty")

    target_sources = {r.get("source_file") for r in target_rows if r.get("source_file")}
    train_sources = {r.get("source_file") for r in train_rows if r.get("source_file")}
    overlap = target_sources & train_sources
    train_rows = [r for r in train_rows if r.get("source_file") not in overlap]
    if not train_rows:
        raise RuntimeError("No source-disjoint TRAIN passages remain")

    train_ids = {r["episode_id"] for r in train_rows}
    target_ids = {r["episode_id"] for r in target_rows}
    if train_ids & target_ids:
        raise RuntimeError("TRAIN and target episode IDs overlap")

    print("=" * 96)
    print("FLYCIPHER MB-4.2 — CANDIDATE ENSEMBLE / MAPPING STABILITY")
    print("=" * 96)
    print(f"Split: {args.split} | episodes: {len(target_rows)} | workers: {args.workers}")
    print(f"Restarts per arm: {args.restarts} | iterations/restart: {args.iterations}")
    print(f"Consensus refinement iterations: {args.refine_iterations}")
    print("Target plaintext support: ZERO")
    print("Target labels loaded before prediction: NO")
    print("Training prior: source-disjoint TRAIN passages only")
    print(f"Excluded overlapping training source files: {len(overlap)}")

    # Only TRAIN labels are read before prediction. Target labels remain closed.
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
    for i, row in enumerate(target_rows):
        cipher = row["support_ciphertext"] + row["query_ciphertext"]
        mb25.validate_ascii(cipher, f"target ciphertext {row['episode_id']}")
        tasks.append({
            "episode_id": row["episode_id"],
            "split": row["split"],
            "ciphertext": cipher,
            "iterations": args.iterations,
            "restarts": args.restarts,
            "refine_iterations": args.refine_iterations,
            "seed": args.seed + i * 104729,
        })

    print(f"Training: {len(training_texts)} passages, {training_chars:,} characters")
    print("\nPHASE 1 — BLIND PREDICTION (target labels closed)")
    start = time.perf_counter()
    predictions = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(training_texts,),
    ) as pool:
        futures = {pool.submit(predict_episode, task): task["episode_id"] for task in tasks}
        for future in as_completed(futures):
            result = future.result()
            predictions.append(result)
            preview = result["prediction"][:75].replace("\n", "\\n")
            print(
                f"{result['episode_id']} | symbols={len(set(result['ciphertext'])):3d} "
                f"| candidates={result['candidate_count']:2d} | winner={result['winner']:<20} "
                f"| score={result['character_context_score']:.4f} | {preview}"
            )
    predictions.sort(key=lambda x: x["episode_id"])
    prediction_seconds = time.perf_counter() - start

    # Freeze the predictions to disk BEFORE opening target labels. This makes
    # the prediction/evaluation boundary auditable and recoverable.
    output_path = args.output or DATA / f"mb42_{args.split}.json"
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    blind_payload = {
        "model": "FlyCipher MB-4.2 Candidate Ensemble",
        "split": args.split,
        "target_plaintext_support_characters": 0,
        "target_plaintext_support_used_for_prediction": False,
        "target_query_labels_loaded_before_prediction": False,
        "training_source": "source-disjoint TRAIN plaintext",
        "training_passages": len(training_texts),
        "training_characters": training_chars,
        "excluded_overlapping_training_source_files": len(overlap),
        "workers": args.workers,
        "iterations_per_restart": args.iterations,
        "restarts_per_arm": args.restarts,
        "refine_iterations": args.refine_iterations,
        "candidate_selection": "highest common character-context score among best individual, ensemble consensus, and refined consensus",
        "prediction_runtime_seconds": prediction_seconds,
        "predictions": predictions,
    }
    output_path.write_text(json.dumps(blind_payload, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"\nBlind predictions frozen: {output_path}")
    print("PHASE 2 — opening target labels for evaluation only")

    # Only now re-read the target episode records to obtain support truth for
    # evaluation. This information never entered target prediction.
    eval_rows = {
        r["episode_id"]: r
        for r in read_jsonl(episodes_path)
        if r["episode_id"] in target_ids
    }
    target_query = read_labels_for_ids(labels_path, target_ids)
    target_support = {eid: row["support_plaintext"] for eid, row in eval_rows.items()}
    metrics = evaluate(predictions, target_support, target_query)
    blind_payload["target_query_labels_loaded_after_prediction"] = True
    blind_payload["metrics"] = metrics
    output_path.write_text(json.dumps(blind_payload, indent=2, ensure_ascii=True), encoding="utf-8")

    print("\n" + "=" * 96)
    print("MB-4.2 RESULTS")
    print("=" * 96)
    print(f"Character accuracy:       {metrics['micro_character_accuracy']:.3%}")
    print(f"Observed mapping accuracy:{metrics['observed_mapping_accuracy']:.3%}")
    print(f"Exact plaintext:           {metrics['exact_plaintext_episodes']}/{metrics['episodes']}")
    print(f"Exact observed keys:       {metrics['exact_observed_key_episodes']}/{metrics['episodes']}")
    print(f"Prediction runtime:        {prediction_seconds:.1f}s")
    print("\nPER EPISODE")
    for row in metrics["per_episode"]:
        print(
            f"{row['episode_id']:<18} char={row['character_accuracy']:.3%} "
            f"map={row['mapping_accuracy']:.3%} exact={row['exact_plaintext']}"
        )
    print(f"\nResults saved: {output_path}")


if __name__ == "__main__":
    main()
