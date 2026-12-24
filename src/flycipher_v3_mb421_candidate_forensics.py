#!/usr/bin/env python3
"""FlyCipher V3 — MB-4.2.1 Candidate Forensics.

Offline audit of a frozen MB-4.2 prediction JSON. It does not rerun inference,
change MB-4.2, or use validation truth to choose predictions. It evaluates every
saved candidate and reconstructs fixed/open/combined rank-weighted Hungarian
consensuses. Labels are read only after the frozen prediction file is loaded.

Episode-level audit is parallel (default 4 workers). No nested parallelism.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

for _name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
ALPHABET_SIZE = 128


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def decode_map(raw: dict[str, int]) -> dict[str, str]:
    return {chr(int(k)): chr(int(v)) for k, v in raw.items()}


def mapping_from_pair(ciphertext: str, plaintext: str, episode_id: str) -> dict[str, str]:
    if len(ciphertext) != len(plaintext):
        raise ValueError(
            f"{episode_id}: ciphertext/label length mismatch "
            f"({len(ciphertext)} != {len(plaintext)})"
        )
    mapping: dict[str, str] = {}
    reverse: dict[str, str] = {}
    for c, p in zip(ciphertext, plaintext):
        if c in mapping and mapping[c] != p:
            raise ValueError(f"{episode_id}: truth is not a deterministic substitution at {ord(c)}")
        if p in reverse and reverse[p] != c:
            raise ValueError(f"{episode_id}: truth is not bijective at plaintext ordinal {ord(p)}")
        mapping[c] = p
        reverse[p] = c
    return mapping


def evaluate_mapping(ciphertext: str, plaintext: str, mapping: dict[str, str], truth: dict[str, str]) -> dict:
    if set(mapping) != set(set(ciphertext)):
        missing = set(ciphertext) - set(mapping)
        extra = set(mapping) - set(ciphertext)
        raise ValueError(f"Candidate mapping coverage mismatch: missing={len(missing)} extra={len(extra)}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Candidate mapping is not injective")
    decoded = "".join(mapping[c] for c in ciphertext)
    correct_chars = sum(a == b for a, b in zip(decoded, plaintext))
    correct_symbols = sum(mapping[c] == p for c, p in truth.items())
    n_chars = len(plaintext)
    n_symbols = len(truth)
    return {
        "character_correct": correct_chars,
        "character_total": n_chars,
        "character_accuracy": correct_chars / n_chars if n_chars else 1.0,
        "mapping_correct": correct_symbols,
        "mapping_total": n_symbols,
        "mapping_accuracy": correct_symbols / n_symbols if n_symbols else 1.0,
        "exact_plaintext": decoded == plaintext,
        "exact_key": correct_symbols == n_symbols,
        "decoded": decoded,
    }


def rank_weighted_consensus(candidates: list[dict], observed: list[str]) -> tuple[dict[str, str], list[dict]]:
    if not candidates:
        raise ValueError("Cannot construct consensus from an empty candidate set")
    # Match MB-4.2: rank by common character-context score, then 1/sqrt(rank+1).
    ordered = sorted(candidates, key=lambda c: c["character_context_score"], reverse=True)
    weights = np.asarray([1.0 / math.sqrt(i + 1.0) for i in range(len(ordered))], dtype=np.float64)
    weights /= weights.sum()
    votes = np.zeros((len(observed), ALPHABET_SIZE), dtype=np.float64)
    for weight, candidate in zip(weights, ordered):
        mapping = candidate["mapping_decoded"]
        for i, cipher_symbol in enumerate(observed):
            votes[i, ord(mapping[cipher_symbol])] += float(weight)
    row_ind, col_ind = linear_sum_assignment(-votes)
    if len(row_ind) != len(observed):
        raise RuntimeError("Hungarian assignment did not cover every observed symbol")
    mapping = {observed[int(i)]: chr(int(j)) for i, j in zip(row_ind, col_ind)}
    if len(set(mapping.values())) != len(mapping):
        raise RuntimeError("Consensus is not injective")
    symbol_vote_rows = []
    for i, c in enumerate(observed):
        order = np.argsort(votes[i])[::-1]
        symbol_vote_rows.append({
            "cipher_ascii": ord(c),
            "truth_available_in_pool": False,
            "alternatives": [
                {"plain_ascii": int(j), "vote_weight": float(votes[i, j])}
                for j in order if votes[i, j] > 0
            ],
        })
    return mapping, symbol_vote_rows


def evaluate_episode(task: dict) -> dict:
    row = task["prediction_row"]
    eid = row["episode_id"]
    ciphertext = row["ciphertext"]
    plaintext = task["plaintext"]
    truth = mapping_from_pair(ciphertext, plaintext, eid)
    observed = sorted(set(ciphertext), key=ord)

    candidates = []
    for item in row["candidate_pool"]:
        c = dict(item)
        c["mapping_decoded"] = decode_map(c["mapping"])
        candidates.append(c)

    if len(candidates) != row.get("candidate_count", len(candidates)):
        raise ValueError(f"{eid}: candidate_count does not match candidate_pool")

    # Candidate-level metrics: every restart, seed and arm member is audited.
    candidate_metrics = []
    for c in candidates:
        m = evaluate_mapping(ciphertext, plaintext, c["mapping_decoded"], truth)
        candidate_metrics.append({
            "candidate_id": c["candidate_id"],
            "arm": c["arm"],
            "restart": c["restart"],
            "character_context_score": c["character_context_score"],
            **{k: v for k, v in m.items() if k != "decoded"},
        })

    variants: dict[str, dict] = {}
    candidate_sets = {
        "fixed_alphabet": [c for c in candidates if c["arm"] in ("frequency_seed", "fixed_char_context")],
        "open_alphabet": [c for c in candidates if c["arm"] in ("open_char_context", "open_character_dominant")],
        "combined": candidates,
    }
    for name, subset in candidate_sets.items():
        mapping, vote_rows = rank_weighted_consensus(subset, observed)
        variants[f"{name}_consensus"] = {
            "mapping": mapping,
            "metrics": evaluate_mapping(ciphertext, plaintext, mapping, truth),
            "candidate_count": len(subset),
            "symbol_votes": vote_rows,
        }

    # Evaluate the saved MB-4.2 selection paths exactly as produced.
    for name, raw in (
        ("best_individual", row["best_individual"]["mapping"]),
        ("mb42_combined_consensus", row["ensemble_consensus"]["mapping"]),
        ("mb42_refined_consensus", row["ensemble_refined"]["mapping"]),
        ("mb42_selected", row["mapping"]),
    ):
        mapping = decode_map(raw)
        variants[name] = {"mapping": mapping, "metrics": evaluate_mapping(ciphertext, plaintext, mapping, truth)}

    # Best-by-score candidate within each arm, plus oracle candidate-pool ceiling.
    arm_best = {}
    for arm in sorted({c["arm"] for c in candidates}):
        best = max((c for c in candidates if c["arm"] == arm), key=lambda c: c["character_context_score"])
        m = evaluate_mapping(ciphertext, plaintext, best["mapping_decoded"], truth)
        arm_best[arm] = {
            "candidate_id": best["candidate_id"],
            "score": best["character_context_score"],
            "metrics": {k: v for k, v in m.items() if k != "decoded"},
        }

    # Oracle ceiling is diagnostic only: it never selects an inference output.
    oracle_best = max(candidate_metrics, key=lambda x: (x["mapping_accuracy"], x["character_accuracy"], x["character_context_score"]))
    symbol_rows = []
    pool_recall_count = 0
    consensus_lost_count = 0
    selected_wrong_count = 0
    combined_votes = {v["cipher_ascii"]: v["alternatives"] for v in variants["combined_consensus"]["symbol_votes"]}
    combined_reverse = {p: c for c, p in variants["combined_consensus"]["mapping"].items()}
    selected_mapping = decode_map(row["mapping"])
    for c in observed:
        correct_plain = truth[c]
        proposed = [x for x in candidates if x["mapping_decoded"][c] == correct_plain]
        pool_has_truth = bool(proposed)
        pool_recall_count += int(pool_has_truth)
        consensus_plain = variants["combined_consensus"]["mapping"][c]
        selected_plain = selected_mapping[c]
        lost = pool_has_truth and consensus_plain != correct_plain
        consensus_lost_count += int(lost)
        selected_wrong_count += int(selected_plain != correct_plain)
        alternatives = combined_votes[ord(c)]
        truth_vote = next((a["vote_weight"] for a in alternatives if a["plain_ascii"] == ord(correct_plain)), 0.0)
        selected_vote = next((a["vote_weight"] for a in alternatives if a["plain_ascii"] == ord(consensus_plain)), 0.0)
        truth_rank = next((i + 1 for i, a in enumerate(alternatives) if a["plain_ascii"] == ord(correct_plain)), None)
        assigned_elsewhere = combined_reverse.get(correct_plain)
        symbol_rows.append({
            "cipher_ascii": ord(c),
            "cipher_repr": repr(c),
            "true_plain_ascii": ord(correct_plain),
            "true_plain_repr": repr(correct_plain),
            "candidate_pool_contains_truth": pool_has_truth,
            "candidate_proposals_for_truth": len(proposed),
            "candidate_truth_arms": sorted({x["arm"] for x in proposed}),
            "truth_vote_weight": truth_vote,
            "truth_vote_rank": truth_rank,
            "selected_consensus_vote_weight": selected_vote,
            "truth_minus_selected_vote_weight": truth_vote - selected_vote,
            "truth_plaintext_assigned_to_other_cipher_ascii": ord(assigned_elsewhere) if assigned_elsewhere is not None and assigned_elsewhere != c else None,
            "combined_consensus_plain_ascii": ord(consensus_plain),
            "combined_consensus_correct": consensus_plain == correct_plain,
            "selected_plain_ascii": ord(selected_plain),
            "selected_correct": selected_plain == correct_plain,
            "truth_proposed_but_consensus_lost": lost,
        })

    # Exact whole-key candidate recall: a single saved candidate has every mapping right.
    exact_pool_candidates = [c["candidate_id"] for c in candidate_metrics if c["exact_key"]]
    # Score-vs-truth diagnostic: does the score-ranked best candidate coincide with oracle?
    score_best = max(candidate_metrics, key=lambda x: x["character_context_score"])

    return {
        "episode_id": eid,
        "characters": len(ciphertext),
        "observed_symbols": len(observed),
        "candidate_count": len(candidates),
        "candidate_metrics": candidate_metrics,
        "arm_best_by_model_score": arm_best,
        "oracle_best_candidate": oracle_best,
        "score_best_candidate": score_best,
        "exact_key_candidates_in_pool": exact_pool_candidates,
        "candidate_pool_symbol_recall": pool_recall_count / len(observed) if observed else 1.0,
        "candidate_pool_symbols_with_truth": pool_recall_count,
        "candidate_pool_symbols_total": len(observed),
        "truth_proposed_but_lost_by_combined_assignment": consensus_lost_count,
        "selected_wrong_symbols": selected_wrong_count,
        "symbol_forensics": symbol_rows,
        "variants": {
            name: {
                "metrics": {k: v for k, v in value["metrics"].items() if k != "decoded"},
                "candidate_count": value.get("candidate_count"),
            }
            for name, value in variants.items()
        },
    }


def aggregate_variant(episode_rows: list[dict], variant: str) -> dict:
    char_correct = char_total = map_correct = map_total = 0
    exact_plain = exact_key = 0
    per_episode = []
    for row in episode_rows:
        m = row["variants"][variant]["metrics"]
        char_correct += m["character_correct"]
        char_total += m["character_total"]
        map_correct += m["mapping_correct"]
        map_total += m["mapping_total"]
        exact_plain += int(m["exact_plaintext"])
        exact_key += int(m["exact_key"])
        per_episode.append({
            "episode_id": row["episode_id"],
            "character_accuracy": m["character_accuracy"],
            "mapping_accuracy": m["mapping_accuracy"],
            "exact_plaintext": m["exact_plaintext"],
            "exact_key": m["exact_key"],
        })
    return {
        "character_correct": char_correct,
        "character_total": char_total,
        "micro_character_accuracy": char_correct / char_total if char_total else 1.0,
        "mapping_correct": map_correct,
        "mapping_total": map_total,
        "observed_mapping_accuracy": map_correct / map_total if map_total else 1.0,
        "exact_plaintext_episodes": exact_plain,
        "exact_key_episodes": exact_key,
        "episodes": len(episode_rows),
        "per_episode": per_episode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline MB-4.2.1 candidate-pool forensics")
    parser.add_argument("--results", type=Path, default=DATA / "mb42_validation.json")
    parser.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    parser.add_argument("--split", choices=("validation", "test", "benchmark"), default="validation")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    results_path = args.results.expanduser().resolve()
    episodes_path = args.episodes.expanduser().resolve()
    labels_path = args.labels.expanduser().resolve()
    if not results_path.exists():
        raise FileNotFoundError(results_path)
    if not episodes_path.exists():
        raise FileNotFoundError(episodes_path)
    if not labels_path.exists():
        raise FileNotFoundError(labels_path)

    # Phase 1: read the frozen blind prediction artifact. No label file is read yet.
    frozen = read_json(results_path)
    if frozen.get("split") != args.split:
        raise ValueError(f"Results split is {frozen.get('split')!r}, not requested {args.split!r}")
    if frozen.get("target_plaintext_support_used_for_prediction") is not False:
        raise ValueError("Refusing audit: artifact does not certify zero target plaintext support")
    if frozen.get("target_query_labels_loaded_before_prediction") is not False:
        raise ValueError("Refusing audit: artifact indicates labels may have been loaded before prediction")
    prediction_rows = frozen.get("predictions", [])
    if not prediction_rows:
        raise ValueError("Frozen results contain no predictions")
    print(f"Frozen MB-4.2 artifact loaded: {results_path}")
    print(f"Prediction rows: {len(prediction_rows)} | target support used: 0 | labels loaded before prediction: NO")

    # Phase 2: labels are now opened strictly for retrospective forensic scoring.
    target_ids = {p["episode_id"] for p in prediction_rows}
    episode_truth = {}
    for episode in read_jsonl(episodes_path):
        eid = episode.get("episode_id")
        if eid in target_ids:
            # Support plaintext is opened only now, for retrospective scoring.
            episode_truth[eid] = {
                "support_ciphertext": episode["support_ciphertext"],
                "support_plaintext": episode["support_plaintext"],
                "query_ciphertext": episode["query_ciphertext"],
            }
    labels = {}
    for label_row in read_jsonl(labels_path):
        if label_row.get("episode_id") in target_ids:
            eid = label_row["episode_id"]
            if eid in labels:
                raise ValueError(f"Duplicate query label for {eid}")
            labels[eid] = label_row["query_plaintext"]
    missing = target_ids - set(labels)
    if missing:
        raise ValueError(f"Missing query labels for: {sorted(missing)}")
    missing = target_ids - set(episode_truth)
    if missing:
        raise ValueError(f"Missing episode records for: {sorted(missing)}")
    print(f"Target support/query truth opened after frozen predictions: {len(labels)} episodes")

    tasks = []
    for prediction_row in prediction_rows:
        eid = prediction_row["episode_id"]
        ep = episode_truth[eid]
        if prediction_row["ciphertext"] != ep["support_ciphertext"] + ep["query_ciphertext"]:
            raise ValueError(f"{eid}: frozen ciphertext does not match support+query ciphertext")
        full_plaintext = ep["support_plaintext"] + labels[eid]
        tasks.append({"prediction_row": prediction_row, "plaintext": full_plaintext})
    audited = []
    started = time.perf_counter()
    if args.workers == 1:
        audited = [evaluate_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate_episode, task) for task in tasks]
            for future in as_completed(futures):
                audited.append(future.result())
    audited.sort(key=lambda x: x["episode_id"])
    audit_seconds = time.perf_counter() - started

    variant_names = list(audited[0]["variants"].keys())
    summary = {name: aggregate_variant(audited, name) for name in variant_names}

    # Candidate pool ceiling and symbol-level candidate-generation diagnostics.
    total_symbols = sum(r["candidate_pool_symbols_total"] for r in audited)
    symbols_found = sum(r["candidate_pool_symbols_with_truth"] for r in audited)
    total_lost = sum(r["truth_proposed_but_lost_by_combined_assignment"] for r in audited)
    total_selected_wrong = sum(r["selected_wrong_symbols"] for r in audited)
    exact_pool_episodes = sum(bool(r["exact_key_candidates_in_pool"]) for r in audited)
    oracle_char_correct = sum(r["oracle_best_candidate"]["character_correct"] for r in audited)
    oracle_char_total = sum(r["oracle_best_candidate"]["character_total"] for r in audited)
    oracle_map_correct = sum(r["oracle_best_candidate"]["mapping_correct"] for r in audited)
    oracle_map_total = sum(r["oracle_best_candidate"]["mapping_total"] for r in audited)

    # Flatten candidate metrics for arm/restart summaries.
    arm_summary = {}
    for arm in sorted({c["arm"] for r in audited for c in r["candidate_metrics"]}):
        items = [c for r in audited for c in r["candidate_metrics"] if c["arm"] == arm]
        score_best_rows = [r["arm_best_by_model_score"][arm]["metrics"] for r in audited]
        arm_summary[arm] = {
            "candidate_instances": len(items),
            "mean_character_accuracy_all_restarts": statistics.mean(x["character_accuracy"] for x in items),
            "mean_mapping_accuracy_all_restarts": statistics.mean(x["mapping_accuracy"] for x in items),
            "best_single_candidate_character_accuracy_oracle": max(x["character_accuracy"] for x in items),
            "best_single_candidate_mapping_accuracy_oracle": max(x["mapping_accuracy"] for x in items),
            "exact_key_candidate_instances": sum(int(x["exact_key"]) for x in items),
            "best_by_model_score_mean_character_accuracy": statistics.mean(x["character_accuracy"] for x in score_best_rows),
            "best_by_model_score_mean_mapping_accuracy": statistics.mean(x["mapping_accuracy"] for x in score_best_rows),
            "best_by_model_score_exact_plaintext_episodes": sum(int(x["exact_plaintext"]) for x in score_best_rows),
            "best_by_model_score_exact_key_episodes": sum(int(x["exact_key"]) for x in score_best_rows),
        }

    output = {
        "model": "FlyCipher MB-4.2.1 Candidate Forensics",
        "split": args.split,
        "source_results": str(results_path),
        "source_model": frozen.get("model"),
        "prediction_artifact_frozen_before_label_read": True,
        "target_plaintext_support_used_for_prediction": False,
        "target_query_labels_loaded_after_prediction": True,
        "target_support_truth_loaded_after_prediction_for_audit_only": True,
        "workers": args.workers,
        "audit_runtime_seconds": audit_seconds,
        "aggregate_variants": summary,
        "candidate_pool_diagnostics": {
            "symbol_truth_recall": symbols_found / total_symbols if total_symbols else 1.0,
            "symbols_with_truth_somewhere_in_pool": symbols_found,
            "total_observed_symbols": total_symbols,
            "truth_proposed_but_lost_by_combined_assignment": total_lost,
            "selected_wrong_symbols": total_selected_wrong,
            "exact_key_candidate_pool_episodes": exact_pool_episodes,
            "episodes": len(audited),
            "oracle_best_per_episode_character_accuracy": oracle_char_correct / oracle_char_total if oracle_char_total else 1.0,
            "oracle_best_per_episode_mapping_accuracy": oracle_map_correct / oracle_map_total if oracle_map_total else 1.0,
            "warning": "Oracle-best figures are retrospective diagnostic ceilings, not deployable predictions or model-selection results.",
        },
        "candidate_arm_summary": arm_summary,
        "episodes": audited,
    }
    output_path = (args.output or results_path.with_name(f"mb421_{args.split}_forensics.json")).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=True), encoding="utf-8")

    print("\n" + "=" * 108)
    print(f"MB-4.2.1 CANDIDATE FORENSICS — {args.split.upper()}")
    print("=" * 108)
    print(f"{'Variant':<31} {'Character':>12} {'Mapping':>12} {'Exact':>10}")
    print("-" * 70)
    for name, m in summary.items():
        print(f"{name:<31} {m['micro_character_accuracy']:>11.3%} {m['observed_mapping_accuracy']:>11.3%} {m['exact_plaintext_episodes']:>4}/{m['episodes']:<5}")
    print("\nCANDIDATE-POOL DIAGNOSIS")
    print(f"Correct symbol mappings present somewhere in pool: {symbols_found}/{total_symbols} ({symbols_found / total_symbols:.3%})")
    print(f"Truth proposed but lost by combined Hungarian assignment: {total_lost}")
    print(f"Wrong mappings in selected MB-4.2 output: {total_selected_wrong}")
    print(f"Episodes with at least one exact-key candidate: {exact_pool_episodes}/{len(audited)}")
    print(f"Oracle-best-per-episode mapping accuracy (diagnostic only): {oracle_map_correct / oracle_map_total:.3%}")
    print("\nARM SUMMARY (all candidates, all episodes)")
    for arm, m in arm_summary.items():
        print(f"{arm:<27} candidates={m['candidate_instances']:>3} all_restart_map={m['mean_mapping_accuracy_all_restarts']:.3%} score_best_map={m['best_by_model_score_mean_mapping_accuracy']:.3%} score_best_char={m['best_by_model_score_mean_character_accuracy']:.3%} exact_keys={m['best_by_model_score_exact_key_episodes']}/{len(audited)}")
    print(f"\nAudit runtime: {audit_seconds:.2f}s | workers: {args.workers}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
