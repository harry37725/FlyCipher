#!/usr/bin/env python3
"""FlyCipher V3 MB-2.9 — contextual evidence diagnostics.

Runs the unchanged MB-2.5 optimiser, then audits legal one-symbol mapping
alternatives. Query labels are loaded only after all predictions/diagnostics.
This is diagnostic-only: it does not change the baseline mapping.
"""
from __future__ import annotations
import argparse, json, os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import flycipher_v3_mb25_punctuation as mb25

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
_WORKER_MODEL = None


def initialise_worker(training_texts):
    global _WORKER_MODEL
    _WORKER_MODEL = mb25.StructuralConstraintModel(training_texts)


def decode(query, mapping):
    return "".join(mapping[c] for c in query)


def score_candidate(query, mapping, model):
    text = decode(query, mapping)
    total, parts = model.score(text)
    return total, parts


def analyse_symbol_candidates(query, known, baseline_mapping, baseline_score,
                              baseline_parts, model, top_k):
    """Enumerate every legal one-symbol reassignment for each unknown symbol.

    If a candidate plaintext character is currently assigned to another unknown
    cipher symbol, the two assignments are swapped. If it is currently unused,
    the current symbol is reassigned to it. Known support assignments never move.
    """
    unknown = sorted(set(query) - set(known))
    owner = {p: c for c, p in baseline_mapping.items()}
    used_known = set(known.values())
    candidates_by_symbol = {c: [] for c in unknown}
    evaluations = 0

    for cipher_symbol in unknown:
        current_plain = baseline_mapping[cipher_symbol]
        for candidate_plain in mb25.ALPHABET:
            if candidate_plain == current_plain or candidate_plain in used_known:
                continue
            partner = owner.get(candidate_plain)
            candidate_mapping = dict(baseline_mapping)
            if partner is not None:
                if partner == cipher_symbol or partner in known:
                    continue
                candidate_mapping[cipher_symbol] = candidate_plain
                candidate_mapping[partner] = current_plain
                partner_label = repr(partner)
            else:
                candidate_mapping[cipher_symbol] = candidate_plain
                partner_label = None

            total, parts = score_candidate(query, candidate_mapping, model)
            evaluations += 1
            row = {
                "candidate_plaintext": ord(candidate_plain),
                "candidate_repr": repr(candidate_plain),
                "delta_total": total - baseline_score,
                "delta_components": {
                    name: parts[name] - baseline_parts[name]
                    for name in baseline_parts
                },
                "swap_partner_cipher_repr": partner_label,
                "uses_unassigned_plaintext": partner is None,
            }
            candidates_by_symbol[cipher_symbol].append(row)

    result = {}
    for c, rows in candidates_by_symbol.items():
        rows.sort(key=lambda r: r["delta_total"], reverse=True)
        current = baseline_mapping[c]
        current_row = {
            "candidate_plaintext": ord(current),
            "candidate_repr": repr(current),
            "delta_total": 0.0,
            "delta_components": {name: 0.0 for name in baseline_parts},
            "is_current_assignment": True,
            "swap_partner_cipher_repr": None,
            "uses_unassigned_plaintext": False,
        }
        ranked = [current_row] + rows
        ranked.sort(key=lambda r: r["delta_total"], reverse=True)
        current_rank = next(i + 1 for i, r in enumerate(ranked)
                            if r.get("is_current_assignment"))
        result[str(ord(c))] = {
            "cipher_repr": repr(c),
            "predicted_plaintext": ord(current),
            "predicted_plaintext_repr": repr(current),
            "candidate_count": len(rows) + 1,
            "current_assignment_rank_by_delta": current_rank,
            "top_candidates": ranked[:top_k],
            "best_alternative": rows[0] if rows else None,
        }
    return result, evaluations


def predict_episode(task):
    if _WORKER_MODEL is None:
        raise RuntimeError("Worker model not initialised")
    query = task["query_ciphertext"]
    known = mb25.build_known_mapping(task["support_ciphertext"],
                                     task["support_plaintext"])
    mapping, total, parts = mb25.optimise(
        query, known, _WORKER_MODEL, task["iterations"],
        task["restarts"], task["seed"])
    candidates, n_eval = analyse_symbol_candidates(
        query, known, mapping, total, parts, _WORKER_MODEL, task["top_k"])
    return {
        "episode_id": task["episode_id"],
        "mapping": {str(ord(c)): ord(p) for c, p in mapping.items()},
        "known_mapping": {str(ord(c)): ord(p) for c, p in known.items()},
        "prediction": decode(query, mapping),
        "query_ciphertext": query,
        "unseen_symbols": [ord(c) for c in sorted(set(query) - set(known))],
        "baseline_score": total,
        "baseline_components": parts,
        "candidate_evaluations": n_eval,
        "symbol_diagnostics": candidates,
        "bijection_valid": len(set(mapping.values())) == len(mapping),
    }


def true_mapping_from_query(cipher, plain):
    if len(cipher) != len(plain):
        raise ValueError("Query label length mismatch")
    out = {}
    for c, p in zip(cipher, plain):
        if c in out and out[c] != p:
            raise ValueError("Query truth violates monoalphabetic substitution")
        out[c] = p
    return out


def audit_after_labels(predictions, labels):
    """Evaluate true-candidate ranks only after prediction is complete."""
    summary = Counter()
    rows = []
    for item in predictions:
        truth_map = true_mapping_from_query(item["query_ciphertext"],
                                            labels[item["episode_id"]])
        for c_code in item["unseen_symbols"]:
            c = chr(c_code)
            true_plain = truth_map[c]
            diag = item["symbol_diagnostics"][str(c_code)]
            predicted = chr(item["mapping"][str(c_code)])
            candidates = diag["top_candidates"]
            all_count = diag["candidate_count"]
            # The current assignment is included as a candidate with delta zero.
            matching = next((i + 1 for i, r in enumerate(candidates)
                             if r["candidate_plaintext"] == ord(true_plain)), None)
            correct = predicted == true_plain
            summary["unseen_symbols"] += 1
            summary["correct_current_mapping"] += int(correct)
            summary["truth_in_reported_top_k"] += int(matching is not None)
            rows.append({
                "episode_id": item["episode_id"],
                "cipher_symbol": c_code,
                "predicted_plaintext": ord(predicted),
                "true_plaintext": ord(true_plain),
                "mapping_correct": correct,
                "true_candidate_rank_if_in_top_k": matching,
                "candidate_count": all_count,
            })
    n = summary["unseen_symbols"]
    return {
        "unseen_symbols": n,
        "correct_current_mapping": summary["correct_current_mapping"],
        "unseen_mapping_accuracy": summary["correct_current_mapping"] / max(1, n),
        "truth_in_reported_top_k": summary["truth_in_reported_top_k"],
        "top_k_recall": summary["truth_in_reported_top_k"] / max(1, n),
        "per_symbol": rows,
        "note": "Truth ranks are reported only when the true candidate appears in top_k; full candidate rank is not inferred from truncated output.",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=Path, default=DATA / "episodes.jsonl")
    ap.add_argument("--labels", type=Path, default=DATA / "query_labels.jsonl")
    ap.add_argument("--split", choices=("train", "validation", "test", "benchmark"), default="train")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--output", type=Path, default=DATA / "mb29_evidence_results.json")
    a = ap.parse_args()
    if min(a.workers, a.iterations, a.restarts, a.top_k) < 1:
        ap.error("workers, iterations, restarts and top-k must be positive")

    episodes = mb25.read_jsonl(a.episodes)
    training_texts = [r["support_plaintext"] for r in episodes if r["split"] == "train"]
    selected = [r for r in episodes if r["split"] == a.split]
    if a.limit:
        selected = selected[:a.limit]
    if not selected:
        raise ValueError("No episodes selected")
    tasks = [{
        "episode_id": r["episode_id"], "support_ciphertext": r["support_ciphertext"],
        "support_plaintext": r["support_plaintext"], "query_ciphertext": r["query_ciphertext"],
        "iterations": a.iterations, "restarts": a.restarts,
        "seed": a.seed, "top_k": a.top_k,
    } for r in selected]

    print("=" * 76)
    print("FLYCIPHER MB-2.9 — CONTEXTUAL EVIDENCE DIAGNOSTICS (NO REFINEMENT)")
    print("=" * 76)
    print(f"Split: {a.split} | episodes: {len(tasks)} | workers: {a.workers}")
    print("Phase 1: baseline prediction + legal one-symbol candidate diagnostics")
    predictions = []
    with ProcessPoolExecutor(max_workers=a.workers,
                             initializer=initialise_worker,
                             initargs=(training_texts,)) as pool:
        futures = {pool.submit(predict_episode, t): t["episode_id"] for t in tasks}
        for fut in as_completed(futures):
            item = fut.result()
            predictions.append(item)
            print(f"{item['episode_id']}: symbols={len(item['unseen_symbols'])}, "
                  f"candidate evaluations={item['candidate_evaluations']}, "
                  f"bijection={item['bijection_valid']}")
    predictions.sort(key=lambda x: x["episode_id"])

    print("\nPhase 2: labels loaded after every prediction/diagnostic is complete")
    label_rows = mb25.read_jsonl(a.labels)
    labels = {r["episode_id"]: r["query_plaintext"] for r in label_rows}
    audit = audit_after_labels(predictions, labels)
    print(f"Unseen mapping accuracy: {audit['unseen_mapping_accuracy']:.4%}")
    print(f"True candidate in reported top-{a.top_k}: {audit['top_k_recall']:.4%}")

    output = {
        "model": "FlyCipher MB-2.9 Contextual Evidence Diagnostics",
        "baseline": "MB-2.5 unchanged optimiser and scoring model",
        "split": a.split, "workers": a.workers,
        "iterations": a.iterations, "restarts": a.restarts,
        "top_k": a.top_k,
        "prediction_labels_separated": True,
        "support_mappings_fixed": True,
        "global_bijection_preserved": True,
        "diagnostic_only_no_mapping_refinement": True,
        "episodes": len(predictions),
        "audit": audit,
        "predictions": predictions,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved: {a.output}")

if __name__ == "__main__":
    main()
