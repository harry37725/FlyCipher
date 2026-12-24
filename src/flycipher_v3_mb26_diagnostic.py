#!/usr/bin/env python3
"""FlyCipher V3 — MB-2.6 diagnostic audit for MB-2.5.

Reads completed MB-2.5 predictions first. Only then loads query labels.
It does not retrain, optimise, or modify any prediction. It measures:
  * unseen-symbol error concentration (symbol-count and character-weighted)
  * conditional candidate ranking under the MB-2.5 scoring objective
  * score margin / confidence for the selected candidate
  * whether the true mapping scores above the selected mapping when one
    unseen symbol is changed in isolation (an unconstrained diagnostic)

Important: isolated candidate substitutions do not preserve the global
bijection. This is an objective diagnostic, not a valid alternative key.
"""
from __future__ import annotations

import argparse
import csv
import json
import string
from collections import Counter, defaultdict
from pathlib import Path

import flycipher_v3_mb25_punctuation as mb25


def read_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def decode_mapping(raw):
    return {chr(int(k)): chr(int(v)) for k, v in raw.items()}


def category(c: str) -> str:
    return mb25.character_class(c)


def build_true_mapping(cipher: str, plain: str, episode_id: str):
    if len(cipher) != len(plain):
        raise ValueError(f"{episode_id}: query ciphertext/plaintext length mismatch")
    mapping = {}
    reverse = {}
    for c, p in zip(cipher, plain):
        if c in mapping and mapping[c] != p:
            raise ValueError(f"{episode_id}: query truth violates substitution consistency")
        if p in reverse and reverse[p] != c:
            raise ValueError(f"{episode_id}: query truth violates bijection")
        mapping[c] = p
        reverse[p] = c
    return mapping


def candidate_pool(model, fixed_plain, predicted_char, true_char, limit):
    """Candidate shortlist: frequent support chars + punctuation/whitespace + truth/prediction."""
    frequent = [c for c, _ in model.char_unigrams.most_common(limit)]
    structural = list(string.punctuation) + [" ", "\n", "\r", "\t"]
    # Keep ASCII digits in the shortlist as they are meaningful plaintext symbols.
    structural += list("0123456789")
    ordered = []
    seen = set(fixed_plain)
    for c in frequent + structural + [predicted_char, true_char]:
        if c in mb25.ALPHABET and c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


def score_single_symbol_candidates(query, decoded, cipher_char, candidates, model):
    positions = [i for i, c in enumerate(query) if c == cipher_char]
    scored = []
    for plain_char in candidates:
        trial = list(decoded)
        for pos in positions:
            trial[pos] = plain_char
        score, parts = model.score("".join(trial))
        scored.append((plain_char, score, parts))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def main():
    parser = argparse.ArgumentParser(description="Audit MB-2.5 errors, candidate rankings and score margins")
    parser.add_argument("--episodes", type=Path, default=mb25.DATA / "episodes.jsonl")
    parser.add_argument("--labels", type=Path, default=mb25.DATA / "query_labels.jsonl")
    parser.add_argument("--results", type=Path, default=mb25.DATA / "mb25_punctuation_results.json")
    parser.add_argument("--limit", type=int, default=0, help="Limit episodes after filtering; 0 means all")
    parser.add_argument("--candidate-limit", type=int, default=16,
                        help="Number of frequent support characters added to the candidate shortlist")
    parser.add_argument("--output", type=Path, default=mb25.DATA / "mb26_diagnostic_report.json")
    parser.add_argument("--csv", type=Path, default=mb25.DATA / "mb26_symbol_diagnostics.csv")
    args = parser.parse_args()

    if args.candidate_limit < 1:
        parser.error("--candidate-limit must be positive")

    # PHASE 1: load only model predictions and episode support/query ciphertext.
    if not args.results.exists():
        raise FileNotFoundError(f"MB-2.5 results not found: {args.results}")
    results_doc = json.loads(args.results.read_text(encoding="utf-8"))
    predictions = results_doc.get("predictions", [])
    if not predictions:
        raise ValueError("No predictions found in MB-2.5 results JSON")

    episodes = read_jsonl(args.episodes)
    episode_by_id = {row["episode_id"]: row for row in episodes}
    predictions = [p for p in predictions if p["episode_id"] in episode_by_id]
    if args.limit:
        predictions = predictions[:args.limit]
    if not predictions:
        raise ValueError("No matching episodes selected")

    train_texts = [r["support_plaintext"] for r in episodes if r["split"] == "train"]
    model = mb25.StructuralConstraintModel(train_texts)

    print("=" * 78)
    print("FLYCIPHER MB-2.6 — MB-2.5 DIAGNOSTIC AUDIT")
    print("=" * 78)
    print(f"Episodes selected: {len(predictions)}")
    print(f"Candidate shortlist: support top {args.candidate_limit} + punctuation + whitespace + digits + oracle truth")
    print("Phase 1 complete: loaded predictions and support corpus.")

    # PHASE 2: only now load query labels. They are used strictly for evaluation.
    labels = {r["episode_id"]: r["query_plaintext"] for r in read_jsonl(args.labels)}
    print("Phase 2: query labels loaded for post-prediction diagnostics only.")

    symbol_rows = []
    episode_rows = []
    category_errors = Counter()
    category_error_symbols = Counter()
    confusion = Counter()
    overall_chars = overall_correct = 0
    unseen_chars = unseen_correct = 0
    unseen_symbols = unseen_symbol_correct = 0
    wrong_symbol_count = 0
    true_beats_pred = pred_beats_true = near_ties = 0
    true_rank_values = []
    margins = []
    selected_margins = []

    for pred_item in predictions:
        eid = pred_item["episode_id"]
        if eid not in labels:
            raise KeyError(f"No query label for {eid}")
        row = episode_by_id[eid]
        query = row["query_ciphertext"]
        truth = labels[eid]
        predicted = pred_item["prediction"]
        if len(query) != len(truth) or len(query) != len(predicted):
            raise ValueError(f"{eid}: query/prediction/truth lengths differ")

        known = mb25.build_known_mapping(row["support_ciphertext"], row["support_plaintext"])
        pred_mapping = decode_mapping(pred_item["mapping"])
        true_mapping = build_true_mapping(query, truth, eid)
        decoded = list(predicted)
        unseen_chars_mask = [c not in known for c in query]

        n_correct = sum(a == b for a, b in zip(predicted, truth))
        u_total = sum(unseen_chars_mask)
        u_correct = sum(a == b for a, b, u in zip(predicted, truth, unseen_chars_mask) if u)
        overall_chars += len(truth)
        overall_correct += n_correct
        unseen_chars += u_total
        unseen_correct += u_correct

        episode_wrong = 0
        episode_unseen_symbols = 0
        episode_correct_symbols = 0
        for cipher_char in sorted(set(query) - set(known)):
            predicted_char = pred_mapping[cipher_char]
            true_char = true_mapping[cipher_char]
            positions = [i for i, c in enumerate(query) if c == cipher_char]
            occurrences = len(positions)
            is_correct = predicted_char == true_char
            unseen_symbols += 1
            episode_unseen_symbols += 1
            if is_correct:
                unseen_symbol_correct += 1
                episode_correct_symbols += 1
                continue

            wrong_symbol_count += 1
            episode_wrong += 1
            true_category = category(true_char)
            pred_category = category(predicted_char)
            category_errors[true_category] += occurrences
            category_error_symbols[true_category] += 1
            confusion[(true_char, predicted_char)] += occurrences

            candidates = candidate_pool(
                model, set(known.values()), predicted_char, true_char, args.candidate_limit
            )
            ranked = score_single_symbol_candidates(query, decoded, cipher_char, candidates, model)
            rank_by_char = {char: rank + 1 for rank, (char, _, _) in enumerate(ranked)}
            score_by_char = {char: score for char, score, _ in ranked}
            actual_rank = rank_by_char[true_char]
            predicted_rank = rank_by_char[predicted_char]
            top_char, top_score, _ = ranked[0]
            second_score = ranked[1][1] if len(ranked) > 1 else top_score
            margin = top_score - second_score
            actual_score = score_by_char[true_char]
            predicted_score = score_by_char[predicted_char]
            best_alternative_score = max(
                score for char, score, _ in ranked if char != predicted_char
            ) if len(ranked) > 1 else predicted_score
            selected_margin = predicted_score - best_alternative_score
            delta = actual_score - predicted_score
            if delta > 1e-10:
                true_beats_pred += 1
                diagnosis = "SCORING_FAVOURS_TRUTH_IN_ISOLATION"
            elif delta < -1e-10:
                pred_beats_true += 1
                diagnosis = "SCORING_FAVOURS_PREDICTION_IN_ISOLATION"
            else:
                near_ties += 1
                diagnosis = "NEAR_TIE_IN_ISOLATION"

            true_rank_values.append(actual_rank)
            margins.append(margin)
            selected_margins.append(selected_margin)
            symbol_rows.append({
                "episode_id": eid,
                "cipher_symbol": cipher_char,
                "cipher_code": ord(cipher_char),
                "predicted_plaintext": predicted_char,
                "predicted_code": ord(predicted_char),
                "actual_plaintext": true_char,
                "actual_code": ord(true_char),
                "occurrences": occurrences,
                "actual_category": true_category,
                "predicted_category": pred_category,
                "actual_candidate_rank": actual_rank,
                "predicted_candidate_rank": predicted_rank,
                "candidate_pool_size": len(ranked),
                "best_candidate": top_char,
                "best_candidate_score": top_score,
                "best_vs_second_candidate_margin": margin,
                "selected_vs_best_alternative_margin": selected_margin,
                "actual_candidate_score": actual_score,
                "predicted_candidate_score": predicted_score,
                "actual_minus_predicted_score": delta,
                "isolated_diagnosis": diagnosis,
            })

        episode_rows.append({
            "episode_id": eid,
            "characters": len(truth),
            "character_accuracy": n_correct / max(1, len(truth)),
            "unseen_characters": u_total,
            "unseen_character_accuracy": u_correct / max(1, u_total),
            "unseen_symbols": episode_unseen_symbols,
            "correct_unseen_symbols": episode_correct_symbols,
            "incorrect_unseen_symbols": episode_wrong,
            "exact_plaintext": predicted == truth,
        })
        print(f"Audited {eid}: unseen symbol errors={episode_wrong}/{episode_unseen_symbols}, unseen-char accuracy={u_correct / max(1, u_total):.2%}")

    total_unseen_symbols = unseen_symbols
    report = {
        "model": "FlyCipher MB-2.6 diagnostic audit of MB-2.5",
        "prediction_file": str(args.results),
        "episodes": len(episode_rows),
        "candidate_method": "single-symbol replacement against current decoded query; shortlist contains frequent support characters, all ASCII punctuation, whitespace, digits, predicted character, and oracle true character",
        "important_limitation": "Candidate substitutions are scored independently and do not preserve the global bijection. These ranks diagnose the scoring objective locally; they are not valid alternative substitution keys.",
        "query_labels_used_only_after_predictions": True,
        "overall_character_accuracy": overall_correct / max(1, overall_chars),
        "unseen_character_accuracy": unseen_correct / max(1, unseen_chars),
        "unseen_characters": unseen_chars,
        "unseen_symbol_mapping_accuracy": unseen_symbol_correct / max(1, total_unseen_symbols),
        "unseen_symbols": total_unseen_symbols,
        "incorrect_unseen_symbols": wrong_symbol_count,
        "candidate_diagnostic": {
            "incorrect_symbols_scored": len(symbol_rows),
            "mean_true_candidate_rank": (sum(true_rank_values) / len(true_rank_values) if true_rank_values else None),
            "median_true_candidate_rank": (sorted(true_rank_values)[len(true_rank_values)//2] if true_rank_values else None),
            "true_candidate_rank_1_count": sum(r == 1 for r in true_rank_values),
            "true_candidate_rank_top_3_count": sum(r <= 3 for r in true_rank_values),
            "true_scores_above_predicted_in_isolation": true_beats_pred,
            "predicted_scores_above_true_in_isolation": pred_beats_true,
            "near_ties": near_ties,
            "mean_best_vs_second_margin": (sum(margins) / len(margins) if margins else None),
            "mean_selected_vs_best_alternative_margin": (sum(selected_margins) / len(selected_margins) if selected_margins else None),
            "selected_mapping_rank_1_count": sum(r["predicted_candidate_rank"] == 1 for r in symbol_rows),
        },
        "error_occurrences_by_actual_character_class": dict(category_errors),
        "error_symbol_count_by_actual_character_class": dict(category_error_symbols),
        "most_common_wrong_character_mappings": [
            {"actual": a, "predicted": p, "occurrences": n}
            for (a, p), n in confusion.most_common(30)
        ],
        "per_episode": episode_rows,
        "per_symbol": symbol_rows,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    if symbol_rows:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(symbol_rows[0].keys()))
            writer.writeheader()
            writer.writerows(symbol_rows)

    diag = report["candidate_diagnostic"]
    print("\n" + "=" * 78)
    print("MB-2.6 DIAGNOSTIC SUMMARY")
    print("=" * 78)
    print(f"Episodes: {len(episode_rows)}")
    print(f"Overall character accuracy: {report['overall_character_accuracy']:.2%}")
    print(f"Unseen character accuracy:  {report['unseen_character_accuracy']:.2%}")
    print(f"Unseen mapping accuracy:    {report['unseen_symbol_mapping_accuracy']:.2%}")
    print(f"Incorrect unseen symbols:   {wrong_symbol_count}/{total_unseen_symbols}")
    print(f"Mean true candidate rank:   {diag['mean_true_candidate_rank']}")
    print(f"Selected mapping ranked #1:  {diag['selected_mapping_rank_1_count']}/{len(symbol_rows)}")
    print(f"Mean selected-vs-alternative margin: {diag['mean_selected_vs_best_alternative_margin']}")
    print(f"True candidate ranked #1:   {diag['true_candidate_rank_1_count']}/{len(symbol_rows)}")
    print(f"True candidate in top 3:    {diag['true_candidate_rank_top_3_count']}/{len(symbol_rows)}")
    print(f"Truth scores above prediction (isolated): {true_beats_pred}")
    print(f"Prediction scores above truth (isolated): {pred_beats_true}")
    print(f"Near ties: {near_ties}")
    print("\nLargest error classes (by affected characters):")
    for cls, count in category_errors.most_common(10):
        print(f"  {cls:<20} {count}")
    print("\nMost common wrong mappings:")
    for item in report["most_common_wrong_character_mappings"][:12]:
        print(f"  {item['actual']!r} -> {item['predicted']!r}: {item['occurrences']} occurrences")
    print(f"\nJSON report: {args.output}")
    print(f"CSV report:  {args.csv}")


if __name__ == "__main__":
    main()
