#!/usr/bin/env python3
"""
FlyCipher MB-3.2 — Parallel Punctuation Oracle Diagnostics

Uses frozen MB-3.0 predictions.
Query labels are used only for post-prediction oracle diagnostics.

Parallelism:
- Episode-level ProcessPoolExecutor.
- Default 4 workers.
- Configurable with --workers.
- No nested parallelism.
- Deterministic result ordering.
- No model training or optimisation.
"""

import os

# Prevent numerical-library thread oversubscription.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import argparse
import json
import string

from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

DEFAULT_RESULTS = DATA / "mb30_global_assignment_results.json"
DEFAULT_EPISODES = DATA / "episodes.jsonl"
DEFAULT_LABELS = DATA / "query_labels.jsonl"
DEFAULT_OUTPUT = DATA / "mb32_punctuation_oracle_results.json"

PUNCTUATION = set(string.punctuation)

GROUPS = {
    "period_only": {"."},
    "newline_only": {"\n"},
    "punctuation_all": PUNCTUATION,
    "punctuation_and_newline": PUNCTUATION | {"\n", "\r"},
}


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return rows


def decode(ciphertext, mapping):
    return "".join(
        chr(mapping[ord(c)]) if ord(c) in mapping else "\ufffd"
        for c in ciphertext
    )


def derive_true_mapping(ciphertext, plaintext):
    if len(ciphertext) != len(plaintext):
        raise ValueError("Ciphertext/plaintext length mismatch")

    mapping = {}
    reverse = {}

    for c, p in zip(ciphertext, plaintext):
        ci, pi = ord(c), ord(p)

        if ci in mapping and mapping[ci] != pi:
            raise ValueError("Inconsistent true cipher mapping")

        if pi in reverse and reverse[pi] != ci:
            raise ValueError("True mapping is not bijective")

        mapping[ci] = pi
        reverse[pi] = ci

    return mapping


def apply_oracle_group(predicted_mapping, true_mapping, target_chars):
    """
    Apply all selected oracle corrections simultaneously.

    Preserve injectivity while avoiding sequential swaps that could
    accidentally undo a previously corrected target mapping.
    """
    original = dict(predicted_mapping)
    result = dict(original)

    targets = {
        cipher: plain
        for cipher, plain in true_mapping.items()
        if chr(plain) in target_chars
        and cipher in original
        and original[cipher] != plain
    }

    if not targets:
        return result

    target_ciphers = set(targets)
    desired_values = set(targets.values())

    reverse = {
        plain: cipher
        for cipher, plain in original.items()
    }

    # Find non-target symbols displaced by the desired assignments.
    displaced_owners = []

    for desired_plain in targets.values():
        owner = reverse.get(desired_plain)

        if owner is not None and owner not in target_ciphers:
            displaced_owners.append(owner)

    # Values released by target symbols that are not needed by
    # any of the target assignments.
    released_values = [
        original[cipher]
        for cipher in sorted(target_ciphers)
        if original[cipher] not in desired_values
    ]

    if len(displaced_owners) > len(released_values):
        raise ValueError(
            "Oracle reassignment has insufficient released values "
            "to preserve bijection"
        )

    # Apply the complete target assignment.
    for cipher, plain in targets.items():
        result[cipher] = plain

    # Reassign displaced non-target owners to released values.
    for cipher, plain in zip(
        sorted(displaced_owners),
        released_values,
    ):
        result[cipher] = plain

    values = list(result.values())

    if len(values) != len(set(values)):
        raise ValueError("Oracle intervention broke bijection")

    # Explicitly verify every requested target.
    for cipher, plain in targets.items():
        if result[cipher] != plain:
            raise ValueError("Oracle target correction was not retained")

    return result


def mapping_metrics(predicted_mapping, true_mapping, unknown_symbols):
    correct = sum(
        predicted_mapping.get(c) == true_mapping.get(c)
        for c in unknown_symbols
    )

    total = len(unknown_symbols)

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else None,
    }


def character_metrics(prediction, truth):
    if len(prediction) != len(truth):
        raise ValueError("Prediction/truth length mismatch")

    correct = sum(
        a == b for a, b in zip(prediction, truth)
    )

    return {
        "correct": correct,
        "total": len(truth),
        "accuracy": correct / len(truth) if truth else None,
        "exact": prediction == truth,
    }


def printable(ch):
    if ch == "\n":
        return r"\n"
    if ch == "\r":
        return r"\r"
    if ch == "\t":
        return r"\t"
    if ch == " ":
        return "<SPACE>"
    if ord(ch) < 32 or ord(ch) == 127:
        return f"U+{ord(ch):04X}"

    return ch


def process_episode(task):
    """
    Independent worker task.

    All episode-level calculations occur inside this function.
    Workers return results; only the parent aggregates them.
    """
    episode_id, pred_row, episode, truth = task

    ciphertext = pred_row["query_ciphertext"]

    if len(ciphertext) != len(truth):
        raise ValueError(
            f"{episode_id}: ciphertext and label lengths differ"
        )

    true_mapping = derive_true_mapping(ciphertext, truth)

    known_mapping = {}

    for c, p in zip(
        episode["support_ciphertext"],
        episode["support_plaintext"],
    ):
        ci, pi = ord(c), ord(p)

        if ci in known_mapping and known_mapping[ci] != pi:
            raise ValueError(
                f"{episode_id}: inconsistent support mapping"
            )

        known_mapping[ci] = pi

    predicted_mapping = {
        int(k): int(v)
        for k, v in pred_row["mapping"].items()
    }

    unknown_symbols = set(true_mapping) - set(known_mapping)

    missing = unknown_symbols - set(predicted_mapping)

    if missing:
        raise ValueError(
            f"{episode_id}: MB-3.0 mapping missing "
            f"{len(missing)} query symbols"
        )

    baseline_prediction = decode(
        ciphertext,
        predicted_mapping,
    )

    baseline_chars = character_metrics(
        baseline_prediction,
        truth,
    )

    baseline_map = mapping_metrics(
        predicted_mapping,
        true_mapping,
        unknown_symbols,
    )

    scenario_data = {
        "baseline": {
            "characters": baseline_chars,
            "mapping": baseline_map,
        }
    }

    for scenario, target_chars in GROUPS.items():
        oracle_mapping = apply_oracle_group(
            predicted_mapping,
            true_mapping,
            target_chars,
        )

        oracle_prediction = decode(
            ciphertext,
            oracle_mapping,
        )

        scenario_data[scenario] = {
            "characters": character_metrics(
                oracle_prediction,
                truth,
            ),
            "mapping": mapping_metrics(
                oracle_mapping,
                true_mapping,
                unknown_symbols,
            ),
        }

    punctuation_errors = Counter()
    wrong_assignments = Counter()

    for cipher_symbol in unknown_symbols:
        true_plain = chr(true_mapping[cipher_symbol])
        predicted_plain = chr(predicted_mapping[cipher_symbol])

        if true_plain in PUNCTUATION or true_plain in {"\n", "\r"}:
            if true_plain != predicted_plain:
                punctuation_errors[
                    printable(true_plain)
                ] += 1

                wrong_assignments[
                    (
                        printable(true_plain),
                        printable(predicted_plain),
                    )
                ] += 1

    return {
        "episode_id": episode_id,
        "unknown_symbols": len(unknown_symbols),
        "scenarios": scenario_data,
        "punctuation_errors": dict(punctuation_errors),
        "wrong_assignments": [
            {
                "true_symbol": true_symbol,
                "predicted_symbol": predicted_symbol,
                "count": count,
            }
            for (true_symbol, predicted_symbol), count
            in wrong_assignments.items()
        ],
    }


def aggregate_results(episode_reports):
    scenario_names = ["baseline"] + list(GROUPS)

    aggregate = {
        name: {
            "characters_correct": 0,
            "characters_total": 0,
            "mapping_correct": 0,
            "mapping_total": 0,
            "exact_episodes": 0,
            "episodes": 0,
        }
        for name in scenario_names
    }

    punctuation_errors = Counter()
    wrong_assignments = Counter()

    for report in episode_reports:
        for scenario, data in report["scenarios"].items():
            chars = data["characters"]
            maps = data["mapping"]

            a = aggregate[scenario]

            a["characters_correct"] += chars["correct"]
            a["characters_total"] += chars["total"]
            a["mapping_correct"] += maps["correct"]
            a["mapping_total"] += maps["total"]
            a["exact_episodes"] += int(chars["exact"])
            a["episodes"] += 1

        punctuation_errors.update(
            report["punctuation_errors"]
        )

        for item in report["wrong_assignments"]:
            wrong_assignments[
                (
                    item["true_symbol"],
                    item["predicted_symbol"],
                )
            ] += item["count"]

    summary = {}

    for scenario, a in aggregate.items():
        summary[scenario] = {
            "character_accuracy": (
                a["characters_correct"] / a["characters_total"]
                if a["characters_total"] else None
            ),
            "unseen_mapping_accuracy": (
                a["mapping_correct"] / a["mapping_total"]
                if a["mapping_total"] else None
            ),
            "exact_plaintext_episodes": a["exact_episodes"],
            "episodes": a["episodes"],
            "characters_correct": a["characters_correct"],
            "characters_total": a["characters_total"],
            "unseen_mappings_correct": a["mapping_correct"],
            "unseen_mappings_total": a["mapping_total"],
        }

    baseline = summary["baseline"]

    for scenario in GROUPS:
        summary[scenario]["character_gain_vs_baseline"] = (
            summary[scenario]["character_accuracy"]
            - baseline["character_accuracy"]
        )

        summary[scenario]["mapping_gain_vs_baseline"] = (
            summary[scenario]["unseen_mapping_accuracy"]
            - baseline["unseen_mapping_accuracy"]
        )

    return summary, punctuation_errors, wrong_assignments


def main():
    parser = argparse.ArgumentParser(
        description="Parallel MB-3.2 punctuation oracle diagnostics"
    )

    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    print("=" * 76)
    print("FLYCIPHER MB-3.2 — PARALLEL PUNCTUATION ORACLE DIAGNOSTICS")
    print("=" * 76)

    print(f"Workers: {args.workers}")

    results = read_json(args.results)
    episodes = read_jsonl(args.episodes)

    # Validate the top-level MB-3.0 split metadata.
    stored_split = results.get("split")

    if stored_split != args.split:
        raise ValueError(
            f"Split mismatch: results contain {stored_split!r}, "
            f"but --split requested {args.split!r}"
        )

    # Predictions are frozen and read before labels.
    predictions = {
        row["episode_id"]: row
        for row in results["predictions"]
    }

    selected_episodes = {
        row["episode_id"]: row
        for row in episodes
        if row["split"] == args.split
    }

    if not predictions:
        raise ValueError("No frozen predictions found")

    missing_episodes = set(predictions) - set(selected_episodes)

    if missing_episodes:
        raise ValueError(
            f"{len(missing_episodes)} predictions have no matching episode"
        )

    # Labels are deliberately loaded after frozen predictions.
    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in read_jsonl(args.labels)
    }

    missing_labels = set(predictions) - set(labels)

    if missing_labels:
        raise ValueError(
            f"{len(missing_labels)} frozen predictions have no query labels"
        )

    tasks = [
        (
            episode_id,
            predictions[episode_id],
            selected_episodes[episode_id],
            labels[episode_id],
        )
        for episode_id in sorted(predictions)
    ]

    print(f"Episodes: {len(tasks)}")
    print("Launching episode-level workers...")

    if args.workers == 1:
        episode_reports = [
            process_episode(task)
            for task in tasks
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:
            episode_reports = list(
                executor.map(
                    process_episode,
                    tasks,
                    chunksize=1,
                )
            )

    # executor.map preserves input ordering.
    episode_reports.sort(
        key=lambda row: row["episode_id"]
    )

    print("All episode diagnostics completed.")

    summary, punctuation_errors, wrong_assignments = (
        aggregate_results(episode_reports)
    )

    output = {
        "model": "FlyCipher MB-3.2 Punctuation Oracle Diagnostics",
        "split": args.split,
        "workers": args.workers,
        "parallelism": "episode_level",
        "source_results": str(args.results),
        "oracle_labels_used_after_frozen_predictions": True,
        "oracle_interventions_preserve_bijection": True,
        "scenarios": summary,
        "punctuation_errors_by_true_symbol": dict(
            punctuation_errors.most_common()
        ),
        "most_common_wrong_punctuation_mappings": [
            {
                "true_symbol": true_symbol,
                "predicted_symbol": predicted_symbol,
                "episodes": count,
            }
            for (true_symbol, predicted_symbol), count
            in wrong_assignments.most_common(30)
        ],
        "per_episode": episode_reports,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=True,
        )

    print("\nORACLE EXPERIMENT SUMMARY")
    print("-" * 76)

    for scenario, metrics in summary.items():
        print(f"\n{scenario.upper()}")

        print(
            f"  Character accuracy:       "
            f"{metrics['character_accuracy'] * 100:.3f}%"
        )

        print(
            f"  Unseen mapping accuracy:  "
            f"{metrics['unseen_mapping_accuracy'] * 100:.3f}%"
        )

        print(
            f"  Exact plaintext episodes: "
            f"{metrics['exact_plaintext_episodes']}/"
            f"{metrics['episodes']}"
        )

        if scenario != "baseline":
            print(
                f"  Character gain:           "
                f"{metrics['character_gain_vs_baseline'] * 100:+.3f} pp"
            )

            print(
                f"  Mapping gain:             "
                f"{metrics['mapping_gain_vs_baseline'] * 100:+.3f} pp"
            )

    print("\nPUNCTUATION ERRORS BY TRUE SYMBOL")
    print("-" * 76)

    for symbol, count in punctuation_errors.most_common():
        print(f"  {symbol:12s} {count:5d}")

    print("\nMOST COMMON WRONG PUNCTUATION MAPPINGS")
    print("-" * 76)

    for (true_symbol, predicted_symbol), count in (
        wrong_assignments.most_common(15)
    ):
        print(
            f"  {true_symbol:12s} -> {predicted_symbol:12s} "
            f"{count:4d} occurrences"
        )

    print("\nSaved:", args.output)
    print("=" * 76)


if __name__ == "__main__":
    main()
