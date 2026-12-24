#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/flycipher_v3"

RESULTS = DATA / "mb22_word_guided_results.json"
EPISODES = DATA / "episodes.jsonl"
LABELS = DATA / "query_labels.jsonl"
OUTPUT = DATA / "mb221_mapping_audit.json"


def load_jsonl(path):
    records = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                records[item["episode_id"]] = item
    return records


def main():
    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    episodes = load_jsonl(EPISODES)
    labels = load_jsonl(LABELS)

    aggregate = Counter()
    reports = []

    print("=" * 75)
    print("FLYCIPHER V3 — MB-2.2.1 MAPPING RECOVERY AUDIT")
    print("=" * 75)
    print("Predictions:", len(results["predictions"]))
    print("Query labels are used only for post-prediction evaluation.")

    for item in results["predictions"]:
        eid = item["episode_id"]
        episode = episodes[eid]

        cipher = episode["query_ciphertext"]
        truth = labels[eid]["query_plaintext"]
        prediction = item["prediction"]
        direct = item.get("direct_prediction", "")

        if not (len(cipher) == len(truth) == len(prediction)):
            raise ValueError(
                f"{eid}: length mismatch: "
                f"cipher={len(cipher)}, truth={len(truth)}, "
                f"prediction={len(prediction)}"
            )

        support_cipher = episode["support_ciphertext"]
        support_plain = episode["support_plaintext"]

        support_map = dict(zip(support_cipher, support_plain))

        # Reconstruct true and predicted mappings from aligned text.
        true_map = {}
        predicted_outputs = defaultdict(Counter)

        for c, p in zip(cipher, truth):
            if c in true_map and true_map[c] != p:
                raise ValueError(f"{eid}: invalid true substitution mapping")
            true_map[c] = p

        for c, p in zip(cipher, prediction):
            predicted_outputs[c][p] += 1

        predicted_map = {
            c: counts.most_common(1)[0][0]
            for c, counts in predicted_outputs.items()
        }

        frequencies = Counter(cipher)
        query_symbols = set(cipher)
        known = query_symbols.intersection(support_map)
        unseen = query_symbols.difference(support_map)

        known_correct = sum(
            predicted_map[c] == true_map[c] for c in known
        )
        unseen_correct = sum(
            predicted_map[c] == true_map[c] for c in unseen
        )

        known_chars = sum(frequencies[c] for c in known)
        unseen_chars = sum(frequencies[c] for c in unseen)

        known_char_correct = sum(
            frequencies[c] for c in known
            if predicted_map[c] == true_map[c]
        )
        unseen_char_correct = sum(
            frequencies[c] for c in unseen
            if predicted_map[c] == true_map[c]
        )

        char_correct = sum(a == b for a, b in zip(prediction, truth))
        direct_correct = (
            sum(a == b for a, b in zip(direct, truth))
            if len(direct) == len(truth) else None
        )

        inconsistent = {
            c: dict(counts)
            for c, counts in predicted_outputs.items()
            if len(counts) > 1
        }

        output_counts = Counter(predicted_map.values())
        duplicate_outputs = {
            p: [c for c in query_symbols if predicted_map[c] == p]
            for p, count in output_counts.items()
            if count > 1
        }

        wrong = []
        for c in sorted(query_symbols, key=lambda x: -frequencies[x]):
            if predicted_map[c] != true_map[c]:
                wrong.append({
                    "cipher": repr(c),
                    "predicted": repr(predicted_map[c]),
                    "actual": repr(true_map[c]),
                    "occurrences": frequencies[c],
                    "unseen": c in unseen,
                    "prediction_consistency": (
                        predicted_outputs[c][predicted_map[c]]
                        / frequencies[c]
                    )
                })

        report = {
            "episode_id": eid,
            "characters": len(cipher),
            "symbols": len(query_symbols),
            "known_mapping_correct": known_correct,
            "known_mapping_total": len(known),
            "unseen_mapping_correct": unseen_correct,
            "unseen_mapping_total": len(unseen),
            "known_character_correct": known_char_correct,
            "known_characters": known_chars,
            "unseen_character_correct": unseen_char_correct,
            "unseen_characters": unseen_chars,
            "character_correct": char_correct,
            "overall_character_accuracy": char_correct / len(truth),
            "direct_lookup_accuracy": (
                direct_correct / len(truth)
                if direct_correct is not None else None
            ),
            "mapping_exact": known_correct + unseen_correct == len(query_symbols),
            "exact_plaintext": prediction == truth,
            "bijective": not duplicate_outputs,
            "duplicate_outputs": {
                repr(k): [repr(c) for c in v]
                for k, v in duplicate_outputs.items()
            },
            "inconsistent_symbols": {
                repr(k): {repr(pk): n for pk, n in v.items()}
                for k, v in inconsistent.items()
            },
            "wrong_symbols": wrong
        }

        reports.append(report)

        aggregate["episodes"] += 1
        aggregate["characters"] += len(cipher)
        aggregate["char_correct"] += char_correct
        aggregate["symbols"] += len(query_symbols)
        aggregate["known_symbols"] += len(known)
        aggregate["known_correct"] += known_correct
        aggregate["unseen_symbols"] += len(unseen)
        aggregate["unseen_correct"] += unseen_correct
        aggregate["known_chars"] += known_chars
        aggregate["known_char_correct"] += known_char_correct
        aggregate["unseen_chars"] += unseen_chars
        aggregate["unseen_char_correct"] += unseen_char_correct
        aggregate["mapping_exact"] += int(report["mapping_exact"])
        aggregate["exact"] += int(report["exact_plaintext"])
        aggregate["bijective"] += int(report["bijective"])
        aggregate["inconsistent"] += int(bool(inconsistent))

        print(f"\n{eid}")
        print(f"  Overall character accuracy: {char_correct / len(truth):.2%}")
        print(f"  Known mappings:             {known_correct}/{len(known)}")
        print(f"  Unseen mappings:            {unseen_correct}/{len(unseen)}")
        if unseen_chars:
            print(
                f"  Unseen character accuracy:  "
                f"{unseen_char_correct / unseen_chars:.2%}"
            )
        print(
            f"  All mappings correct:       "
            f"{known_correct + unseen_correct}/{len(query_symbols)}"
        )
        print(f"  Bijection valid:             {'YES' if not duplicate_outputs else 'NO'}")
        print(f"  Inconsistent symbols:        {len(inconsistent)}")
        print(f"  Exact plaintext:             {'YES' if prediction == truth else 'NO'}")

        if wrong:
            print("  Incorrect symbol mappings:")
            for w in wrong[:15]:
                status = "UNSEEN" if w["unseen"] else "KNOWN"
                print(
                    f"    {w['cipher']} -> {w['predicted']} "
                    f"(actual {w['actual']}, "
                    f"occurrences={w['occurrences']}, {status})"
                )

    print("\n" + "=" * 75)
    print("AGGREGATE RESULTS")
    print("=" * 75)

    def pct(n, d):
        return f"{100 * n / d:.2f}%" if d else "N/A"

    print("Episodes:", aggregate["episodes"])
    print("Overall character accuracy:",
          pct(aggregate["char_correct"], aggregate["characters"]))
    print("Known mapping accuracy:",
          pct(aggregate["known_correct"], aggregate["known_symbols"]))
    print("Unseen mapping accuracy:",
          pct(aggregate["unseen_correct"], aggregate["unseen_symbols"]))
    print("Known character accuracy:",
          pct(aggregate["known_char_correct"], aggregate["known_chars"]))
    print("Unseen character accuracy:",
          pct(aggregate["unseen_char_correct"], aggregate["unseen_chars"]))
    print("All-symbol mapping accuracy:",
          pct(aggregate["known_correct"] + aggregate["unseen_correct"],
              aggregate["symbols"]))
    print("Bijection-valid episodes:",
          f"{aggregate['bijective']}/{aggregate['episodes']}")
    print("Episodes with inconsistent mappings:", aggregate["inconsistent"])
    print("Exact plaintext recoveries:",
          f"{aggregate['exact']}/{aggregate['episodes']}")
    print("Exact mapping recoveries:",
          f"{aggregate['mapping_exact']}/{aggregate['episodes']}")

    output = {
        "note": "Query labels used only after predictions for evaluation.",
        "aggregate": dict(aggregate),
        "episodes": reports
    }
    OUTPUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("\nDetailed report saved:", OUTPUT)


if __name__ == "__main__":
    main()
