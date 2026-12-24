from pathlib import Path
import json
import math

from flycipher_v3_mb21_contextual import (
    CharacterLanguageModel,
    read_jsonl,
    build_known_mapping,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

episodes = {
    x["episode_id"]: x
    for x in read_jsonl(DATA / "episodes.jsonl")
}

labels = {
    x["episode_id"]: x["query_plaintext"]
    for x in read_jsonl(DATA / "query_labels.jsonl")
}

with (DATA / "mb21_contextual_results.json").open() as f:
    results = json.load(f)

# Rebuild exactly the same language model as MB-2.1.
training_texts = [
    row["support_plaintext"]
    for row in episodes.values()
    if row["split"] == "train"
]

lm = CharacterLanguageModel(training_texts)

print("=" * 85)
print("MB-2.1 ORACLE SCORING AUDIT")
print("=" * 85)
print("Oracle plaintext is used ONLY for post-prediction evaluation.")
print()

for item in results["predictions"]:
    eid = item["episode_id"]
    episode = episodes[eid]

    cipher = episode["query_ciphertext"]
    truth = labels[eid]

    # Reconstruct the true substitution mapping from aligned query data.
    oracle_mapping = {}

    for c, p in zip(cipher, truth):
        if c in oracle_mapping and oracle_mapping[c] != p:
            raise ValueError(f"Inconsistent oracle mapping: {eid}")
        oracle_mapping[c] = p

    # Verify oracle mappings agree with support.
    known = build_known_mapping(
        episode["support_ciphertext"],
        episode["support_plaintext"],
    )

    conflicts = [
        c for c, p in known.items()
        if c in oracle_mapping and oracle_mapping[c] != p
    ]

    if conflicts:
        raise ValueError(f"Oracle/support conflict in {eid}")

    predicted_mapping = {
        chr(int(k)): chr(int(v))
        for k, v in item["mapping"].items()
    }

    missing = set(cipher) - set(predicted_mapping)
    if missing:
        raise ValueError(f"Missing predicted mappings in {eid}")

    predicted_plain = "".join(
        predicted_mapping[c] for c in cipher
    )

    # Oracle plaintext is the actual query plaintext.
    oracle_plain = truth

    predicted_score = lm.score_text(predicted_plain)
    oracle_score = lm.score_text(oracle_plain)

    saved_score = float(item["language_score"])
    score_drift = saved_score - predicted_score
    oracle_gap = oracle_score - predicted_score

    unseen = set(cipher) - set(known)
    correct_unseen = sum(
        predicted_mapping[c] == oracle_mapping[c]
        for c in unseen
    )

    print(f"EPISODE: {eid}")
    print(f"  Query characters:             {len(cipher)}")
    print(f"  Unseen symbols:               {len(unseen)}")
    print(f"  Correct unseen mappings:      "
          f"{correct_unseen}/{len(unseen)}")
    print(f"  Saved annealing score:        {saved_score:.4f}")
    print(f"  Recomputed predicted score:   {predicted_score:.4f}")
    print(f"  Oracle plaintext score:       {oracle_score:.4f}")
    print(f"  Score bookkeeping difference: {score_drift:.8f}")
    print(f"  Oracle minus predicted:       {oracle_gap:.4f}")
    print(f"  Oracle scores higher:         {oracle_gap > 0}")
    print()

print("=" * 85)
print("INTERPRETATION")
print("=" * 85)
print("Positive oracle-minus-predicted means the correct plaintext")
print("scores better under the current language model.")
print("Negative means the current language model prefers the wrong output.")
print("A non-zero bookkeeping difference indicates a score-update problem.")
