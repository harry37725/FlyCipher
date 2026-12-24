import json
from pathlib import Path

base = Path("data/flycipher_v3")

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return {x["episode_id"]: x for x in map(json.loads, f)}

episodes = load_jsonl(base / "episodes.jsonl")
labels = load_jsonl(base / "query_labels.jsonl")

with (base / "mb21_contextual_results.json").open() as f:
    results = json.load(f)

print("=" * 75)
print("MB-2.1 MAPPING PIPELINE AUDIT")
print("=" * 75)

for result in results["predictions"]:
    eid = result["episode_id"]
    episode = episodes[eid]
    truth = labels[eid]["query_plaintext"]

    support_cipher = episode["support_ciphertext"]
    support_plain = episode["support_plaintext"]

    # Ground-truth mappings, independently reconstructed.
    true_map = {}
    for c, p in zip(
        episode["query_ciphertext"], truth
    ):
        if c in true_map and true_map[c] != p:
            raise ValueError(f"Inconsistent ground truth: {eid}")
        true_map[c] = p

    raw_map = result["mapping"]

    # Saved mapping: integer ASCII ciphertext -> integer ASCII plaintext.
    predicted_map = {
        chr(int(k)): chr(int(v))
        for k, v in raw_map.items()
    }

    support_map = dict(zip(support_cipher, support_plain))

    support_checks = [
        (c, p, predicted_map.get(c))
        for c, p in support_map.items()
    ]

    support_correct = sum(
        predicted == actual
        for _, actual, predicted in support_checks
    )

    unseen = set(episode["query_ciphertext"]) - set(support_cipher)

    unseen_correct = sum(
        predicted_map.get(c) == true_map[c]
        for c in unseen
    )

    duplicate_outputs = (
        len(set(predicted_map.values())) != len(predicted_map)
    )

    print(f"\nEpisode: {eid}")
    print(f"Saved mapping entries:       {len(predicted_map)}")
    print(f"Support mappings:            {len(support_map)}")
    print(f"Support mappings preserved:  {support_correct}/{len(support_map)}")
    print(f"Unseen mappings:             {len(unseen)}")
    print(f"Unseen mappings correct:     {unseen_correct}/{len(unseen)}")
    print(f"Duplicate plaintext outputs: {duplicate_outputs}")

    if support_correct != len(support_map):
        print("\nSUPPORT MAPPING MISMATCHES:")
        for c, actual, predicted in support_checks:
            if actual != predicted:
                print(
                    f"  cipher ASCII {ord(c):3d}: "
                    f"expected {ord(actual):3d}, "
                    f"saved {None if predicted is None else ord(predicted)}"
                )

    if eid == results["predictions"][0]["episode_id"]:
        print("\nFirst five saved mapping entries:")
        for k, v in list(raw_map.items())[:5]:
            print(f"  {k!r} -> {v!r}")

print("\n" + "=" * 75)
print("AUDIT COMPLETE")
print("=" * 75)
