
#!/usr/bin/env python3
"""MB-2.2: Word-frequency scoring probe.

Post-prediction diagnostic only. Query plaintext is never used
to generate predictions.
"""

import json
import re
from pathlib import Path
from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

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

def word_score(text):
    words = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text.lower())

    if not words:
        return 0.0, 0, 0

    scores = [zipf_frequency(word, "en") for word in words]
    known = sum(score > 0 for score in scores)

    # Mean word frequency score; avoids rewarding longer passages.
    return sum(scores) / len(scores), len(words), known

print("=" * 80)
print("FLYCIPHER MB-2.2 — WORD-FREQUENCY SCORING PROBE")
print("=" * 80)

pred_total = 0.0
oracle_total = 0.0
count = 0

for item in results["predictions"]:
    eid = item["episode_id"]
    predicted = item["prediction"]
    oracle = labels[eid]

    ps, pn, pk = word_score(predicted)
    os, on, ok = word_score(oracle)

    pred_total += ps
    oracle_total += os
    count += 1

    print(f"\nEpisode: {eid}")
    print(f"Predicted word score: {ps:.4f} ({pk}/{pn} recognised)")
    print(f"Oracle word score:    {os:.4f} ({ok}/{on} recognised)")
    print(f"Oracle advantage:     {os - ps:+.4f}")

print("\n" + "=" * 80)
print("AGGREGATE")
print("=" * 80)
print(f"Predicted mean word score: {pred_total / count:.4f}")
print(f"Oracle mean word score:    {oracle_total / count:.4f}")
print(f"Mean oracle advantage:     {(oracle_total-pred_total)/count:+.4f}")
