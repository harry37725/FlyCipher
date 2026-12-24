#!/usr/bin/env python3
"""MB-3.10B — Source/support/query integrity and punctuation audit."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
EPISODES = ROOT / "data/flycipher_v3/episodes.jsonl"
CORPUS = ROOT / "data/training_corpus"

SYMBOLS = {
    "period": ".",
    "comma": ",",
    "semicolon": ";",
    "hyphen": "-",
    "apostrophe": "'",
    "newline": "\n",
}


def inspect_episode(row):
    path = CORPUS / row["source_file"]
    raw = path.read_bytes()

    try:
        source = raw.decode("ascii")
        encoding = "ASCII"
    except UnicodeDecodeError:
        source = raw.decode("utf-8")
        encoding = "UTF-8"

    support = row["support_plaintext"]
    support_length = len(support)

    # Compare the stored support against the current source prefix.
    prefix_matches = source[:support_length] == support
    query = source[support_length:]

    def counts(text):
        return {name: text.count(char) for name, char in SYMBOLS.items()}

    return {
        "episode_id": row["episode_id"],
        "source_file": row["source_file"],
        "encoding": encoding,
        "source_length": len(source),
        "support_length": support_length,
        "query_length": len(query),
        "prefix_matches": prefix_matches,
        "source": counts(source),
        "support": counts(support),
        "query": counts(query),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    episodes = []
    with EPISODES.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") == args.split:
                episodes.append(row)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(inspect_episode, episodes))

    print("=" * 96)
    print("MB-3.10B — SUPPORT / QUERY DISTRIBUTION AND SOURCE INTEGRITY")
    print("=" * 96)
    print(f"Split: {args.split} | Episodes: {len(results)}")
    print(f"Workers: {args.workers}")

    for section in ("source", "support", "query"):
        totals = Counter()
        for result in results:
            totals.update(result[section])

        print(f"\n{section.upper()}")
        for name in SYMBOLS:
            print(f"{name:<12}: {totals[name]:>6}")

    print("\nSOURCE INTEGRITY")
    print("-" * 96)
    print("Matching support prefixes:",
          sum(r["prefix_matches"] for r in results), "/", len(results))
    print("ASCII source files:",
          sum(r["encoding"] == "ASCII" for r in results))
    print("UTF-8 source files:",
          sum(r["encoding"] == "UTF-8" for r in results))

    print("\nNON-MATCHING OR NON-ASCII SOURCES")
    for r in results:
        if not r["prefix_matches"] or r["encoding"] != "ASCII":
            print(
                f'{r["episode_id"]:<16} {r["source_file"]:<35} '
                f'encoding={r["encoding"]} '
                f'prefix_matches={r["prefix_matches"]}'
            )

    print("\nPER-EPISODE SUPPORT PUNCTUATION")
    print("-" * 96)
    for r in results:
        s = r["support"]
        print(
            f'{r["episode_id"]:<16} '
            f'{r["source_file"]:<35} '
            f'length={r["support_length"]:>3} '
            f'period={s["period"]:>2} '
            f'comma={s["comma"]:>2} '
            f'newline={s["newline"]:>2}'
        )

    print("\nPERIODS IN QUERY BUT NOT SUPPORT")
    for r in results:
        if r["support"]["period"] == 0 and r["query"]["period"] > 0:
            print(
                f'{r["episode_id"]}: {r["source_file"]} '
                f'query periods={r["query"]["period"]}'
            )

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()
