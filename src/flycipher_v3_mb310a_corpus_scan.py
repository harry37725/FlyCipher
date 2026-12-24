#!/usr/bin/env python3

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

CORPORA = [
    ROOT / "data/training_corpus",
    ROOT / "data/training_corpus_ascii_v3",
]


def inspect_file(path_string):
    path = Path(path_string)
    raw = path.read_bytes()

    # Match the corpus encoding without silently deleting characters.
    text = raw.decode("utf-8", errors="replace")

    return {
        "path": str(path),
        "length": len(text),
        "period": text.count("."),
        "comma": text.count(","),
        "semicolon": text.count(";"),
        "hyphen": text.count("-"),
        "apostrophe": text.count("'"),
        "newline": text.count("\n"),
        "cr": text.count("\r"),
        "spaces": text.count(" "),
        "replacement": text.count("\ufffd"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    files = []
    for corpus in CORPORA:
        files.extend(corpus.rglob("*.txt"))

    files = sorted(set(files))

    print("=" * 100)
    print("MB-3.10A — PARALLEL SOURCE CORPUS SCAN")
    print("=" * 100)
    print(f"Files: {len(files)}")
    print(f"Workers: {args.workers}")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(inspect_file, map(str, files), chunksize=4)
        )

    for corpus in CORPORA:
        subset = [
            row for row in results
            if str(corpus) in row["path"]
        ]

        totals = Counter()
        for row in subset:
            totals.update({
                key: value
                for key, value in row.items()
                if key != "path"
            })

        print(f"\n{'=' * 80}")
        print(f"CORPUS: {corpus.name}")
        print(f"Files: {len(subset)}")
        print(f"{'=' * 80}")

        for key in (
            "length", "period", "comma", "semicolon",
            "hyphen", "apostrophe", "newline", "cr",
            "spaces", "replacement"
        ):
            print(f"{key:15}: {totals[key]:,}")

    print("\nEXAMPLE FILES")

    for row in results:
        if row["path"].endswith("science/sci_001.txt"):
            print(row)

    print("\nTOP 15 FILES BY PERIOD COUNT")

    for row in sorted(
        results,
        key=lambda x: x["period"],
        reverse=True
    )[:15]:
        print(
            f"{Path(row['path']).name:20} "
            f"period={row['period']:5} "
            f"comma={row['comma']:5} "
            f"newline={row['newline']:5} "
            f"length={row['length']:8}"
        )

    print("\nSCAN COMPLETE")


if __name__ == "__main__":
    main()
