#!/usr/bin/env python3
"""
FlyCipher MB-3.10A — Parallel Preprocessing Audit

Read-only diagnostic. No training and no query-label access.

Parallelism:
- Default 4 workers.
- Configurable with --workers.
- Independent source files and episodes are processed separately.
- Compatible with macOS multiprocessing spawn.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPISODES = ROOT / "data" / "flycipher_v3" / "episodes.jsonl"


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc
    return rows


def counts(text):
    controls = Counter(
        ord(ch) for ch in text
        if ord(ch) < 32 or ord(ch) == 127
    )
    return {
        "length": len(text),
        "period": text.count("."),
        "comma": text.count(","),
        "semicolon": text.count(";"),
        "hyphen": text.count("-"),
        "apostrophe": text.count("'"),
        "newline_lf": text.count("\n"),
        "newline_cr": text.count("\r"),
        "space": text.count(" "),
        "tabs": text.count("\t"),
        "controls": dict(controls),
    }


def audit_source(path_string):
    """Independent worker: inspect one original source file."""
    path = Path(path_string)
    raw = path.read_bytes()

    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            return {
                "path": str(path),
                "encoding": encoding,
                "bytes": len(raw),
                "counts": counts(text),
                "error": None,
            }
        except UnicodeDecodeError:
            continue

    return {
        "path": str(path),
        "encoding": None,
        "bytes": len(raw),
        "counts": None,
        "error": "Could not decode source",
    }


def audit_episode(ep):
    """Independent worker: count characters in one support plaintext."""
    text = ep.get("support_plaintext", "")
    if not isinstance(text, str):
        raise TypeError(
            f"{ep.get('episode_id')}: support_plaintext is not a string"
        )
    return {
        "episode_id": ep.get("episode_id"),
        "counts": counts(text),
    }


def parallel_map(function, items, workers):
    if workers == 1:
        return [function(item) for item in items]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(function, items, chunksize=1))


def resolve_source(source, episode_path):
    if not source:
        return None

    candidate = Path(source).expanduser()
    if candidate.is_absolute():
        candidates = [candidate]
    else:
        candidates = [
            ROOT / candidate,
            episode_path.parent / candidate,
            ROOT / "data" / candidate,
            ROOT / "data" / "flycipher_v3" / candidate,
        ]

    for path in candidates:
        if path.is_file():
            return path.resolve()

    return None


def add_counts(total, result):
    for key, value in result.items():
        if key == "controls":
            total["controls"].update(value)
        else:
            total[key] += value


def new_totals():
    return {
        "length": 0,
        "period": 0,
        "comma": 0,
        "semicolon": 0,
        "hyphen": 0,
        "apostrophe": 0,
        "newline_lf": 0,
        "newline_cr": 0,
        "space": 0,
        "tabs": 0,
        "controls": Counter(),
    }


def print_audit(label, c):
    print(
        f"{label:27} "
        f"len={c['length']:9,} "
        f"period={c['period']:7,} "
        f"comma={c['comma']:7,} "
        f"semicolon={c['semicolon']:6,} "
        f"hyphen={c['hyphen']:6,} "
        f"newline={c['newline_lf']:7,} "
        f"CR={c['newline_cr']:5,}"
    )


def print_totals(title, total):
    print(f"\n{title}")
    for key in (
        "length", "period", "comma", "semicolon",
        "hyphen", "apostrophe", "newline_lf",
        "newline_cr", "space", "tabs"
    ):
        print(f"  {key:18}: {total[key]:,}")

    controls = total["controls"]
    if controls:
        print("  control characters:")
        for code, number in sorted(controls.items()):
            print(f"    U+{code:04X}: {number:,}")
    else:
        print("  control characters: none")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES)
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--show-all", action="store_true")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    episode_path = args.episodes.expanduser().resolve()
    if not episode_path.is_file():
        raise FileNotFoundError(episode_path)

    episodes = read_jsonl(episode_path)
    selected = [
        ep for ep in episodes
        if ep.get("split") == args.split
    ]

    if args.limit > 0:
        selected = selected[:args.limit]

    if not selected:
        raise ValueError(f"No episodes found for split {args.split!r}")

    print("=" * 105)
    print("FLYCIPHER MB-3.10A — PARALLEL PREPROCESSING AUDIT")
    print("=" * 105)
    print(f"Split: {args.split}")
    print(f"Episodes: {len(selected)}")
    print(f"Workers: {args.workers}")
    print("Mode: read-only; no training; no query labels")

    # Resolve unique original source files.
    source_paths = {}
    unresolved = Counter()

    for ep in selected:
        source = ep.get("source_file")
        path = resolve_source(source, episode_path)
        if path:
            source_paths[str(path)] = str(path)
        else:
            unresolved[str(source)] += 1

    # Stage 1: parallel raw source inspection.
    print("\n" + "=" * 105)
    print("STAGE 1 — ORIGINAL SOURCE FILES")
    print("=" * 105)

    source_results = parallel_map(
        audit_source,
        sorted(source_paths.values()),
        args.workers,
    )

    raw_total = new_totals()

    for result in source_results:
        print(f"\nFile: {result['path']}")
        if result["error"]:
            print(f"  ERROR: {result['error']}")
            continue

        print(f"  Encoding: {result['encoding']}")
        print(f"  Bytes: {result['bytes']:,}")
        print_audit("RAW SOURCE", result["counts"])
        add_counts(raw_total, result["counts"])

    if unresolved:
        print("\nUnresolved source_file entries:")
        for name, number in unresolved.most_common():
            print(f"  {name!r}: {number} episode(s)")

    # Stage 2: parallel episode inspection.
    print("\n" + "=" * 105)
    print("STAGE 2 — EPISODE SUPPORT PLAINTEXT")
    print("=" * 105)

    episode_results = parallel_map(
        audit_episode,
        selected,
        args.workers,
    )

    support_total = new_totals()

    for i, result in enumerate(episode_results):
        add_counts(support_total, result["counts"])

        if args.show_all or i < 20:
            print(f"\nEpisode: {result['episode_id']}")
            print_audit("SUPPORT PLAINTEXT", result["counts"])

    # Stage 3: aggregate comparison.
    print("\n" + "=" * 105)
    print("STAGE 3 — AGGREGATE COMPARISON")
    print("=" * 105)

    print_totals(
        "RAW SOURCE TOTALS (unique source files)",
        raw_total,
    )
    print_totals(
        "SUPPORT PLAINTEXT TOTALS (episode-weighted)",
        support_total,
    )

    print("\n" + "=" * 105)
    print("AUDIT COMPLETE — NO FILES MODIFIED")
    print("=" * 105)


if __name__ == "__main__":
    main()
