from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid JSON"
                    ) from exc
    return rows


def audit_episode(task: dict) -> dict:
    episode_id = task["episode_id"]
    split = task["split"]
    cipher = task["ciphertext"]
    plain = task["plaintext"]
    fractions = task["fractions"]

    if len(cipher) != len(plain):
        raise ValueError(
            f"{episode_id}: ciphertext/plaintext length mismatch"
        )

    if not cipher:
        raise ValueError(f"{episode_id}: empty episode")

    # Validate the monoalphabetic substitution after selection logic
    # has been determined from ciphertext alone.
    cipher_to_plain = {}
    plain_to_cipher = {}

    for c, p in zip(cipher, plain):
        if c in cipher_to_plain and cipher_to_plain[c] != p:
            raise ValueError(
                f"{episode_id}: inconsistent mapping for {ascii(c)}"
            )
        if p in plain_to_cipher and plain_to_cipher[p] != c:
            raise ValueError(
                f"{episode_id}: mapping is not bijective"
            )
        cipher_to_plain[c] = p
        plain_to_cipher[p] = c

    counts = Counter(cipher)
    n = len(cipher)
    unique_symbols = len(counts)

    # Choosing the most frequent symbols first maximises the number
    # of hidden characters directly recoverable from a fixed budget.
    ranked_symbols = sorted(
        counts,
        key=lambda c: (-counts[c], ord(c)),
    )

    by_fraction = {}

    for fraction in fractions:
        budget = max(1, min(n, int(round(n * fraction))))
        selected_symbols = ranked_symbols[:budget]

        # One known position identifies one complete substitution pair.
        anchor_positions = {
            cipher.index(symbol)
            for symbol in selected_symbols
        }

        # If the budget exceeds the number of symbols, fill the
        # remaining positions without changing the known mapping.
        selected_positions = set(anchor_positions)

        if len(selected_positions) < budget:
            for position in range(n):
                selected_positions.add(position)
                if len(selected_positions) >= budget:
                    break

        hidden_positions = [
            i for i in range(n)
            if i not in selected_positions
        ]

        mapped_hidden = sum(
            cipher[i] in selected_symbols
            for i in hidden_positions
        )

        hidden_count = len(hidden_positions)

        by_fraction[f"{fraction:.4f}"] = {
            "support_budget": budget,
            "distinct_symbols": unique_symbols,
            "known_symbols": len(selected_symbols),
            "uncovered_symbols": [
                ord(c) for c in ranked_symbols[budget:]
            ],
            "minimum_positions_for_complete_key": unique_symbols,
            "minimum_support_fraction": unique_symbols / n,
            "complete_key_covered": (
                len(selected_symbols) == unique_symbols
            ),
            "hidden_characters": hidden_count,
            "directly_mappable_hidden_characters": mapped_hidden,
            "direct_hidden_coverage": (
                mapped_hidden / hidden_count
                if hidden_count else 1.0
            ),
            "anchor_positions": sorted(anchor_positions),
            "anchor_symbols": [ord(c) for c in selected_symbols],
        }

    return {
        "episode_id": episode_id,
        "split": split,
        "characters": n,
        "distinct_cipher_symbols": unique_symbols,
        "minimum_exact_support_positions": unique_symbols,
        "minimum_exact_support_fraction": unique_symbols / n,
        "by_fraction": by_fraction,
        "mapping_integrity": "valid",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MB-3.11A exact-key support coverage audit"
    )
    parser.add_argument(
        "--episodes", type=Path,
        default=DATA / "episodes.jsonl"
    )
    parser.add_argument(
        "--labels", type=Path,
        default=DATA / "query_labels.jsonl"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--fractions",
        default="0.05,0.06,0.07,0.08,0.10,0.12,0.15,0.20"
    )
    parser.add_argument(
        "--output", type=Path,
        default=DATA / "mb311a_exact_key_coverage.json"
    )
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")

    fractions = [
        float(value.strip())
        for value in args.fractions.split(",")
        if value.strip()
    ]

    if not fractions or any(not 0 < x <= 1 for x in fractions):
        parser.error("Support fractions must be between 0 and 1")

    episode_rows = read_jsonl(args.episodes)
    label_rows = read_jsonl(args.labels)

    labels = {
        row["episode_id"]: row["query_plaintext"]
        for row in label_rows
    }

    tasks = []

    for row in episode_rows:
        episode_id = row["episode_id"]

        if episode_id not in labels:
            raise ValueError(
                f"Missing query label for {episode_id}"
            )

        # Reconstruct the original complete passage.
        cipher = (
            row["support_ciphertext"]
            + row["query_ciphertext"]
        )
        plain = (
            row["support_plaintext"]
            + labels[episode_id]
        )

        tasks.append({
            "episode_id": episode_id,
            "split": row["split"],
            "ciphertext": cipher,
            "plaintext": plain,
            "fractions": fractions,
        })

    print("=" * 82)
    print("MB-3.11A — EXACT-KEY COVERAGE AUDIT")
    print("=" * 82)
    print(f"Episodes: {len(tasks)}")
    print(f"Workers:  {args.workers}")
    print(f"Fractions: {fractions}")
    print("Selection uses ciphertext only.")
    print("Plaintext labels are used for validation only.")

    if args.workers == 1:
        results = [audit_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers
        ) as pool:
            results = list(pool.map(audit_episode, tasks))

    results.sort(key=lambda x: x["episode_id"])

    grouped = defaultdict(list)
    for result in results:
        grouped[result["split"]].append(result)

    summary = {}

    print("\n" + "=" * 82)
    print("SUPPORT BUDGET RESULTS")
    print("=" * 82)

    for split in sorted(grouped):
        rows = grouped[split]
        summary[split] = {}

        print(f"\n{split.upper()} — {len(rows)} episodes")
        print(
            f"{'Budget':>8} | {'Complete keys':>15} | "
            f"{'Mean direct hidden coverage':>28} | "
            f"{'Mean minimum support':>22}"
        )
        print("-" * 82)

        for fraction in fractions:
            key = f"{fraction:.4f}"
            metrics = [r["by_fraction"][key] for r in rows]

            complete = sum(
                int(m["complete_key_covered"])
                for m in metrics
            )

            hidden_total = sum(
                m["hidden_characters"] for m in metrics
            )
            mapped_total = sum(
                m["directly_mappable_hidden_characters"]
                for m in metrics
            )

            weighted_coverage = (
                mapped_total / hidden_total
                if hidden_total else 1.0
            )

            mean_minimum = sum(
                r["minimum_exact_support_fraction"]
                for r in rows
            ) / len(rows)

            summary[split][key] = {
                "episodes": len(rows),
                "complete_key_episodes": complete,
                "complete_key_rate": complete / len(rows),
                "weighted_direct_hidden_coverage": weighted_coverage,
                "mean_minimum_exact_support_fraction": mean_minimum,
                "mean_distinct_symbols": sum(
                    r["distinct_cipher_symbols"] for r in rows
                ) / len(rows),
            }

            print(
                f"{fraction:7.1%} | "
                f"{complete:5d}/{len(rows):<9d} | "
                f"{weighted_coverage:27.3%} | "
                f"{mean_minimum:21.3%}"
            )

    output = {
        "experiment": "MB-3.11A",
        "purpose": "minimum known-plaintext support for complete active-key coverage",
        "selection_uses_plaintext": False,
        "plaintext_used_for_validation_only": True,
        "fractions": fractions,
        "workers": args.workers,
        "summary": summary,
        "episodes": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print("\n" + "=" * 82)
    print(f"Detailed results: {args.output}")
    print("=" * 82)


if __name__ == "__main__":
    main()
