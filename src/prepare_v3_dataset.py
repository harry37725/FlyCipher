
#!/usr/bin/env python3
"""
FlyCipher V3 — 128-symbol episodic dataset generator.

Encryption alphabet:
    Every 7-bit ASCII value: 0 through 127.

Each episode receives an independent random bijective substitution key.
The key and query plaintext are never written to episodes.jsonl.

Input:
    data/training_corpus/<category>/*.txt

Output:
    data/flycipher_v3/episodes.jsonl
    data/flycipher_v3/query_labels.jsonl
    data/flycipher_v3/dataset_summary.json
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "training_corpus"
DEFAULT_OUTPUT = ROOT / "data" / "flycipher_v3"

ASCII_SIZE = 128
DEFAULT_SEED = 20261220


def read_ascii_file(path: Path) -> str:
    """Read bytes directly so CRLF, LF, tabs and control characters survive."""
    raw = path.read_bytes()

    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Non-ASCII content found in {path} at byte {exc.start}. "
            "V3 currently accepts ASCII 0-127 only."
        ) from exc

    if any(ord(char) >= ASCII_SIZE for char in text):
        raise ValueError(f"Invalid non-ASCII character in {path}")

    return text


def make_key(rng: random.Random) -> list[int]:
    """Return a random permutation mapping each plaintext code to ciphertext."""
    key = list(range(ASCII_SIZE))
    rng.shuffle(key)

    if len(set(key)) != ASCII_SIZE:
        raise AssertionError("Generated key is not bijective.")

    return key


def encrypt(text: str, key: list[int]) -> str:
    """Encrypt every character, including spaces and control characters."""
    return "".join(chr(key[ord(char)]) for char in text)


def decrypt(text: str, key: list[int]) -> str:
    """Decrypt using the inverse of the plaintext-to-ciphertext key."""
    inverse = [0] * ASCII_SIZE

    for plain_code, cipher_code in enumerate(key):
        inverse[cipher_code] = plain_code

    return "".join(chr(inverse[ord(char)]) for char in text)


def discover_passages(input_dir: Path) -> list[dict]:
    files = sorted(input_dir.rglob("*.txt"))

    if not files:
        raise FileNotFoundError(f"No .txt files found in {input_dir}")

    passages = []

    for path in files:
        relative = path.relative_to(input_dir)
        category = relative.parts[0] if len(relative.parts) > 1 else "uncategorised"
        text = read_ascii_file(path)

        if len(text) < 2:
            print(f"Skipping very short passage: {relative}")
            continue

        passages.append({
            "category": category,
            "source_file": str(relative),
            "plaintext": text,
        })

    return passages


def split_passages(
    passages: list[dict],
    rng: random.Random,
) -> dict[str, list[dict]]:
    """
    Keep the existing 'old' category as the reserved benchmark.
    Randomly split the remaining 80 passages into 60/10/10.
    """
    benchmark = [p for p in passages if p["category"].lower() == "old"]
    development = [p for p in passages if p["category"].lower() != "old"]

    if len(benchmark) != 20:
        raise ValueError(
            f"Expected 20 old benchmark passages; found {len(benchmark)}."
        )

    if len(development) != 80:
        raise ValueError(
            f"Expected 80 non-benchmark passages; found {len(development)}."
        )

    rng.shuffle(development)

    return {
        "train": development[:60],
        "validation": development[60:70],
        "test": development[70:80],
        "benchmark": benchmark,
    }


def make_episode(
    passage: dict,
    split: str,
    index: int,
    support_fraction: float,
    rng: random.Random,
) -> tuple[dict, dict]:
    plaintext = passage["plaintext"]

    # Split by character count, not by word boundaries.
    split_at = round(len(plaintext) * support_fraction)
    split_at = max(1, min(len(plaintext) - 1, split_at))

    support_plaintext = plaintext[:split_at]
    query_plaintext = plaintext[split_at:]

    key = make_key(rng)

    support_ciphertext = encrypt(support_plaintext, key)
    query_ciphertext = encrypt(query_plaintext, key)

    # Verify encryption/decryption before writing the episode.
    if decrypt(support_ciphertext, key) != support_plaintext:
        raise AssertionError("Support encryption round-trip failed.")

    if decrypt(query_ciphertext, key) != query_plaintext:
        raise AssertionError("Query encryption round-trip failed.")

    episode_id = f"{split}__{index:03d}"

    episode = {
        "episode_id": episode_id,
        "split": split,
        "category": passage["category"],
        "source_file": passage["source_file"],
        "alphabet_size": ASCII_SIZE,
        "support_characters": len(support_plaintext),
        "query_characters": len(query_plaintext),
        "support_ciphertext": support_ciphertext,
        "support_plaintext": support_plaintext,
        "query_ciphertext": query_ciphertext,
    }

    # The query answer is stored separately from model-visible input.
    label = {
        "episode_id": episode_id,
        "query_plaintext": query_plaintext,
    }

    return episode, label


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=True, separators=(",", ":"))
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the FlyCipher V3 128-symbol episodic dataset."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--support-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    if not 0.0 < args.support_fraction < 1.0:
        raise ValueError("--support-fraction must be between 0 and 1.")

    rng = random.Random(args.seed)

    print("FLYCIPHER V3 DATASET GENERATOR")
    print("=" * 60)
    print(f"Input directory:    {args.input}")
    print(f"Output directory:   {args.output}")
    print(f"ASCII alphabet:     {ASCII_SIZE} characters (0-127)")
    print(f"Support fraction:   {args.support_fraction:.1%}")
    print(f"Random seed:        {args.seed}")

    passages = discover_passages(args.input)
    splits = split_passages(passages, rng)

    episodes = []
    labels = []
    split_summary = {}

    for split_name in ("train", "validation", "test", "benchmark"):
        split_passages_list = splits[split_name]
        split_count = 0
        support_total = 0
        query_total = 0
        categories = Counter()

        for index, passage in enumerate(split_passages_list, start=1):
            episode, label = make_episode(
                passage=passage,
                split=split_name,
                index=index,
                support_fraction=args.support_fraction,
                rng=rng,
            )

            episodes.append(episode)
            labels.append(label)

            split_count += 1
            support_total += episode["support_characters"]
            query_total += episode["query_characters"]
            categories[passage["category"]] += 1

        split_summary[split_name] = {
            "episodes": split_count,
            "support_characters": support_total,
            "query_characters": query_total,
            "categories": dict(sorted(categories.items())),
        }

    args.output.mkdir(parents=True, exist_ok=True)

    episodes_path = args.output / "episodes.jsonl"
    labels_path = args.output / "query_labels.jsonl"
    summary_path = args.output / "dataset_summary.json"

    write_jsonl(episodes_path, episodes)
    write_jsonl(labels_path, labels)

    summary = {
        "version": "FlyCipher V3",
        "alphabet": "7-bit ASCII",
        "alphabet_size": ASCII_SIZE,
        "ascii_min": 0,
        "ascii_max": 127,
        "encryption": "random bijective monoalphabetic substitution",
        "key_scope": "one independent key per episode",
        "support_fraction": args.support_fraction,
        "seed": args.seed,
        "total_passages": len(passages),
        "splits": split_summary,
        "key_storage": "keys are not stored in dataset files",
        "query_labels_storage": "separate query_labels.jsonl file",
    }

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    # Integrity checks: every input character is preserved and labels align.
    if len(episodes) != len(labels):
        raise AssertionError("Episode/label count mismatch.")

    episode_ids = {item["episode_id"] for item in episodes}
    label_ids = {item["episode_id"] for item in labels}

    if episode_ids != label_ids:
        raise AssertionError("Episode and label IDs do not match.")

    for episode, label in zip(episodes, labels):
        if len(episode["query_ciphertext"]) != len(label["query_plaintext"]):
            raise AssertionError(
                f"Character count mismatch in {episode['episode_id']}"
            )

        if "key" in episode or "query_plaintext" in episode:
            raise AssertionError("Secret information leaked into episodes.")

    print("\nDATASET SUMMARY")
    print("=" * 60)

    for split_name, info in split_summary.items():
        print(
            f"{split_name:<12} "
            f"{info['episodes']:>3} episodes | "
            f"support {info['support_characters']:>7,} chars | "
            f"query {info['query_characters']:>7,} chars"
        )

    print("\nINTEGRITY CHECKS")
    print("=" * 60)
    print("ASCII input validation:       PASSED")
    print("128-symbol key bijections:    PASSED")
    print("Encryption round-trips:       PASSED")
    print("Episode/label alignment:      PASSED")
    print("Query plaintext isolation:    PASSED")
    print("Encryption key isolation:     PASSED")

    print("\nOUTPUT FILES")
    print(episodes_path)
    print(labels_path)
    print(summary_path)


if __name__ == "__main__":
    main()
