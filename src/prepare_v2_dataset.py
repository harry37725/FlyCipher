#!/usr/bin/env python3
"""Prepare reproducible episodic datasets for FlyCipher v2."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "training_corpus"
OUTPUT = ROOT / "data" / "flycipher_v2"
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def letters_only(text):
    return re.sub(r"[^A-Z]", "", text.upper())


def normalise(text):
    return re.sub(r"[^a-z]", "", text.lower())


def stable_seed(base_seed, identifier):
    value = f"{base_seed}:{identifier}".encode("utf-8")
    digest = hashlib.sha256(value).digest()
    return int.from_bytes(digest[:8], "big")


def make_key(seed):
    rng = random.Random(seed)
    letters = list(ALPHABET)
    rng.shuffle(letters)
    return "".join(letters)


def encrypt(text, key):
    table = str.maketrans(
        ALPHABET + ALPHABET.lower(),
        key + key.lower()
    )
    return text.translate(table)


def split_support_query(text, support_fraction=0.35):
    """Split at a word boundary, preserving original punctuation/spacing."""
    tokens = re.findall(r"\S+\s*", text)

    if len(tokens) < 2:
        raise ValueError("Passage has too few words to split.")

    total = len(letters_only(text))
    target = int(total * support_fraction)

    support_tokens = []
    support_letters = 0

    for token in tokens[:-1]:
        support_tokens.append(token)
        support_letters += len(letters_only(token))

        if support_letters >= target:
            break

    support = "".join(support_tokens)
    query = text[len(support):]

    if len(letters_only(support)) < 100:
        raise ValueError("Support section is too short.")
    if len(letters_only(query)) < 100:
        raise ValueError("Query section is too short.")

    return support, query


def largest_remainder(total, weights):
    """Allocate an exact total proportionally using Hamilton's method."""
    weight_sum = sum(weights.values())
    if weight_sum == 0:
        return {key: 0 for key in weights}

    exact = {
        key: total * value / weight_sum
        for key, value in weights.items()
    }
    result = {key: int(value) for key, value in exact.items()}
    remaining = total - sum(result.values())

    order = sorted(
        weights,
        key=lambda key: (exact[key] - result[key], str(key)),
        reverse=True
    )

    for key in order[:remaining]:
        result[key] += 1

    return result


def stratified_split(category_files, seed):
    """Create exact 60/10/10 splits while preserving category proportions."""
    rng = random.Random(seed)

    category_lists = {}
    for category, paths in category_files.items():
        shuffled = list(paths)
        rng.shuffle(shuffled)
        category_lists[category] = shuffled

    total = sum(map(len, category_lists.values()))
    if total != 80:
        raise ValueError(
            f"Expected 80 new passages, found {total}. "
            "Check the corpus before splitting."
        )

    train_target = 60
    validation_target = 10

    train_counts = largest_remainder(
        train_target,
        {c: len(p) for c, p in category_lists.items()}
    )

    remaining = {
        c: len(category_lists[c]) - train_counts[c]
        for c in category_lists
    }

    validation_counts = largest_remainder(
        validation_target, remaining
    )

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for category, paths in category_lists.items():
        n_train = train_counts[category]
        n_val = validation_counts[category]

        splits["train"].extend(paths[:n_train])
        splits["validation"].extend(paths[n_train:n_train + n_val])
        splits["test"].extend(paths[n_train + n_val:])

    for name in splits:
        rng.shuffle(splits[name])

    assert len(splits["train"]) == 60
    assert len(splits["validation"]) == 10
    assert len(splits["test"]) == 10

    return splits


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_split(name, paths, base_seed):
    model_rows = []
    label_rows = []
    category_counts = Counter()
    total_support = 0
    total_query = 0

    for path in sorted(paths):
        text = path.read_text(encoding="utf-8").strip()

        if not text:
            raise ValueError(f"Empty passage: {path}")

        if len(letters_only(text)) < 250:
            raise ValueError(f"Passage too short: {path}")

        support_plain, query_plain = split_support_query(text)

        episode_id = f"{path.parent.name}__{path.stem}"
        key_seed = stable_seed(base_seed, episode_id)
        key = make_key(key_seed)

        support_cipher = encrypt(support_plain, key)
        query_cipher = encrypt(query_plain, key)

        # The model-facing row deliberately contains no query plaintext or key.
        model_rows.append({
            "episode_id": episode_id,
            "category": path.parent.name,
            "source_file": str(path.relative_to(ROOT)),
            "support_ciphertext": support_cipher,
            "support_plaintext": support_plain,
            "query_ciphertext": query_cipher,
        })

        # Evaluation labels are stored separately from model-facing data.
        label_rows.append({
            "episode_id": episode_id,
            "query_plaintext": query_plain,
        })

        category_counts[path.parent.name] += 1
        total_support += len(letters_only(support_plain))
        total_query += len(letters_only(query_plain))

    split_dir = OUTPUT / name
    write_jsonl(split_dir / "episodes.jsonl", model_rows)
    write_jsonl(split_dir / "query_labels.jsonl", label_rows)

    return {
        "episodes": len(model_rows),
        "categories": dict(sorted(category_counts.items())),
        "support_letters": total_support,
        "query_letters": total_query,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()

    if not CORPUS.exists():
        raise SystemExit(f"Corpus not found: {CORPUS}")

    all_files = sorted(CORPUS.rglob("*.txt"))

    if not all_files:
        raise SystemExit("No .txt files found.")

    old_files = [
        p for p in all_files
        if p.relative_to(CORPUS).parts[0] == "old"
    ]
    new_files = [
        p for p in all_files
        if p.relative_to(CORPUS).parts[0] != "old"
    ]

    if len(old_files) != 20 or len(new_files) != 80:
        raise SystemExit(
            f"Expected 20 old + 80 new passages; "
            f"found {len(old_files)} old + {len(new_files)} new."
        )

    # Detect normalised duplicates across the complete corpus.
    seen = {}
    for path in all_files:
        text = normalise(path.read_text(encoding="utf-8"))
        if not text:
            raise SystemExit(f"Passage contains no letters: {path}")

        if text in seen:
            raise SystemExit(
                f"Duplicate passages detected:\n{seen[text]}\n{path}"
            )
        seen[text] = path

    category_files = defaultdict(list)
    for path in new_files:
        category = path.relative_to(CORPUS).parts[0]
        category_files[category].append(path)

    splits = stratified_split(category_files, args.seed)

    # The original 20 passages remain a separate benchmark.
    all_splits = {
        **splits,
        "benchmark": old_files,
    }

    summary = {
        "dataset_version": "2.0",
        "seed": args.seed,
        "encryption": "random monoalphabetic substitution",
        "key_scope": "one independent key per passage episode",
        "support_fraction_target": 0.35,
        "query_plaintext_separated": True,
        "splits": {},
    }

    print("FLYCIPHER V2 DATASET GENERATION")
    print("=" * 65)

    for name, paths in all_splits.items():
        result = prepare_split(name, paths, args.seed)
        summary["splits"][name] = result

        print(f"\n{name.upper()}")
        print(f"  Episodes:        {result['episodes']}")
        print(f"  Support letters: {result['support_letters']:,}")
        print(f"  Query letters:   {result['query_letters']:,}")
        print("  Categories:")
        for category, count in result["categories"].items():
            print(f"    {category:18} {count}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("DATASET CREATED")
    print(f"Location: {OUTPUT}")
    print("Model input: episodes.jsonl")
    print("Evaluation labels: query_labels.jsonl")
    print("Summary: dataset_summary.json")
    print("\nNo substitution keys were included in model-facing data.")


if __name__ == "__main__":
    main()
