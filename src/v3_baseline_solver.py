from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


ALPHABET_SIZE = 128
GLOBAL_LM = None
GLOBAL_ARGS = None


# ============================================================
# DATA LOADING
# ============================================================

def load_jsonl(path):
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def validate_ascii(text, description):
    for i, char in enumerate(text):
        if ord(char) >= ALPHABET_SIZE:
            raise ValueError(
                f"Non-ASCII character in {description} "
                f"at position {i}: {repr(char)}"
            )


def load_dataset(root):
    episodes = load_jsonl(root / "episodes.jsonl")
    labels = load_jsonl(root / "query_labels.jsonl")

    label_map = {
        item["episode_id"]: item["query_plaintext"]
        for item in labels
    }

    if len(label_map) != len(labels):
        raise ValueError("Duplicate episode IDs in query labels.")

    if len(episodes) != len(labels):
        raise ValueError("Episode and label counts do not match.")

    for episode in episodes:
        eid = episode["episode_id"]

        if eid not in label_map:
            raise ValueError(f"Missing query label: {eid}")

        support_c = episode["support_ciphertext"]
        support_p = episode["support_plaintext"]
        query_c = episode["query_ciphertext"]
        query_p = label_map[eid]

        if len(support_c) != len(support_p):
            raise ValueError(f"Support length mismatch: {eid}")

        if len(query_c) != len(query_p):
            raise ValueError(f"Query length mismatch: {eid}")

        for name, value in [
            ("support ciphertext", support_c),
            ("support plaintext", support_p),
            ("query ciphertext", query_c),
            ("query plaintext", query_p),
        ]:
            validate_ascii(value, f"{eid} {name}")

    return episodes, label_map


# ============================================================
# SUPPORT MAPPING
# ============================================================

def extract_support_mapping(ciphertext, plaintext):
    """
    Build the known cipher -> plaintext mapping.

    A valid monoalphabetic substitution must be consistent
    and one-to-one.
    """

    mapping = {}
    reverse_mapping = {}

    for cipher_char, plain_char in zip(ciphertext, plaintext):
        if cipher_char in mapping:
            if mapping[cipher_char] != plain_char:
                raise ValueError("Inconsistent support mapping.")

        if plain_char in reverse_mapping:
            if reverse_mapping[plain_char] != cipher_char:
                raise ValueError("Support violates bijection.")

        mapping[cipher_char] = plain_char
        reverse_mapping[plain_char] = cipher_char

    return mapping


# ============================================================
# CHARACTER LANGUAGE MODEL
# ============================================================

class CharacterLanguageModel:

    def __init__(self, texts, alpha=0.1):
        self.alpha = alpha

        self.ngram_counts = [
            Counter() for _ in range(5)
        ]

        self.context_counts = [
            Counter() for _ in range(4)
        ]

        self.character_counts = Counter()
        self.total_characters = 0

        for text in texts:
            self._add_text(text)

        if self.total_characters == 0:
            raise ValueError("Language model training data is empty.")

    def _add_text(self, text):

        for i, char in enumerate(text):
            self.character_counts[char] += 1
            self.total_characters += 1

            for context_length in range(
                min(3, i) + 1
            ):
                context = tuple(
                    text[i - context_length:i]
                )

                ngram = context + (char,)

                self.context_counts[context_length][context] += 1
                self.ngram_counts[context_length + 1][ngram] += 1

    def score(self, text):
        """
        Mean character log-probability.

        Uses up to four-character context with backoff
        when an n-gram has never appeared in training.
        """

        if not text:
            return float("-inf")

        total = 0.0

        for i, char in enumerate(text):
            found = False

            for context_length in range(
                min(3, i), -1, -1
            ):
                context = tuple(
                    text[i - context_length:i]
                )

                ngram = context + (char,)

                count = self.ngram_counts[
                    context_length + 1
                ].get(ngram, 0)

                if count > 0:
                    context_count = self.context_counts[
                        context_length
                    ][context]

                    probability = (
                        count + self.alpha
                    ) / (
                        context_count
                        + self.alpha * ALPHABET_SIZE
                    )

                    total += math.log(probability)
                    found = True
                    break

            if not found:
                total += math.log(1.0 / ALPHABET_SIZE)

        return total / len(text)

    def unigram_frequency(self, char):
        return self.character_counts.get(char, 0)


# ============================================================
# DECRYPTION AND SCORING
# ============================================================

def decrypt_with_assignment(
    ciphertext,
    known_mapping,
    unknown_symbols,
    assignment,
):
    mapping = dict(known_mapping)

    for cipher_char, plain_char in zip(
        unknown_symbols, assignment
    ):
        mapping[cipher_char] = plain_char

    return "".join(
        mapping[char] for char in ciphertext
    )


def build_initial_assignment(
    unknown_symbols,
    ciphertext,
    known_mapping,
    language_model,
    rng,
):
    """
    Initial assignment:
    Most frequent unknown cipher symbols are paired
    with the most frequent available plaintext symbols.
    """

    used_plain = set(known_mapping.values())

    available = [
        chr(i)
        for i in range(ALPHABET_SIZE)
        if chr(i) not in used_plain
    ]

    cipher_frequency = Counter(ciphertext)

    unknown_order = sorted(
        unknown_symbols,
        key=lambda char: cipher_frequency[char],
        reverse=True,
    )

    plain_order = sorted(
        available,
        key=language_model.unigram_frequency,
        reverse=True,
    )

    if not unknown_order:
        return []

    assignment_by_symbol = {
        cipher_char: plain_order[i]
        for i, cipher_char in enumerate(unknown_order)
    }

    return [
        assignment_by_symbol[char]
        for char in unknown_symbols
    ]


# ============================================================
# SIMULATED ANNEALING
# ============================================================

def optimise_episode(
    episode,
    query_plaintext,
    language_model,
    iterations=1500,
    restarts=3,
    seed=20261220,
):
    ciphertext = episode["query_ciphertext"]

    known_mapping = extract_support_mapping(
        episode["support_ciphertext"],
        episode["support_plaintext"],
    )

    unknown_symbols = sorted(
        set(ciphertext) - set(known_mapping)
    )

    direct_plaintext = "".join(
        known_mapping.get(char, "\0")
        for char in ciphertext
    )

    known_positions = sum(
        char in known_mapping for char in ciphertext
    )

    direct_correct = sum(
        known_mapping.get(cipher_char) == plain_char
        for cipher_char, plain_char
        in zip(ciphertext, query_plaintext)
        if cipher_char in known_mapping
    )

    direct_coverage = known_positions / len(ciphertext)

    direct_accuracy = (
        direct_correct / known_positions
        if known_positions else 0.0
    )

    if not unknown_symbols:
        predicted = "".join(
            known_mapping[char] for char in ciphertext
        )

        return make_result(
            episode,
            query_plaintext,
            predicted,
            direct_coverage,
            direct_accuracy,
            0,
        )

    used_plain = set(known_mapping.values())

    available = [
        chr(i)
        for i in range(ALPHABET_SIZE)
        if chr(i) not in used_plain
    ]

    if len(available) < len(unknown_symbols):
        raise ValueError("Not enough available plaintext symbols.")

    best_score = float("-inf")
    best_assignment = None

    # First restart uses frequency-based initialisation.
    initial_rng = random.Random(seed)

    for restart in range(restarts):

        rng = random.Random(
            seed + restart * 100003
        )

        if restart == 0:
            assignment = build_initial_assignment(
                unknown_symbols,
                ciphertext,
                known_mapping,
                language_model,
                initial_rng,
            )
        else:
            assignment = rng.sample(
                available,
                len(unknown_symbols),
            )

        current_plaintext = decrypt_with_assignment(
            ciphertext,
            known_mapping,
            unknown_symbols,
            assignment,
        )

        current_score = language_model.score(
            current_plaintext
        )

        restart_best_score = current_score
        restart_best_assignment = assignment.copy()

        start_temperature = 0.15
        end_temperature = 0.005

        for step in range(iterations):

            progress = step / max(1, iterations - 1)

            temperature = (
                start_temperature
                * (end_temperature / start_temperature) ** progress
            )

            candidate = assignment.copy()

            # Propose either a swap or a replacement.
            if len(candidate) > 1 and rng.random() < 0.60:
                i, j = rng.sample(
                    range(len(candidate)), 2
                )

                candidate[i], candidate[j] = (
                    candidate[j], candidate[i]
                )

            else:
                i = rng.randrange(len(candidate))

                currently_used = set(candidate)

                unused = [
                    char for char in available
                    if char not in currently_used
                ]

                if not unused:
                    continue

                candidate[i] = rng.choice(unused)

            candidate_plaintext = decrypt_with_assignment(
                ciphertext,
                known_mapping,
                unknown_symbols,
                candidate,
            )

            candidate_score = language_model.score(
                candidate_plaintext
            )

            delta = candidate_score - current_score

            if (
                delta >= 0
                or rng.random() < math.exp(
                    max(-700, delta / temperature)
                )
            ):
                assignment = candidate
                current_score = candidate_score

            if current_score > restart_best_score:
                restart_best_score = current_score
                restart_best_assignment = assignment.copy()

        if restart_best_score > best_score:
            best_score = restart_best_score
            best_assignment = restart_best_assignment

    predicted = decrypt_with_assignment(
        ciphertext,
        known_mapping,
        unknown_symbols,
        best_assignment,
    )

    return make_result(
        episode,
        query_plaintext,
        predicted,
        direct_coverage,
        direct_accuracy,
        len(unknown_symbols),
    )


# ============================================================
# EVALUATION
# ============================================================

def make_result(
    episode,
    expected,
    predicted,
    direct_coverage,
    direct_accuracy,
    unknown_count,
):
    correct = sum(
        a == b for a, b in zip(predicted, expected)
    )

    unknown_correct = sum(
        a == b
        for a, b in zip(predicted, expected)
        if a is not None
    )

    return {
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "category": episode["category"],
        "characters": len(expected),
        "direct_coverage": direct_coverage,
        "direct_accuracy": direct_accuracy,
        "solver_accuracy": correct / len(expected),
        "exact": predicted == expected,
        "unknown_symbols": unknown_count,
    }


# ============================================================
# MULTIPROCESSING
# ============================================================

def initialise_worker(language_model, args):
    global GLOBAL_LM, GLOBAL_ARGS

    GLOBAL_LM = language_model
    GLOBAL_ARGS = args


def worker(task):
    episode, query_plaintext, index = task

    return optimise_episode(
        episode=episode,
        query_plaintext=query_plaintext,
        language_model=GLOBAL_LM,
        iterations=GLOBAL_ARGS.iterations,
        restarts=GLOBAL_ARGS.restarts,
        seed=GLOBAL_ARGS.seed + index * 7919,
    )


# ============================================================
# REPORTING
# ============================================================

def print_report(results, split):
    selected = [
        result for result in results
        if result["split"] == split
    ]

    if not selected:
        return

    count = len(selected)

    direct = sum(
        r["direct_coverage"] for r in selected
    ) / count

    solver = sum(
        r["solver_accuracy"] for r in selected
    ) / count

    exact = sum(
        r["exact"] for r in selected
    )

    print(f"\n{split.upper()}")
    print("-" * 65)
    print(f"Episodes:                  {count}")
    print(f"Direct mapping coverage:   {direct * 100:.2f}%")
    print(f"Direct mapping accuracy:   {sum(r['direct_accuracy'] for r in selected) / count * 100:.2f}%")
    print(f"Solver character accuracy: {solver * 100:.2f}%")
    print(f"Exact recoveries:           {exact}/{count}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/flycipher_v3"),
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=1500,
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261220,
    )

    args = parser.parse_args()

    print("=" * 70)
    print("FLYCIPHER V3 CONVENTIONAL BASELINE SOLVER")
    print("=" * 70)

    episodes, labels = load_dataset(args.data)

    train_episodes = [
        episode for episode in episodes
        if episode["split"] == "train"
    ]

    evaluation_episodes = [
        episode for episode in episodes
        if episode["split"] in {
            "validation", "test", "benchmark"
        }
    ]

    training_texts = [
        labels[episode["episode_id"]]
        for episode in train_episodes
    ]

    print(f"Training episodes:       {len(train_episodes)}")
    print(f"Evaluation episodes:     {len(evaluation_episodes)}")
    print(f"Language model:          Character 4-gram")
    print(f"Alphabet size:           {ALPHABET_SIZE}")
    print(f"Restarts per episode:    {args.restarts}")
    print(f"Iterations per restart: {args.iterations}")
    print(f"Worker processes:        {args.workers}")

    print("\nBuilding character language model...")

    language_model = CharacterLanguageModel(
        training_texts
    )

    print(
        f"Training characters:     "
        f"{language_model.total_characters:,}"
    )

    print(
        f"Distinct training chars: "
        f"{len(language_model.character_counts)}"
    )

    # Direct mapping baseline for all splits.
    direct_results = []

    for episode in episodes:
        expected = labels[episode["episode_id"]]

        mapping = extract_support_mapping(
            episode["support_ciphertext"],
            episode["support_plaintext"],
        )

        ciphertext = episode["query_ciphertext"]

        known_positions = sum(
            char in mapping for char in ciphertext
        )

        correct = sum(
            mapping.get(cipher_char) == plain_char
            for cipher_char, plain_char
            in zip(ciphertext, expected)
            if cipher_char in mapping
        )

        direct_results.append({
            "episode_id": episode["episode_id"],
            "split": episode["split"],
            "coverage": known_positions / len(ciphertext),
            "accuracy": correct / known_positions
            if known_positions else 0.0,
        })

    print("\nDirect mapping baseline")
    print("=" * 70)

    for split in ["train", "validation", "test", "benchmark"]:
        selected = [
            r for r in direct_results
            if r["split"] == split
        ]

        if not selected:
            continue

        avg_coverage = sum(
            r["coverage"] for r in selected
        ) / len(selected)

        avg_accuracy = sum(
            r["accuracy"] for r in selected
        ) / len(selected)

        print(
            f"{split:12} "
            f"coverage={avg_coverage * 100:6.2f}%  "
            f"known-map accuracy={avg_accuracy * 100:6.2f}%"
        )

    # Conventional solver on held-out splits only.
    print("\nRunning conventional solver...")
    print("Training split is excluded from solver evaluation.")

    tasks = [
        (
            episode,
            labels[episode["episode_id"]],
            index,
        )
        for index, episode in enumerate(evaluation_episodes)
    ]

    if args.workers > 1:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=initialise_worker,
            initargs=(language_model, args),
        ) as executor:
            results = list(executor.map(worker, tasks))
    else:
        initialise_worker(language_model, args)
        results = [
            worker(task) for task in tasks
        ]

    print("\n" + "=" * 70)
    print("CONVENTIONAL SOLVER RESULTS")
    print("=" * 70)

    for split in ["validation", "test", "benchmark"]:
        print_report(results, split)

    print("\n" + "=" * 70)
    print("INDIVIDUAL EPISODE RESULTS")
    print("=" * 70)

    for result in sorted(
        results,
        key=lambda r: (
            r["split"],
            r["episode_id"],
        ),
    ):
        print(
            f"{result['episode_id']:20} "
            f"direct={result['direct_coverage'] * 100:6.2f}% "
            f"solver={result['solver_accuracy'] * 100:6.2f}% "
            f"exact={'YES' if result['exact'] else 'NO'} "
            f"unknown={result['unknown_symbols']}"
        )

    output_path = args.data / "baseline_results.json"

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "character_4gram_simulated_annealing",
                "training_split": "train",
                "evaluation_splits": [
                    "validation",
                    "test",
                    "benchmark",
                ],
                "iterations": args.iterations,
                "restarts": args.restarts,
                "seed": args.seed,
                "results": results,
            },
            f,
            indent=2,
        )

    print("\nResults saved to:")
    print(output_path)

    print("\nBASELINE RUN COMPLETE")


if __name__ == "__main__":
    main()