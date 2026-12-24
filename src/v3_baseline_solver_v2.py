
#!/usr/bin/env python3

"""
FLYCIPHER V3 — CONVENTIONAL BASELINE SOLVER V2

Improvements over v3_baseline_solver.py:
1. Restricts candidate plaintext symbols to the observed training/support alphabet.
2. Uses interpolated character n-gram probabilities with additive smoothing.
3. Allows abstention when a plaintext symbol cannot be identified from
   training or support evidence.
4. Reports both macro-averaged and character-weighted (micro) metrics.
5. Uses parallel processing across independent episodes.

The query plaintext is used ONLY for final evaluation.
"""

import argparse
import json
import math
import random
import zlib

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


DATA_DIR = Path("data/flycipher_v3")

TRAIN_TEXTS = None


# ============================================================
# DATA
# ============================================================

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def load_dataset():
    episodes = load_jsonl(DATA_DIR / "episodes.jsonl")
    labels = load_jsonl(DATA_DIR / "query_labels.jsonl")

    labels_by_id = {
        record["episode_id"]: record["query_plaintext"]
        for record in labels
    }

    return episodes, labels_by_id


def initialise_worker(train_texts):
    global TRAIN_TEXTS
    TRAIN_TEXTS = train_texts


# ============================================================
# CHARACTER LANGUAGE MODEL
# ============================================================

class CharacterLanguageModel:

    """
    Interpolated character 4-gram model.

    P(c | history) combines:
        unigram probability
        bigram probability
        trigram probability
        4-gram probability

    Higher-order contexts receive more weight when they have
    sufficient observations.

    Additive smoothing prevents zero probabilities.
    """

    def __init__(
        self,
        texts,
        alphabet,
        alpha=0.1,
        backoff_strength=5.0,
    ):
        self.alphabet = set(alphabet)
        self.vocab_size = max(1, len(self.alphabet))

        self.alpha = alpha
        self.backoff_strength = backoff_strength

        self.unigrams = Counter()

        self.ngrams = {
            2: defaultdict(Counter),
            3: defaultdict(Counter),
            4: defaultdict(Counter),
        }

        self.context_totals = {
            2: Counter(),
            3: Counter(),
            4: Counter(),
        }

        self.total_characters = 0

        self._train(texts)

    def _train(self, texts):

        for text in texts:

            for i, character in enumerate(text):

                self.unigrams[character] += 1
                self.total_characters += 1

                for order in (2, 3, 4):

                    if i < order - 1:
                        continue

                    context = text[i - order + 1:i]
                    target = character

                    self.ngrams[order][context][target] += 1
                    self.context_totals[order][context] += 1

    def log_probability(self, character, history):

        """
        Calculate an interpolated conditional probability.
        """

        unigram_count = self.unigrams.get(character, 0)

        denominator = (
            self.total_characters
            + self.alpha * self.vocab_size
        )

        probability = (
            unigram_count + self.alpha
        ) / denominator

        # Add progressively higher-order context information.
        for order in (2, 3, 4):

            context_length = order - 1

            if len(history) < context_length:
                continue

            context = history[-context_length:]

            context_total = self.context_totals[order].get(
                context, 0
            )

            if context_total == 0:
                continue

            observed_count = self.ngrams[order][context].get(
                character, 0
            )

            maximum_likelihood = (
                observed_count / context_total
            )

            interpolation_weight = (
                context_total
                / (context_total + self.backoff_strength)
            )

            probability = (
                interpolation_weight * maximum_likelihood
                + (1.0 - interpolation_weight) * probability
            )

        return math.log(max(probability, 1e-300))

    def score(self, decoded_characters):

        """
        Score a candidate decryption.

        None represents an unidentifiable character.
        Such positions receive a uniform uncertainty penalty,
        and the language-model context is reset across them.
        """

        total_score = 0.0
        history = ""

        unknown_log_probability = -math.log(self.vocab_size)

        for character in decoded_characters:

            if character is None:

                total_score += unknown_log_probability
                history = ""
                continue

            total_score += self.log_probability(
                character,
                history,
            )

            history = (history + character)[-3:]

        if not decoded_characters:
            return float("-inf")

        return total_score / len(decoded_characters)


# ============================================================
# SUPPORT MAPPING
# ============================================================

def extract_support_mapping(episode):

    """
    Build the known cipher -> plaintext mapping.

    The support mapping is fixed during optimisation.
    """

    ciphertext = episode["support_ciphertext"]
    plaintext = episode["support_plaintext"]

    if len(ciphertext) != len(plaintext):
        raise ValueError(
            f"Support length mismatch: {episode['episode_id']}"
        )

    mapping = {}

    for cipher_character, plain_character in zip(
        ciphertext, plaintext
    ):

        if cipher_character in mapping:

            if mapping[cipher_character] != plain_character:
                raise ValueError(
                    "Support mapping is inconsistent: "
                    f"{episode['episode_id']}"
                )

        mapping[cipher_character] = plain_character

    # A monoalphabetic substitution must be bijective.
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(
            "Support mapping is not bijective: "
            f"{episode['episode_id']}"
        )

    return mapping


# ============================================================
# DECRYPTION AND SEARCH
# ============================================================

def decode_query(
    ciphertext,
    known_mapping,
    unknown_symbols,
    assignment,
):

    unknown_mapping = dict(zip(unknown_symbols, assignment))

    decoded = []

    for character in ciphertext:

        if character in known_mapping:
            decoded.append(known_mapping[character])

        elif character in unknown_mapping:
            decoded.append(unknown_mapping[character])

        else:
            decoded.append(None)

    return decoded


def build_initial_assignment(
    ciphertext,
    known_mapping,
    unknown_symbols,
    candidate_symbols,
    language_model,
):

    """
    Frequency-based starting assignment.

    Frequent cipher symbols are initially paired with frequent
    available plaintext symbols.

    If there are more unknown cipher symbols than candidate
    plaintext symbols, the remaining positions are left unmapped.
    """

    cipher_frequencies = Counter(ciphertext)

    ordered_cipher = sorted(
        unknown_symbols,
        key=lambda c: (
            -cipher_frequencies[c],
            ord(c),
        ),
    )

    ordered_plain = sorted(
        candidate_symbols,
        key=lambda c: (
            -language_model.unigrams.get(c, 0),
            ord(c),
        ),
    )

    assignment = {
        cipher_character: None
        for cipher_character in unknown_symbols
    }

    for cipher_character, plain_character in zip(
        ordered_cipher,
        ordered_plain,
    ):
        assignment[cipher_character] = plain_character

    return [
        assignment[character]
        for character in unknown_symbols
    ]


def optimise_assignment(
    ciphertext,
    known_mapping,
    unknown_symbols,
    candidate_symbols,
    language_model,
    iterations,
    restarts,
    seed,
):

    """
    Simulated annealing over unknown cipher-symbol assignments.

    Moves:
        - swap two cipher-symbol assignments
        - replace one assignment with an unused plaintext symbol
        - leave a symbol unmapped

    Known support mappings are never changed.
    """

    if not unknown_symbols:

        return [], language_model.score(
            decode_query(
                ciphertext,
                known_mapping,
                [],
                [],
            )
        )

    candidate_symbols = list(candidate_symbols)

    best_assignment = None
    best_score = float("-inf")

    for restart in range(restarts):

        rng = random.Random(seed + restart * 100003)

        current = build_initial_assignment(
            ciphertext,
            known_mapping,
            unknown_symbols,
            candidate_symbols,
            language_model,
        )

        def evaluate(assignment):

            decoded = decode_query(
                ciphertext,
                known_mapping,
                unknown_symbols,
                assignment,
            )

            return language_model.score(decoded)

        current_score = evaluate(current)

        if current_score > best_score:
            best_score = current_score
            best_assignment = current.copy()

        for step in range(iterations):

            proposal = current.copy()

            # Gradually reduce the temperature.
            fraction = step / max(1, iterations - 1)

            temperature = (
                0.03 * (1.0 - fraction)
                + 0.0002 * fraction
            )

            move = rng.random()

            if move < 0.55 and len(proposal) >= 2:

                # Swap two assignments.
                i, j = rng.sample(range(len(proposal)), 2)
                proposal[i], proposal[j] = (
                    proposal[j],
                    proposal[i],
                )

            else:

                # Replace one assignment with an unused candidate,
                # or abstain by setting it to None.
                i = rng.randrange(len(proposal))

                used_elsewhere = {
                    value
                    for index, value in enumerate(proposal)
                    if index != i and value is not None
                }

                unused = [
                    symbol
                    for symbol in candidate_symbols
                    if symbol not in used_elsewhere
                ]

                options = unused + [None]

                proposal[i] = rng.choice(options)

            proposal_score = evaluate(proposal)

            difference = proposal_score - current_score

            accept = (
                difference >= 0
                or rng.random() < math.exp(
                    max(-700.0, difference / temperature)
                )
            )

            if accept:
                current = proposal
                current_score = proposal_score

            if current_score > best_score:
                best_score = current_score
                best_assignment = current.copy()

    return best_assignment, best_score


# ============================================================
# EPISODE SOLVER
# ============================================================

def solve_episode(task):

    episode, true_plaintext, iterations, restarts, base_seed = task

    episode_id = episode["episode_id"]

    known_mapping = extract_support_mapping(episode)

    ciphertext = episode["query_ciphertext"]

    unknown_symbols = sorted(
        set(ciphertext) - set(known_mapping),
        key=ord,
    )

    known_plaintext_symbols = set(known_mapping.values())

    # Only characters supported by training plaintext or the
    # current episode's known support plaintext are candidates.
    training_alphabet = set(
        character
        for text in TRAIN_TEXTS
        for character in text
    )

    support_plaintext = episode["support_plaintext"]

    candidate_alphabet = (
        training_alphabet | set(support_plaintext)
    )

    candidate_symbols = sorted(
        candidate_alphabet - known_plaintext_symbols,
        key=ord,
    )

    # Build an episode-specific language model.
    # The support plaintext is legitimate information available
    # to the solver; the query plaintext is NOT included.
    language_model = CharacterLanguageModel(
        texts=TRAIN_TEXTS + [support_plaintext],
        alphabet=candidate_alphabet,
    )

    # Stable seed independent of Python's randomised hash().
    episode_seed = (
        base_seed
        + zlib.crc32(episode_id.encode("utf-8"))
    )

    assignment, search_score = optimise_assignment(
        ciphertext=ciphertext,
        known_mapping=known_mapping,
        unknown_symbols=unknown_symbols,
        candidate_symbols=candidate_symbols,
        language_model=language_model,
        iterations=iterations,
        restarts=restarts,
        seed=episode_seed,
    )

    decoded = decode_query(
        ciphertext,
        known_mapping,
        unknown_symbols,
        assignment,
    )

    prediction = "".join(
        character if character is not None else "\uFFFD"
        for character in decoded
    )

    if len(prediction) != len(true_plaintext):
        raise ValueError(
            f"Prediction length mismatch: {episode_id}"
        )

    correct = sum(
        predicted == actual
        for predicted, actual in zip(
            prediction,
            true_plaintext,
        )
    )

    known_positions = sum(
        character in known_mapping
        for character in ciphertext
    )

    known_correct = sum(
        known_mapping.get(cipher_character) == plain_character
        for cipher_character, plain_character in zip(
            ciphertext,
            true_plaintext,
        )
        if cipher_character in known_mapping
    )

    # Evaluate whether the inferred mapping for each unknown
    # cipher symbol matches its actual mapping.
    actual_symbol_mapping = {}

    for cipher_character, plain_character in zip(
        ciphertext,
        true_plaintext,
    ):
        actual_symbol_mapping[cipher_character] = plain_character

    predicted_symbol_mapping = dict(
        zip(unknown_symbols, assignment)
    )

    unknown_mapping_correct = sum(
        predicted_symbol_mapping.get(symbol) is not None
        and predicted_symbol_mapping[symbol]
        == actual_symbol_mapping[symbol]
        for symbol in unknown_symbols
        if symbol in actual_symbol_mapping
    )

    return {
        "episode_id": episode_id,
        "split": episode["split"],
        "category": episode["category"],
        "query_characters": len(true_plaintext),
        "correct_characters": correct,
        "accuracy": correct / max(1, len(true_plaintext)),
        "direct_known_positions": known_positions,
        "direct_coverage": known_positions / max(1, len(ciphertext)),
        "direct_known_correct": known_correct,
        "unknown_cipher_symbols": len(unknown_symbols),
        "unknown_mapping_correct": unknown_mapping_correct,
        "exact_recovery": prediction == true_plaintext,
        "search_score": search_score,
    }


# ============================================================
# REPORTING
# ============================================================

def summarise_split(results, split):

    selected = [
        result
        for result in results
        if result["split"] == split
    ]

    if not selected:
        return None

    total_characters = sum(
        result["query_characters"]
        for result in selected
    )

    total_correct = sum(
        result["correct_characters"]
        for result in selected
    )

    total_known = sum(
        result["direct_known_positions"]
        for result in selected
    )

    total_known_correct = sum(
        result["direct_known_correct"]
        for result in selected
    )

    macro_accuracy = sum(
        result["accuracy"]
        for result in selected
    ) / len(selected)

    macro_coverage = sum(
        result["direct_coverage"]
        for result in selected
    ) / len(selected)

    exact = sum(
        result["exact_recovery"]
        for result in selected
    )

    return {
        "episodes": len(selected),
        "characters": total_characters,
        "macro_accuracy": macro_accuracy,
        "micro_accuracy": total_correct / max(1, total_characters),
        "macro_direct_coverage": macro_coverage,
        "micro_direct_coverage": total_known / max(1, total_characters),
        "direct_known_mapping_accuracy": (
            total_known_correct / max(1, total_known)
        ),
        "exact_recoveries": exact,
        "exact_recovery_rate": exact / len(selected),
    }


def print_report(results):

    print("\n" + "=" * 72)
    print("FLYCIPHER V3 — CONVENTIONAL BASELINE V2")
    print("=" * 72)

    for split in ("validation", "test", "benchmark"):

        summary = summarise_split(results, split)

        if summary is None:
            continue

        print(f"\n{split.upper()}")
        print("-" * 72)

        print(f"Episodes:                       {summary['episodes']}")
        print(f"Query characters:               {summary['characters']:,}")

        print(
            f"Direct coverage (macro):        "
            f"{summary['macro_direct_coverage'] * 100:.2f}%"
        )

        print(
            f"Direct coverage (micro):        "
            f"{summary['micro_direct_coverage'] * 100:.2f}%"
        )

        print(
            f"Known mapping accuracy:         "
            f"{summary['direct_known_mapping_accuracy'] * 100:.2f}%"
        )

        print(
            f"Solver accuracy (macro):        "
            f"{summary['macro_accuracy'] * 100:.2f}%"
        )

        print(
            f"Solver accuracy (micro):        "
            f"{summary['micro_accuracy'] * 100:.2f}%"
        )

        print(
            f"Exact recoveries:               "
            f"{summary['exact_recoveries']}/{summary['episodes']}"
        )

        print(
            f"Exact recovery rate:            "
            f"{summary['exact_recovery_rate'] * 100:.2f}%"
        )

    print("\n" + "=" * 72)
    print("INDIVIDUAL EPISODE RESULTS")
    print("=" * 72)

    for split in ("validation", "test", "benchmark"):

        selected = sorted(
            [
                result
                for result in results
                if result["split"] == split
            ],
            key=lambda result: result["episode_id"],
        )

        if not selected:
            continue

        print(f"\n{split.upper()}")

        for result in selected:

            print(
                f"{result['episode_id']:<22}"
                f"accuracy={result['accuracy'] * 100:6.2f}%  "
                f"direct={result['direct_coverage'] * 100:6.2f}%  "
                f"exact={str(result['exact_recovery'])}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="FlyCipher V3 conventional baseline V2"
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
        default=8,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )

    args = parser.parse_args()

    if args.iterations < 1 or args.restarts < 1:
        raise ValueError("Iterations and restarts must be positive.")

    episodes, labels = load_dataset()

    train_episodes = [
        episode
        for episode in episodes
        if episode["split"] == "train"
    ]

    evaluation_episodes = [
        episode
        for episode in episodes
        if episode["split"] in (
            "validation",
            "test",
            "benchmark",
        )
    ]

    # Only training query plaintext enters the global language model.
    train_texts = [
        labels[episode["episode_id"]]
        for episode in train_episodes
    ]

    training_characters = sum(
        len(text)
        for text in train_texts
    )

    training_alphabet = set(
        character
        for text in train_texts
        for character in text
    )

    print("=" * 72)
    print("FLYCIPHER V3 — CONVENTIONAL BASELINE V2")
    print("=" * 72)

    print(f"Training episodes:       {len(train_episodes)}")
    print(f"Evaluation episodes:     {len(evaluation_episodes)}")
    print(f"Training characters:     {training_characters:,}")
    print(f"Training alphabet size:  {len(training_alphabet)}")
    print("Cipher alphabet size:    128")
    print("Language model:          Interpolated character 4-gram")
    print(f"Restarts per episode:    {args.restarts}")
    print(f"Iterations per restart:  {args.iterations}")
    print(f"Worker processes:        {args.workers}")

    tasks = [
        (
            episode,
            labels[episode["episode_id"]],
            args.iterations,
            args.restarts,
            args.seed,
        )
        for episode in evaluation_episodes
    ]

    print("\nSolving evaluation episodes...")

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(train_texts,),
    ) as executor:

        results = list(
            executor.map(solve_episode, tasks)
        )

    results.sort(
        key=lambda result: (
            result["split"],
            result["episode_id"],
        )
    )

    print_report(results)

    output = {
        "configuration": {
            "alphabet_size": 128,
            "language_model": "interpolated_character_4gram",
            "iterations": args.iterations,
            "restarts": args.restarts,
            "workers": args.workers,
            "seed": args.seed,
            "candidate_policy": (
                "training_plaintext_alphabet_union_support_plaintext"
            ),
            "query_plaintext_used_for_optimisation": False,
            "support_mapping_locked": True,
        },
        "summaries": {
            split: summarise_split(results, split)
            for split in (
                "validation",
                "test",
                "benchmark",
            )
        },
        "episodes": results,
    }

    output_path = DATA_DIR / "baseline_results_v2.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=True,
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
