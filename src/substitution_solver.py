
from pathlib import Path
from collections import Counter
import argparse
import csv
import math
import random
import re
import string

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "language"

ALPHABET = string.ascii_uppercase


# --------------------------------------------------
# LOAD LANGUAGE MODELS
# --------------------------------------------------

def load_ngram_file(filename):
    counts = {}

    with (DATA / filename).open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()

            if len(parts) == 2:
                gram, count = parts
                counts[gram.upper()] = int(count)

    return counts


def load_trigrams():
    counts = {}

    with (DATA / "english_trigrams.csv").open(
        encoding="utf-8", newline=""
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            gram = row["trigram"].strip().upper()
            counts[gram] = int(row["freq"])

    return counts


def load_words():
    counts = {}

    with (DATA / "english_word_frequencies.txt").open(
        encoding="utf-8"
    ) as f:
        for line in f:
            parts = line.strip().lower().split("\t")

            if len(parts) != 2:
                continue

            word, count = parts

            if word.isalpha():
                counts[word.upper()] = int(count)

    return counts


def make_log_model(counts, smoothing=0.1):
    total = sum(counts.values())

    probabilities = {
        gram: math.log10(count / total)
        for gram, count in counts.items()
    }

    floor = math.log10(smoothing / total)

    return probabilities, floor


# --------------------------------------------------
# LANGUAGE SCORING
# --------------------------------------------------

class LanguageScorer:

    def __init__(self):
        print("Loading English language models...")

        self.quadgrams = make_log_model(
            load_ngram_file("english_quadgrams.txt")
        )

        self.trigrams = make_log_model(
            load_trigrams()
        )

        self.bigrams = make_log_model(
            load_ngram_file("english_bigrams.txt")
        )

        self.words = make_log_model(
            load_words()
        )

        print("Language models loaded.")

    @staticmethod
    def ngram_score(text, model, n):
        probabilities, floor = model

        letters = re.sub("[^A-Z]", "", text.upper())

        if len(letters) < n:
            return floor

        scores = [
            probabilities.get(
                letters[i:i+n], floor
            )
            for i in range(len(letters) - n + 1)
        ]

        return sum(scores) / len(scores)

    def word_score(self, text):
        probabilities, floor = self.words

        tokens = re.findall(r"[A-Z]+", text.upper())

        if not tokens:
            return floor

        scores = [
            probabilities.get(word, floor)
            for word in tokens
        ]

        return sum(scores) / len(scores)

    def score(self, text):
        """
        Combined score.

        Quadgrams receive the highest weight.
        Other models provide supporting evidence.
        """

        quad = self.ngram_score(
            text, self.quadgrams, 4
        )

        tri = self.ngram_score(
            text, self.trigrams, 3
        )

        bi = self.ngram_score(
            text, self.bigrams, 2
        )

        word = self.word_score(text)

        return (
            0.65 * quad
            + 0.15 * tri
            + 0.05 * bi
            + 0.15 * word
        )


# --------------------------------------------------
# SUBSTITUTION KEY
# --------------------------------------------------

def random_key(rng):
    letters = list(ALPHABET)
    rng.shuffle(letters)

    return "".join(letters)


def decrypt(ciphertext, key):
    """
    key maps ciphertext alphabet -> plaintext alphabet.
    """

    table = str.maketrans(
        ALPHABET,
        key
    )

    return ciphertext.translate(table)


def mutate_key(key, rng):
    letters = list(key)

    a, b = rng.sample(range(26), 2)

    letters[a], letters[b] = (
        letters[b],
        letters[a]
    )

    return "".join(letters)


# --------------------------------------------------
# SIMULATED ANNEALING
# --------------------------------------------------

def solve(
    ciphertext,
    scorer,
    restarts=30,
    iterations=30000,
    seed=42
):

    rng = random.Random(seed)

    best_global_score = float("-inf")
    best_global_key = None
    best_global_text = None

    print("\nStarting substitution search")
    print("=" * 60)

    for restart in range(1, restarts + 1):

        current_key = random_key(rng)
        current_text = decrypt(
            ciphertext, current_key
        )

        current_score = scorer.score(
            current_text
        )

        best_key = current_key
        best_score = current_score
        best_text = current_text

        initial_temp = 0.05
        final_temp = 0.0001

        for step in range(iterations):

            progress = step / max(
                iterations - 1, 1
            )

            temperature = (
                initial_temp
                * (final_temp / initial_temp) ** progress
            )

            candidate_key = mutate_key(
                current_key, rng
            )

            candidate_text = decrypt(
                ciphertext, candidate_key
            )

            candidate_score = scorer.score(
                candidate_text
            )

            difference = (
                candidate_score - current_score
            )

            accept = (
                difference > 0
                or rng.random()
                < math.exp(
                    min(difference / temperature, 0)
                )
            )

            if accept:
                current_key = candidate_key
                current_text = candidate_text
                current_score = candidate_score

            if current_score > best_score:
                best_key = current_key
                best_score = current_score
                best_text = current_text

            if current_score > best_global_score:
                best_global_score = current_score
                best_global_key = current_key
                best_global_text = current_text

        print(
            f"Restart {restart:02d}/{restarts} | "
            f"Score: {best_score:.5f} | "
            f"Global: {best_global_score:.5f}"
        )

    return (
        best_global_key,
        best_global_text,
        best_global_score
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="FlyCipher substitution cipher solver"
    )

    parser.add_argument(
        "--file",
        default="examples/substitution_cipher.txt"
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=30
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--output",
        default="results/substitution_solution.txt"
    )

    args = parser.parse_args()

    input_path = BASE / args.file

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    ciphertext = input_path.read_text(
        encoding="utf-8"
    )

    ciphertext = ciphertext.upper()

    print("\nFLYCIPHER V2")
    print("=" * 60)
    print("Input:", args.file)
    print("Letters:", sum(c in ALPHABET for c in ciphertext))
    print("Restarts:", args.restarts)
    print("Iterations per restart:", args.iterations)

    scorer = LanguageScorer()

    key, plaintext, score = solve(
        ciphertext,
        scorer,
        restarts=args.restarts,
        iterations=args.iterations,
        seed=args.seed
    )

    print("\nBEST RESULT")
    print("=" * 60)
    print("Score:", score)
    print("Cipher alphabet:", ALPHABET)
    print("Plain alphabet: ", key)

    print("\nRECOVERED PLAINTEXT")
    print("=" * 60)
    print(plaintext)

    output_path = BASE / args.output
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        "FLYCIPHER V2 RESULT\n"
        f"Score: {score}\n"
        f"Cipher alphabet: {ALPHABET}\n"
        f"Plain alphabet: {key}\n\n"
        f"{plaintext}\n",
        encoding="utf-8"
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
