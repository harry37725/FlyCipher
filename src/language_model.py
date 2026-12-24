
from pathlib import Path
from collections import Counter
import argparse
import csv
import math
import re

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "language"


def load_space_counts(filename):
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
            if len(parts) == 2:
                word, count = parts
                if word.isalpha():
                    counts[word.upper()] = int(count)
    return counts


def make_log_model(counts, smoothing=0.1):
    total = sum(counts.values())
    floor = math.log10(smoothing / total)

    probabilities = {
        gram: math.log10(count / total)
        for gram, count in counts.items()
    }

    return probabilities, floor, total


def score_ngrams(text, model, n):
    probabilities, floor, _ = model
    text = re.sub("[^A-Z]", "", text.upper())

    if len(text) < n:
        return None

    scores = [
        probabilities.get(text[i:i+n], floor)
        for i in range(len(text) - n + 1)
    ]

    return sum(scores) / len(scores)


def score_words(text, model):
    probabilities, floor, _ = model
    words = re.findall(r"[A-Z]+", text.upper())

    if not words:
        return None, 0.0

    scores = [probabilities.get(word, floor) for word in words]
    unknown = sum(word not in probabilities for word in words)

    return sum(scores) / len(scores), unknown / len(words)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True)
    args = parser.parse_args()

    text = Path(args.file).read_text(encoding="utf-8")

    bigrams = make_log_model(
        load_space_counts("english_bigrams.txt")
    )
    trigrams = make_log_model(load_trigrams())
    quadgrams = make_log_model(
        load_space_counts("english_quadgrams.txt")
    )
    words = make_log_model(load_words())

    print("FLYCIPHER LANGUAGE MODEL")
    print("=" * 55)
    print("Input:", args.file)
    print("Letters:", sum(c.isalpha() for c in text))

    print("\nLoaded frequency entries:")
    print("Bigrams:", len(bigrams[0]))
    print("Trigrams:", len(trigrams[0]))
    print("Quadgrams:", len(quadgrams[0]))
    print("Words:", len(words[0]))

    print("\nAverage log-probability scores:")
    print("(Higher / less negative is generally better.)")

    print("Bigram: ", score_ngrams(text, bigrams, 2))
    print("Trigram:", score_ngrams(text, trigrams, 3))
    print("Quadgram:", score_ngrams(text, quadgrams, 4))

    word_score, unknown_rate = score_words(text, words)
    print("Word:   ", word_score)
    print("Unknown word rate:", f"{unknown_rate:.1%}")


if __name__ == "__main__":
    main()
