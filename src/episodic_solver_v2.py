import argparse
import json
import math
import random
import re
import string
import os

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from substitution_solver import LanguageScorer

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "flycipher_v2"

ALPHABET = string.ascii_uppercase
SCORER = None


# --------------------------------------------------
# TEXT UTILITIES
# --------------------------------------------------

def letters(text):
    return "".join(
        c for c in text.upper()
        if c in ALPHABET
    )


def split_at_fraction(text, fraction):
    """
    Find a word boundary using letter count.
    The caller must apply the same character position
    to the aligned plaintext and ciphertext.
    """
    words = list(re.finditer(r"\S+", text))

    if len(words) < 2:
        return text, len(text)

    target = len(letters(text)) * fraction / 100

    best_pos = words[1].start()
    best_difference = float("inf")

    for word in words[1:]:
        pos = word.start()
        difference = abs(len(letters(text[:pos])) - target)

        if difference < best_difference:
            best_difference = difference
            best_pos = pos

    return text[:best_pos], best_pos

def decrypt(text, key):
    """Key maps ciphertext A-Z to plaintext A-Z."""
    return text.upper().translate(str.maketrans(ALPHABET, key))


# --------------------------------------------------
# SUPPORT ASSOCIATIVE MEMORY
# --------------------------------------------------

def build_fixed_mapping(ciphertext, plaintext):
    cipher = letters(ciphertext)
    plain = letters(plaintext)

    if len(cipher) != len(plain):
        raise ValueError("Support ciphertext/plaintext lengths differ")

    forward = {}
    reverse = {}

    for c, p in zip(cipher, plain):
        if c in forward and forward[c] != p:
            raise ValueError(f"Conflicting mapping for cipher symbol {c}")

        if p in reverse and reverse[p] != c:
            raise ValueError(f"Non-injective support mapping for plaintext {p}")

        forward[c] = p
        reverse[p] = c

    return forward


def make_initial_key(fixed, rng):
    """
    Construct a complete substitution key while preserving
    every mapping learned from support.
    """
    key = [""] * 26

    for cipher_symbol, plain_symbol in fixed.items():
        key[ord(cipher_symbol) - 65] = plain_symbol

    free_cipher = [
        i for i, value in enumerate(key)
        if not value
    ]

    used_plain = set(fixed.values())
    free_plain = [
        c for c in ALPHABET
        if c not in used_plain
    ]

    rng.shuffle(free_plain)

    for cipher_index, plain_symbol in zip(free_cipher, free_plain):
        key[cipher_index] = plain_symbol

    return "".join(key), free_cipher


# --------------------------------------------------
# CONSTRAINED LANGUAGE-MODEL SEARCH
# --------------------------------------------------

def solve_query(
    ciphertext,
    fixed,
    scorer,
    restarts,
    iterations,
    seed,
):
    """
    Search for the unknown part of the substitution key.

    Fixed support mappings cannot be changed.
    Mutations only swap plaintext assignments between
    cipher symbols that were not observed in support.
    """
    rng = random.Random(seed)

    if len(fixed) == 26:
        key, _ = make_initial_key(fixed, rng)
        return key, decrypt(ciphertext, key), scorer.score(
            decrypt(ciphertext, key)
        )

    best_global_key = None
    best_global_text = None
    best_global_score = float("-inf")

    for restart in range(restarts):
        current_key, free_cipher = make_initial_key(fixed, rng)
        current_text = decrypt(ciphertext, current_key)
        current_score = scorer.score(current_text)

        if current_score > best_global_score:
            best_global_score = current_score
            best_global_key = current_key
            best_global_text = current_text

        if len(free_cipher) < 2:
            continue

        best_restart_score = current_score
        best_restart_key = current_key
        best_restart_text = current_text

        for step in range(iterations):
            progress = step / max(iterations - 1, 1)

            temperature = (
                0.05 * (0.0001 / 0.05) ** progress
            )

            candidate = list(current_key)

            a, b = rng.sample(free_cipher, 2)
            candidate[a], candidate[b] = candidate[b], candidate[a]

            candidate_key = "".join(candidate)
            candidate_text = decrypt(ciphertext, candidate_key)
            candidate_score = scorer.score(candidate_text)

            difference = candidate_score - current_score

            if (
                difference > 0
                or rng.random() < math.exp(
                    max(-700, difference / max(temperature, 1e-12))
                )
            ):
                current_key = candidate_key
                current_text = candidate_text
                current_score = candidate_score

            if current_score > best_restart_score:
                best_restart_score = current_score
                best_restart_key = current_key
                best_restart_text = current_text

        if best_restart_score > best_global_score:
            best_global_score = best_restart_score
            best_global_key = best_restart_key
            best_global_text = best_restart_text

    return best_global_key, best_global_text, best_global_score


# --------------------------------------------------
# EPISODE EVALUATION
# --------------------------------------------------

def init_worker():
    global SCORER
    SCORER = LanguageScorer()


def evaluate_episode(args):
    ep, query_plaintext, fraction, restarts, iterations, seed = args

    full_cipher = (
        ep["support_ciphertext"] + ep["query_ciphertext"]
    )
    full_plain = (
        ep["support_plaintext"] + query_plaintext
    )

    if len(letters(full_cipher)) != len(letters(full_plain)):
        raise ValueError(f"Full passage length mismatch: {ep['episode_id']}")

    support_c, split_pos = split_at_fraction(full_cipher, fraction)
    support_p = full_plain[:split_pos]
    query_c = full_cipher[split_pos:]
    query_p = full_plain[split_pos:]

    support_c_letters = letters(support_c)
    support_p_letters = letters(support_p)
    query_c_letters = letters(query_c)
    target = letters(query_p)

    if len(support_c_letters) != len(support_p_letters):
        raise ValueError("Support alignment error")

    if len(query_c_letters) != len(target):
        raise ValueError("Query alignment error")

    fixed = build_fixed_mapping(support_c, support_p)

    # Direct associative-memory baseline.
    baseline_prediction = "".join(
        fixed.get(c, "?")
        for c in query_c_letters
    )

    baseline_correct = sum(
        a == b
        for a, b in zip(baseline_prediction, target)
    )

    # Constrained language-model inference.
    key, prediction_text, score = solve_query(
        query_c,
        fixed,
        SCORER,
        restarts,
        iterations,
        seed,
    )

        # DEBUG: verify that the solver preserves support mappings.
    key_mapping_errors = [
        (c, p, key[ord(c) - 65])
        for c, p in fixed.items()
        if key[ord(c) - 65] != p
    ]

    decoded_check = letters(decrypt(query_c, key))

    known_positions = [
        i for i, c in enumerate(query_c_letters)
        if c in fixed
    ]

    known_mapping_errors = [
        (
            query_c_letters[i],
            baseline_prediction[i],
            decoded_check[i],
        )
        for i in known_positions
        if baseline_prediction[i] != decoded_check[i]
    ]

    print(
        f"\nDEBUG {ep['episode_id']}: "
        f"key_errors={len(key_mapping_errors)}, "
        f"known_position_errors={len(known_mapping_errors)}",
        flush=True,
    )

    if key_mapping_errors or known_mapping_errors:
        raise RuntimeError(
            f"Support mapping invariant failed for {ep['episode_id']}. "
            f"Key errors: {key_mapping_errors[:5]}. "
            f"Position errors: {known_mapping_errors[:5]}"
        )

    prediction = letters(prediction_text)

    if len(prediction) != len(target):
        raise ValueError("Solver prediction length mismatch")

    solver_correct = sum(
        a == b
        for a, b in zip(prediction, target)
    )

    known = sum(c in fixed for c in query_c_letters)

    return {
        "episode_id": ep["episode_id"],
        "support_fraction": fraction,
        "fixed_symbols": len(fixed),
        "query_letters": len(target),
        "known_letters": known,
        "baseline_correct": baseline_correct,
        "solver_correct": solver_correct,
        "baseline_accuracy": 100 * baseline_correct / max(1, len(target)),
        "solver_accuracy": 100 * solver_correct / max(1, len(target)),
        "language_score": score,
        "key": key,
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher v2 constrained episodic inference"
    )

    parser.add_argument(
        "--split",
        choices=("validation", "test", "benchmark"),
        default="validation",
    )
    parser.add_argument(
        "--fractions",
        nargs="+",
        type=int,
        default=[5],
    )
    parser.add_argument("--restarts", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
    )
    parser.add_argument("--seed", type=int, default=20261220)

    args = parser.parse_args()

    folder = DATA / args.split

    episodes = [
        json.loads(line)
        for line in (folder / "episodes.jsonl").read_text().splitlines()
    ]

    labels = {
        item["episode_id"]: item["query_plaintext"]
        for item in (
            json.loads(line)
            for line in (folder / "query_labels.jsonl").read_text().splitlines()
        )
    }

    print("FLYCIPHER V2 - CONSTRAINED EPISODIC INFERENCE")
    print("=" * 72)
    print("Split:", args.split)
    print("Episodes:", len(episodes))
    print("Restarts:", args.restarts)
    print("Iterations per restart:", args.iterations)
    print("Workers:", args.workers)
    print("Support fractions:", args.fractions)

    for fraction in args.fractions:
        if not 1 <= fraction <= 99:
            raise ValueError("Support fractions must be between 1 and 99")

        tasks = [
            (
                ep,
                labels[ep["episode_id"]],
                fraction,
                args.restarts,
                args.iterations,
                args.seed + i * 1009 + fraction * 7919,
            )
            for i, ep in enumerate(episodes)
        ]

        print(f"\nSUPPORT = {fraction}%")
        print("-" * 72)

        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_worker,
        ) as executor:
            results = list(executor.map(evaluate_episode, tasks))

        total_query = 0
        total_known = 0
        total_baseline = 0
        total_solver = 0

        for result in results:
            total_query += result["query_letters"]
            total_known += result["known_letters"]
            total_baseline += result["baseline_correct"]
            total_solver += result["solver_correct"]

            print(
                f"{result['episode_id']:30} "
                f"Known={result['fixed_symbols']:2}/26 "
                f"Coverage={100*result['known_letters']/result['query_letters']:6.2f}% "
                f"Baseline={result['baseline_accuracy']:6.2f}% "
                f"Solver={result['solver_accuracy']:6.2f}%"
            )

        baseline_accuracy = 100 * total_baseline / max(1, total_query)
        solver_accuracy = 100 * total_solver / max(1, total_query)
        coverage = 100 * total_known / max(1, total_query)

        print("-" * 72)
        print(f"Query letters:             {total_query:,}")
        print(f"Support coverage:          {coverage:.2f}%")
        print(f"Associative baseline:      {baseline_accuracy:.2f}%")
        print(f"Constrained LM solver:     {solver_accuracy:.2f}%")
        print(f"Improvement:               {solver_accuracy-baseline_accuracy:+.2f} pp")


if __name__ == "__main__":
    main()
