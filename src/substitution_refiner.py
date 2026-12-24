from pathlib import Path
import argparse
import csv
import itertools
import string

from substitution_solver import (
    BASE,
    ALPHABET,
    LanguageScorer,
    decrypt,
    solve,
)


def refine_key(ciphertext, initial_key, scorer, max_rounds=100):
    """
    Repeatedly test every pairwise key swap.

    Apply the best strictly improving swap in each round.
    Stop when no swap improves the score.
    """

    key = initial_key
    plaintext = decrypt(ciphertext, key)
    score = scorer.score(plaintext)

    print("\nSTARTING LOCAL KEY REFINEMENT")
    print("=" * 65)
    print(f"Initial score: {score:.8f}")

    history = []

    for round_number in range(1, max_rounds + 1):
        best_candidate_key = key
        best_candidate_text = plaintext
        best_candidate_score = score

        improvements = 0

        # Test all 26 choose 2 = 325 possible swaps.
        for i, j in itertools.combinations(range(26), 2):
            candidate = list(key)
            candidate[i], candidate[j] = candidate[j], candidate[i]
            candidate_key = "".join(candidate)

            candidate_text = decrypt(ciphertext, candidate_key)
            candidate_score = scorer.score(candidate_text)

            if candidate_score > best_candidate_score:
                best_candidate_key = candidate_key
                best_candidate_text = candidate_text
                best_candidate_score = candidate_score

            improvements += 1

        if best_candidate_score <= score:
            print(f"\nNo improving swap found in round {round_number}.")
            break

        improvement = best_candidate_score - score

        key = best_candidate_key
        plaintext = best_candidate_text
        score = best_candidate_score

        history.append({
            "round": round_number,
            "score": score,
            "improvement": improvement,
        })

        print(
            f"Round {round_number:03d} | "
            f"Score: {score:.8f} | "
            f"Gain: {improvement:.8f}"
        )

    return key, plaintext, score, history


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher substitution key local refinement"
    )

    parser.add_argument(
        "--file",
        default="examples/substitution_cipher.txt"
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=10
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
        "--max-rounds",
        type=int,
        default=100
    )

    parser.add_argument(
        "--output",
        default="results/substitution_refined.txt"
    )

    args = parser.parse_args()

    input_path = BASE / args.file

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    ciphertext = input_path.read_text(
        encoding="utf-8"
    ).upper()

    print("\nFLYCIPHER V2.3 - SUBSTITUTION REFINER")
    print("=" * 65)
    print("Input:", args.file)
    print("Letters:", sum(c in ALPHABET for c in ciphertext))
    print("Annealing restarts:", args.restarts)
    print("Iterations per restart:", args.iterations)

    scorer = LanguageScorer()

    # Stage 1: obtain an initial key from simulated annealing.
    initial_key, initial_text, initial_score = solve(
        ciphertext,
        scorer,
        restarts=args.restarts,
        iterations=args.iterations,
        seed=args.seed,
    )

    # Stage 2: systematically refine the substitution key.
    key, plaintext, score, history = refine_key(
        ciphertext,
        initial_key,
        scorer,
        max_rounds=args.max_rounds,
    )

    # Save the final result.
    output_path = BASE / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        "FLYCIPHER SUBSTITUTION REFINEMENT\n"
        + "=" * 65 + "\n\n"
        + f"Initial score: {initial_score:.8f}\n"
        + f"Final score:   {score:.8f}\n"
        + f"Improvement:   {score - initial_score:.8f}\n\n"
        + f"Cipher alphabet: {ALPHABET}\n"
        + f"Plain alphabet:  {key}\n\n"
        + "RECOVERED PLAINTEXT\n"
        + "=" * 65 + "\n\n"
        + plaintext
        + "\n",
        encoding="utf-8",
    )

    print("\nREFINEMENT SUMMARY")
    print("=" * 65)
    print(f"Initial score: {initial_score:.8f}")
    print(f"Final score:   {score:.8f}")
    print(f"Score gain:    {score - initial_score:.8f}")
    print(f"Refinement rounds: {len(history)}")
    print("Saved:", output_path)

    print("\nRECOVERED PLAINTEXT")
    print("=" * 65)
    print(plaintext)


if __name__ == "__main__":
    main()