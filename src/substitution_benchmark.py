
from pathlib import Path
import argparse
import csv
import random
import re
import time
import string

from substitution_solver import LanguageScorer, solve

BASE = Path(__file__).resolve().parents[1]
ALPHABET = string.ascii_uppercase


def letters_only(text):
    return re.sub(r"[^A-Z]", "", text.upper())


def generate_ciphertext(plaintext, rng):
    """
    Generate a random monoalphabetic substitution.
    The encryption key is not passed to the solver.
    """
    shuffled = list(ALPHABET)
    rng.shuffle(shuffled)

    encryption_key = "".join(shuffled)

    table = str.maketrans(
        ALPHABET,
        encryption_key
    )

    ciphertext = plaintext.upper().translate(table)

    return ciphertext


def calculate_accuracy(expected, recovered):
    expected = letters_only(expected)
    recovered = letters_only(recovered)

    if len(expected) != len(recovered):
        return 0.0

    correct = sum(
        a == b for a, b in zip(expected, recovered)
    )

    return correct / len(expected) * 100


def main():

    parser = argparse.ArgumentParser(
        description="FlyCipher automated substitution benchmark"
    )

    parser.add_argument(
        "--file",
        default="examples/plain.txt"
    )

    parser.add_argument(
        "--tests",
        type=int,
        default=20
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=3
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=20000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2026
    )

    args = parser.parse_args()

    plaintext_path = BASE / args.file

    if not plaintext_path.exists():
        raise FileNotFoundError(plaintext_path)

    plaintext = plaintext_path.read_text(
        encoding="utf-8"
    ).upper()

    if len(letters_only(plaintext)) < 50:
        raise ValueError(
            "Benchmark plaintext should contain at least 50 letters."
        )

    print("\nFLYCIPHER V2 - AUTOMATED BENCHMARK")
    print("=" * 65)
    print("Plaintext:", args.file)
    print("Tests:", args.tests)
    print("Restarts per test:", args.restarts)
    print("Iterations per restart:", args.iterations)
    print("Plaintext letters:", len(letters_only(plaintext)))

    scorer = LanguageScorer()
    rng = random.Random(args.seed)

    results = []

    total_start = time.perf_counter()

    for test_number in range(1, args.tests + 1):

        print("\n" + "=" * 65)
        print(f"BENCHMARK TEST {test_number}/{args.tests}")
        print("=" * 65)

        ciphertext = generate_ciphertext(
            plaintext,
            rng
        )

        start = time.perf_counter()

        # The solver receives ciphertext only.
        recovered_key, recovered_text, score = solve(
            ciphertext=ciphertext,
            scorer=scorer,
            restarts=args.restarts,
            iterations=args.iterations,
            seed=args.seed + test_number * 1000
        )

        elapsed = time.perf_counter() - start

        accuracy = calculate_accuracy(
            plaintext,
            recovered_text
        )

        exact = (
            letters_only(plaintext)
            == letters_only(recovered_text)
        )

        results.append({
            "test": test_number,
            "accuracy_percent": round(accuracy, 2),
            "exact_recovery": exact,
            "score": round(score, 6),
            "runtime_seconds": round(elapsed, 3)
        })

        print("\nTEST RESULT")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Exact recovery: {'YES' if exact else 'NO'}")
        print(f"Score: {score:.6f}")
        print(f"Runtime: {elapsed:.2f} seconds")

    total_elapsed = time.perf_counter() - total_start

    exact_count = sum(
        result["exact_recovery"]
        for result in results
    )

    average_accuracy = sum(
        result["accuracy_percent"]
        for result in results
    ) / len(results)

    average_runtime = sum(
        result["runtime_seconds"]
        for result in results
    ) / len(results)

    output_dir = BASE / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "substitution_benchmark.csv"

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "test",
                "accuracy_percent",
                "exact_recovery",
                "score",
                "runtime_seconds"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n\nFINAL BENCHMARK SUMMARY")
    print("=" * 65)
    print(f"Tests completed: {len(results)}")
    print(
        f"Exact recoveries: {exact_count}/{len(results)}"
    )
    print(
        f"Exact recovery rate: "
        f"{exact_count / len(results) * 100:.2f}%"
    )
    print(
        f"Average letter accuracy: {average_accuracy:.2f}%"
    )
    print(
        f"Average runtime per test: {average_runtime:.2f} seconds"
    )
    print(
        f"Total benchmark runtime: {total_elapsed:.2f} seconds"
    )

    print("\nSaved results:", output_file)


if __name__ == "__main__":
    main()
