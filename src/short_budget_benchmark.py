
import argparse
import csv
import os
import random
import re
import string
import time

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO

from substitution_solver import LanguageScorer, solve


ALPHABET = string.ascii_uppercase
WORKER_SCORER = None

CONFIGS = {
    "baseline": (3, 20000),
    "extended": (10, 30000),
    "intensive": (30, 50000),
}


def letters_only(text):
    return re.sub(r"[^A-Z]", "", text.upper())


def encrypt(plaintext, seed):
    rng = random.Random(seed)
    shuffled = list(ALPHABET)
    rng.shuffle(shuffled)

    mapping = str.maketrans(
        ALPHABET,
        "".join(shuffled)
    )
    return plaintext.translate(mapping)


def extract_segment(text, start_letter, target_letters):
    text = text.upper()

    positions = [
        i for i, char in enumerate(text)
        if char in ALPHABET
    ]

    start = positions[start_letter]
    end = positions[start_letter + target_letters - 1] + 1

    # Expand to word boundaries.
    while start > 0 and text[start - 1].isalpha():
        start -= 1

    while end < len(text) and text[end].isalpha():
        end += 1

    return text[start:end].strip()


def build_cases(corpus_path, number_of_cases, seed):
    text = Path(corpus_path).read_text(
        encoding="utf-8",
        errors="ignore"
    )

    positions = [
        i for i, char in enumerate(text.upper())
        if char in ALPHABET
    ]

    if len(positions) < 1000:
        raise RuntimeError(
            "Corpus is too short. Use the combined benchmark corpus."
        )

    rng = random.Random(seed)
    cases = []
    selected_starts = []

    attempts = 0

    while len(cases) < number_of_cases and attempts < 10000:
        attempts += 1

        target = rng.randint(50, 100)
        start_letter = rng.randint(0, len(positions) - target)

        # Keep test windows reasonably separated.
        if any(
            abs(start_letter - previous) < 120
            for previous in selected_starts
        ):
            continue

        plaintext = extract_segment(
            text,
            start_letter,
            target
        )

        count = len(letters_only(plaintext))

        if count < 50 or count > 120:
            continue

        case_id = len(cases)
        key_seed = seed + case_id * 1009 + 17

        cases.append({
            "case_id": case_id,
            "plaintext": plaintext,
            "ciphertext": encrypt(plaintext, key_seed),
            "letters": count,
            "solver_seed": seed + case_id * 1009 + 500,
        })

        selected_starts.append(start_letter)

    if len(cases) != number_of_cases:
        raise RuntimeError(
            f"Could generate only {len(cases)} of "
            f"{number_of_cases} requested cases."
        )

    return cases


def init_worker():
    global WORKER_SCORER
    WORKER_SCORER = LanguageScorer()


def run_experiment(case, config_name, restarts, iterations):
    start = time.perf_counter()

    # The solver receives only ciphertext.
    with redirect_stdout(StringIO()):
        key, recovered, score = solve(
            ciphertext=case["ciphertext"],
            scorer=WORKER_SCORER,
            restarts=restarts,
            iterations=iterations,
            seed=case["solver_seed"],
        )

    elapsed = time.perf_counter() - start

    expected = letters_only(case["plaintext"])
    actual = letters_only(recovered)

    correct = sum(
        a == b for a, b in zip(expected, actual)
    )

    accuracy = correct / len(expected) if expected else 0.0

    return {
        "case_id": case["case_id"],
        "config": config_name,
        "letters": len(expected),
        "accuracy": accuracy,
        "exact": expected == actual,
        "score": score,
        "runtime": elapsed,
        "recovered_length": len(actual),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Controlled short-message search-budget benchmark"
    )

    parser.add_argument(
        "--corpus",
        default="data/benchmark_long/combined_passages.txt"
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=10
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261220
    )

    args = parser.parse_args()

    print("\nFLYCIPHER SHORT-MESSAGE SEARCH EXPERIMENT")
    print("=" * 65)

    cases = build_cases(
        args.corpus,
        args.cases,
        args.seed
    )

    print(f"Fixed ciphertexts: {len(cases)}")
    print(f"Search configurations: {len(CONFIGS)}")
    print(f"Total experiments: {len(cases) * len(CONFIGS)}")

    print("\nSearch budgets:")
    for name, (restarts, iterations) in CONFIGS.items():
        print(
            f"{name:<12} {restarts:>3} restarts "
            f"x {iterations:,} iterations"
        )

    total_workers = min(
        max(1, args.workers),
        len(cases) * len(CONFIGS),
        os.cpu_count() or 1
    )

    print(f"\nWorker processes: {total_workers}")
    print("\nRunning controlled experiments...\n")

    experiments = []

    for case in cases:
        for config_name, (restarts, iterations) in CONFIGS.items():
            experiments.append((
                case,
                config_name,
                restarts,
                iterations
            ))

    results = []
    wall_start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=total_workers,
        initializer=init_worker
    ) as executor:

        futures = {
            executor.submit(
                run_experiment,
                case,
                config_name,
                restarts,
                iterations
            ): (case["case_id"], config_name)
            for case, config_name, restarts, iterations in experiments
        }

        completed = 0

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1

            status = "EXACT" if result["exact"] else "PARTIAL"

            print(
                f"[{completed:02d}/{len(experiments):02d}] "
                f"Case {result['case_id'] + 1:02d} "
                f"{result['config']:<10} "
                f"{result['accuracy'] * 100:6.2f}% "
                f"{result['runtime']:7.2f}s "
                f"{status}"
            )

    wall_time = time.perf_counter() - wall_start
    results.sort(
        key=lambda r: (
            r["case_id"],
            list(CONFIGS).index(r["config"])
        )
    )

    output = Path("results/short_budget_benchmark.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "case_id",
        "config",
        "letters",
        "accuracy",
        "exact",
        "score",
        "runtime",
        "recovered_length",
    ]

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\n\nRESULTS BY SEARCH CONFIGURATION")
    print("=" * 65)

    for config_name in CONFIGS:
        group = [
            r for r in results
            if r["config"] == config_name
        ]

        exact_count = sum(r["exact"] for r in group)
        average_accuracy = sum(
            r["accuracy"] for r in group
        ) / len(group)

        average_runtime = sum(
            r["runtime"] for r in group
        ) / len(group)

        print(f"\n{config_name.upper()}")
        print(f"Tests: {len(group)}")
        print(f"Exact recoveries: {exact_count}/{len(group)}")
        print(
            f"Exact recovery rate: "
            f"{exact_count / len(group) * 100:.2f}%"
        )
        print(
            f"Average letter accuracy: "
            f"{average_accuracy * 100:.2f}%"
        )
        print(
            f"Average solver runtime: "
            f"{average_runtime:.2f}s"
        )

    # Paired comparison: same ciphertext under every configuration.
    print("\n\nPAIRED CASE COMPARISON")
    print("=" * 65)
    print("Case     Baseline    Extended    Intensive")

    for case_id in range(len(cases)):
        row = []

        for config_name in CONFIGS:
            result = next(
                r for r in results
                if r["case_id"] == case_id
                and r["config"] == config_name
            )

            row.append(
                f"{result['accuracy'] * 100:7.2f}%"
            )

        print(
            f"{case_id + 1:>4}     "
            + "   ".join(row)
        )

    print("\n\nFINAL SUMMARY")
    print("=" * 65)
    print(f"Total experiments: {len(results)}")
    print(f"Wall-clock runtime: {wall_time:.2f}s")
    print(f"Worker processes: {total_workers}")
    print(f"CSV saved: {output.resolve()}")


if __name__ == "__main__":
    main()
