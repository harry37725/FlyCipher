
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import argparse
import csv
import io
import os
import random
import re
import time

from substitution_solver import LanguageScorer, solve

BASE = Path(__file__).resolve().parents[1]
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Each worker gets its own scorer, loaded once.
WORKER_SCORER = None


def init_worker():
    global WORKER_SCORER
    WORKER_SCORER = LanguageScorer()


def letters_only(text):
    return re.sub(r"[^A-Z]", "", text.upper())


def load_passages(directory):
    directory = Path(directory)

    if not directory.is_absolute():
        directory = BASE / directory

    if not directory.exists():
        raise FileNotFoundError(directory)

    passages = []
    seen = set()

    for path in sorted(directory.glob("*.txt")):
        text = path.read_text(encoding="utf-8").upper()
        normalized = letters_only(text)

        if len(normalized) < 150:
            print(f"Skipping {path.name}: fewer than 150 letters")
            continue

        if normalized in seen:
            print(f"Skipping {path.name}: duplicate passage")
            continue

        seen.add(normalized)

        passages.append({
            "name": path.name,
            "text": text
        })

    return passages


def encrypt(plaintext, seed):
    rng = random.Random(seed)

    shuffled = list(ALPHABET)
    rng.shuffle(shuffled)

    encryption_key = "".join(shuffled)

    table = str.maketrans(
        ALPHABET,
        encryption_key
    )

    return plaintext.translate(table)


def calculate_accuracy(expected, recovered):
    expected = letters_only(expected)
    recovered = letters_only(recovered)

    if len(expected) != len(recovered):
        return 0.0

    correct = sum(
        a == b for a, b in zip(expected, recovered)
    )

    return 100.0 * correct / len(expected)


def run_experiment(task):
    """
    Executed independently inside a worker process.
    The original plaintext and encryption key are never
    passed to the solver.
    """

    index, name, plaintext, seed, restarts, iterations = task

    ciphertext = encrypt(plaintext, seed)

    start = time.perf_counter()

    # Suppress solver output so parallel workers do not
    # interleave their terminal output.
    with redirect_stdout(io.StringIO()):
        key, recovered, score = solve(
            ciphertext=ciphertext,
            scorer=WORKER_SCORER,
            restarts=restarts,
            iterations=iterations,
            seed=seed + 500
        )

    elapsed = time.perf_counter() - start

    accuracy = calculate_accuracy(
        plaintext,
        recovered
    )

    exact = (
        letters_only(plaintext)
        == letters_only(recovered)
    )

    return {
        "test": index,
        "passage": name,
        "letters": len(letters_only(plaintext)),
        "accuracy_percent": round(accuracy, 2),
        "exact_recovery": exact,
        "score": round(score, 6),
        "runtime_seconds": round(elapsed, 3)
    }


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher parallel multi-passage benchmark"
    )

    parser.add_argument(
        "--corpus",
        default="data/benchmark_corpus"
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
        "--workers",
        type=int,
        default=0,
        help="0 = automatically select CPU worker count"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261219
    )

    args = parser.parse_args()

    if args.tests < 1 or args.restarts < 1 or args.iterations < 1:
        parser.error("tests, restarts and iterations must be positive")

    passages = load_passages(args.corpus)

    if len(passages) < args.tests:
        raise ValueError(
            f"Need {args.tests} distinct passages, "
            f"but only found {len(passages)} usable files."
        )

    passages = passages[:args.tests]

    available_cpus = os.cpu_count() or 1

    workers = (
        min(available_cpus, args.tests)
        if args.workers == 0
        else min(args.workers, args.tests)
    )

    if workers < 1:
        raise ValueError("Workers must be at least 1")

    print("\nFLYCIPHER V2.1 - PARALLEL BENCHMARK")
    print("=" * 65)
    print("Passages:", len(passages))
    print("Available logical CPUs:", available_cpus)
    print("Workers:", workers)
    print("Restarts per test:", args.restarts)
    print("Iterations per restart:", args.iterations)
    print("Total candidate iterations:",
          args.tests * args.restarts * args.iterations)

    tasks = []

    for i, passage in enumerate(passages, start=1):
        tasks.append((
            i,
            passage["name"],
            passage["text"],
            args.seed + i * 1000,
            args.restarts,
            args.iterations
        ))

    results = []
    start_total = time.perf_counter()

    print("\nStarting worker processes...")

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_worker
    ) as executor:

        futures = {
            executor.submit(run_experiment, task): task[0]
            for task in tasks
        }

        for future in as_completed(futures):
            result = future.result()
            results.append(result)

            print(
                f"Completed {result['test']:02d}/{args.tests} | "
                f"{result['passage']} | "
                f"Accuracy: {result['accuracy_percent']:.2f}% | "
                f"Exact: {result['exact_recovery']} | "
                f"Time: {result['runtime_seconds']:.2f}s"
            )

    total_elapsed = time.perf_counter() - start_total
    results.sort(key=lambda item: item["test"])

    exact_count = sum(
        result["exact_recovery"] for result in results
    )

    average_accuracy = sum(
        result["accuracy_percent"] for result in results
    ) / len(results)

    average_runtime = sum(
        result["runtime_seconds"] for result in results
    ) / len(results)

    output_dir = BASE / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "parallel_benchmark.csv"

    fields = [
        "test",
        "passage",
        "letters",
        "accuracy_percent",
        "exact_recovery",
        "score",
        "runtime_seconds"
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\nFINAL BENCHMARK SUMMARY")
    print("=" * 65)
    print(f"Completed tests: {len(results)}")
    print(f"Exact recoveries: {exact_count}/{len(results)}")
    print(f"Exact recovery rate: {exact_count / len(results) * 100:.2f}%")
    print(f"Average letter accuracy: {average_accuracy:.2f}%")
    print(f"Average solver runtime: {average_runtime:.2f}s")
    print(f"Total wall-clock runtime: {total_elapsed:.2f}s")
    print(f"Worker processes: {workers}")
    print(f"\nSaved: {output_file}")


if __name__ == "__main__":
    main()
