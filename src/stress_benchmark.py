
import argparse
import csv
import random
import re
import string
import time
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO

from substitution_solver import LanguageScorer, solve


ALPHABET = string.ascii_uppercase
WORKER_SCORER = None

PROFILES = {
    "short": (50, 100, True),
    "medium": (150, 300, True),
    "long": (500, 1000, True),
    "no_spaces": (150, 300, False),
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


def extract_segment(text, minimum, maximum, rng):
    """Extract a random passage containing approximately the requested letters."""
    text = text.upper()
    positions = [i for i, char in enumerate(text) if char in ALPHABET]

    if len(positions) < maximum:
        return None

    target = rng.randint(minimum, maximum)
    start_letter = rng.randint(0, len(positions) - target)

    start = positions[start_letter]
    end = positions[start_letter + target - 1] + 1

    # Expand to nearby word boundaries where possible.
    while start > 0 and text[start - 1].isalpha():
        start -= 1

    while end < len(text) and text[end].isalpha():
        end += 1

    return text[start:end].strip()


def load_corpus(directory):
    files = sorted(Path(directory).glob("*.txt"))
    passages = []

    for path in files:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if len(letters_only(text)) >= 100:
            passages.append((path.name, text))

    if not passages:
        raise RuntimeError(
            f"No usable .txt passages found in {directory}"
        )

    return passages


def build_tasks(passages, tests_per_profile, base_seed):
    rng = random.Random(base_seed)
    tasks = []
    task_id = 0

    for profile, (minimum, maximum, keep_spaces) in PROFILES.items():
        eligible = [
            item for item in passages
            if len(letters_only(item[1])) >= maximum
        ]

        if not eligible:
            print(
                f"WARNING: Skipping {profile}: "
                f"no corpus passage has at least {maximum} letters."
            )
            continue

        for _ in range(tests_per_profile):
            source_name, source_text = rng.choice(eligible)

            plaintext = extract_segment(
                source_text, minimum, maximum, rng
            )

            if plaintext is None:
                continue

            if not keep_spaces:
                plaintext = letters_only(plaintext)

            # Ensure the test has enough letters after extraction.
            letter_count = len(letters_only(plaintext))
            if letter_count < minimum:
                continue

            key_seed = base_seed + task_id * 1009 + 17
            ciphertext = encrypt(plaintext, key_seed)

            tasks.append({
                "id": task_id,
                "profile": profile,
                "source": source_name,
                "plaintext": plaintext,
                "ciphertext": ciphertext,
                "letters": letter_count,
                "solver_seed": base_seed + task_id * 1009 + 500,
            })

            task_id += 1

    return tasks


def init_worker():
    global WORKER_SCORER
    WORKER_SCORER = LanguageScorer()


def run_experiment(task, restarts, iterations):
    start = time.perf_counter()

    # The solver receives ciphertext only.
    with redirect_stdout(StringIO()):
        key, recovered, score = solve(
            ciphertext=task["ciphertext"],
            scorer=WORKER_SCORER,
            restarts=restarts,
            iterations=iterations,
            seed=task["solver_seed"],
        )

    elapsed = time.perf_counter() - start

    expected = letters_only(task["plaintext"])
    actual = letters_only(recovered)

    compared = min(len(expected), len(actual))
    correct = sum(
        expected[i] == actual[i]
        for i in range(compared)
    )

    accuracy = correct / len(expected) if expected else 0.0
    exact = expected == actual

    return {
        "id": task["id"],
        "profile": task["profile"],
        "source": task["source"],
        "letters": task["letters"],
        "accuracy": accuracy,
        "exact": exact,
        "score": score,
        "runtime": elapsed,
        "recovered_length": len(actual),
    }


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher substitution solver stress benchmark"
    )

    parser.add_argument(
        "--corpus",
        default="data/benchmark_corpus"
    )
    parser.add_argument(
        "--tests-per-profile",
        type=int,
        default=10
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
        help="0 = automatic, otherwise specify worker count"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261219
    )

    args = parser.parse_args()

    print("\nFLYCIPHER STRESS TEST")
    print("=" * 65)

    passages = load_corpus(args.corpus)
    print(f"Corpus passages loaded: {len(passages)}")

    tasks = build_tasks(
        passages,
        args.tests_per_profile,
        args.seed
    )

    if not tasks:
        raise RuntimeError(
            "No tests could be generated. Add longer passages to the corpus."
        )

    cpu_count = os.cpu_count() or 1
    workers = args.workers if args.workers > 0 else min(8, cpu_count, len(tasks))
    workers = min(workers, len(tasks))

    print(f"Tests generated: {len(tasks)}")
    print(f"Worker processes: {workers}")
    print(f"Restarts per test: {args.restarts}")
    print(f"Iterations per restart: {args.iterations}")
    print(f"Total search iterations: {len(tasks) * args.restarts * args.iterations:,}")
    print("\nRunning tests...\n")

    results = []
    wall_start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_worker
    ) as executor:

        futures = {
            executor.submit(
                run_experiment,
                task,
                args.restarts,
                args.iterations
            ): task
            for task in tasks
        }

        for future in as_completed(futures):
            result = future.result()
            results.append(result)

            status = "EXACT" if result["exact"] else "PARTIAL"
            print(
                f"[{result['id'] + 1:03d}] "
                f"{result['profile']:<10} "
                f"{result['accuracy'] * 100:6.2f}% "
                f"{result['runtime']:7.2f}s "
                f"{status}"
            )

    wall_time = time.perf_counter() - wall_start
    results.sort(key=lambda item: item["id"])

    output_path = Path("results/stress_benchmark.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id", "profile", "source", "letters",
        "accuracy", "exact", "score",
        "runtime", "recovered_length"
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n\nRESULTS BY TEST PROFILE")
    print("=" * 65)

    for profile in PROFILES:
        group = [
            result for result in results
            if result["profile"] == profile
        ]

        if not group:
            continue

        exact_count = sum(result["exact"] for result in group)
        avg_accuracy = sum(r["accuracy"] for r in group) / len(group)
        avg_runtime = sum(r["runtime"] for r in group) / len(group)

        print(f"\n{profile.upper()}")
        print(f"Tests: {len(group)}")
        print(f"Exact recoveries: {exact_count}/{len(group)}")
        print(f"Exact recovery rate: {exact_count / len(group) * 100:.2f}%")
        print(f"Average letter accuracy: {avg_accuracy * 100:.2f}%")
        print(f"Average solver runtime: {avg_runtime:.2f}s")

    total_exact = sum(result["exact"] for result in results)
    average_accuracy = sum(r["accuracy"] for r in results) / len(results)

    print("\n\nFINAL STRESS TEST SUMMARY")
    print("=" * 65)
    print(f"Completed tests: {len(results)}")
    print(f"Exact recoveries: {total_exact}/{len(results)}")
    print(f"Overall exact recovery rate: {total_exact / len(results) * 100:.2f}%")
    print(f"Average letter accuracy: {average_accuracy * 100:.2f}%")
    print(f"Total wall-clock runtime: {wall_time:.2f}s")
    print(f"Worker processes: {workers}")
    print(f"Results saved: {output_path.resolve()}")


if __name__ == "__main__":
    main()
