
import argparse
import csv
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO

from short_budget_benchmark import (
    build_cases,
    init_worker,
    letters_only,
)
from substitution_solver import solve

WORKER_SCORER = None


def worker_init():
    global WORKER_SCORER
    from substitution_solver import LanguageScorer
    WORKER_SCORER = LanguageScorer()


def run_trial(case, trial):
    # Five different initial random seeds, same ciphertext.
    solver_seed = case["solver_seed"] + trial * 100003

    start = time.perf_counter()

    with redirect_stdout(StringIO()):
        key, recovered, score = solve(
            ciphertext=case["ciphertext"],
            scorer=WORKER_SCORER,
            restarts=10,
            iterations=30000,
            seed=solver_seed,
        )

    elapsed = time.perf_counter() - start

    expected = letters_only(case["plaintext"])
    actual = letters_only(recovered)

    correct = sum(a == b for a, b in zip(expected, actual))
    accuracy = correct / len(expected) if expected else 0

    return {
        "case_id": case["case_id"],
        "trial": trial + 1,
        "letters": len(expected),
        "accuracy": accuracy,
        "exact": expected == actual,
        "score": score,
        "runtime": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        default="data/benchmark_long/combined_passages.txt"
    )
    parser.add_argument("--cases", type=int, default=10)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()

    cases = build_cases(args.corpus, args.cases, args.seed)

    jobs = [
        (case, trial)
        for case in cases
        for trial in range(args.trials)
    ]

    workers = min(
        max(1, args.workers),
        len(jobs),
        os.cpu_count() or 1
    )

    print("\nFLYCIPHER RANDOM-SEED EXPERIMENT")
    print("=" * 65)
    print(f"Fixed ciphertexts: {len(cases)}")
    print(f"Independent seeds per ciphertext: {args.trials}")
    print(f"Total experiments: {len(jobs)}")
    print("Search budget: 10 restarts x 30,000 iterations")
    print(f"Workers: {workers}")

    results = []
    start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=worker_init
    ) as executor:

        futures = {
            executor.submit(run_trial, case, trial): (
                case["case_id"], trial
            )
            for case, trial in jobs
        }

        for future in as_completed(futures):
            result = future.result()
            results.append(result)

            status = "EXACT" if result["exact"] else "PARTIAL"

            print(
                f"Case {result['case_id'] + 1:02d} "
                f"Seed {result['trial']} "
                f"{result['accuracy'] * 100:7.2f}% "
                f"{result['runtime']:7.2f}s "
                f"{status}"
            )

    wall_time = time.perf_counter() - start
    results.sort(key=lambda r: (r["case_id"], r["trial"]))

    output = Path("results/short_seed_benchmark.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "case_id", "trial", "letters",
        "accuracy", "exact", "score", "runtime"
    ]

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\n\nRESULTS BY RANDOM SEED")
    print("=" * 65)

    for trial in range(1, args.trials + 1):
        group = [r for r in results if r["trial"] == trial]
        exact = sum(r["exact"] for r in group)
        accuracy = sum(r["accuracy"] for r in group) / len(group)

        print(
            f"Seed {trial}: "
            f"{exact}/{len(group)} exact | "
            f"{accuracy * 100:.2f}% average letter accuracy"
        )

    print("\n\nBEST RESULT PER CIPHERTEXT")
    print("=" * 65)

    best_exact = 0

    for case_id in range(len(cases)):
        group = [r for r in results if r["case_id"] == case_id]
        best = max(group, key=lambda r: r["accuracy"])

        best_exact += best["exact"]

        print(
            f"Case {case_id + 1:02d}: "
            f"{best['accuracy'] * 100:7.2f}% "
            f"(seed {best['trial']})"
        )

    print("\nFINAL SUMMARY")
    print("=" * 65)
    print(f"Total experiments: {len(results)}")
    print(f"Best exact recoveries: {best_exact}/{len(cases)}")
    print(f"Wall-clock runtime: {wall_time:.2f}s")
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
