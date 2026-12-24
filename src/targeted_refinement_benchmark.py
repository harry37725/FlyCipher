import argparse
import time
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from short_budget_benchmark import build_cases, letters_only
from substitution_solver import LanguageScorer, solve
from substitution_refiner import refine_key

WORKER_SCORER = None

# The three persistent failures from the previous experiment.
TARGET_CASE_IDS = {1, 3, 6}


def init_worker():
    global WORKER_SCORER
    WORKER_SCORER = LanguageScorer()


def run_case(case, restarts, iterations, max_rounds):
    expected = letters_only(case["plaintext"])

    start = time.perf_counter()

    # Stage 1: original simulated annealing solver.
    with redirect_stdout(StringIO()):
        initial_key, initial_text, initial_score = solve(
            ciphertext=case["ciphertext"],
            scorer=WORKER_SCORER,
            restarts=restarts,
            iterations=iterations,
            seed=case["solver_seed"],
        )

    solver_time = time.perf_counter() - start

    initial_actual = letters_only(initial_text)
    initial_correct = sum(
        a == b for a, b in zip(expected, initial_actual)
    )
    initial_accuracy = initial_correct / len(expected)

    # Stage 2: local key refinement.
    refine_start = time.perf_counter()

    with redirect_stdout(StringIO()):
        final_key, final_text, final_score, history = refine_key(
            ciphertext=case["ciphertext"],
            initial_key=initial_key,
            scorer=WORKER_SCORER,
            max_rounds=max_rounds,
        )

    refine_time = time.perf_counter() - refine_start

    final_actual = letters_only(final_text)
    final_correct = sum(
        a == b for a, b in zip(expected, final_actual)
    )
    final_accuracy = final_correct / len(expected)

    return {
        "case_id": case["case_id"] + 1,
        "letters": len(expected),
        "initial_accuracy": initial_accuracy,
        "final_accuracy": final_accuracy,
        "initial_exact": expected == initial_actual,
        "final_exact": expected == final_actual,
        "initial_score": initial_score,
        "final_score": final_score,
        "score_gain": final_score - initial_score,
        "refinement_rounds": len(history),
        "solver_time": solver_time,
        "refinement_time": refine_time,
        "total_time": solver_time + refine_time,
        "plaintext": final_text,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Targeted substitution refinement benchmark"
    )

    parser.add_argument(
        "--corpus",
        default="data/benchmark_long/combined_passages.txt"
    )
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--max-rounds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3)

    args = parser.parse_args()

    print("\nFLYCIPHER TARGETED REFINEMENT BENCHMARK")
    print("=" * 70)

    # Recreate the exact original ten cases.
    cases = build_cases(
        args.corpus,
        number_of_cases=10,
        seed=args.seed,
    )

    selected = [
        case for case in cases
        if case["case_id"] in TARGET_CASE_IDS
    ]

    print("Recreated original benchmark cases.")
    print("Target cases:", [c["case_id"] + 1 for c in selected])
    print("Solver budget:", args.restarts, "restarts x",
          f"{args.iterations:,}", "iterations")
    print("Refinement maximum rounds:", args.max_rounds)

    workers = min(
        args.workers,
        len(selected),
        os.cpu_count() or 1,
    )

    print("Worker processes:", workers)
    print("\nRunning experiments...\n")

    results = []
    wall_start = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_worker,
    ) as executor:

        futures = [
            executor.submit(
                run_case,
                case,
                args.restarts,
                args.iterations,
                args.max_rounds,
            )
            for case in selected
        ]

        for future in as_completed(futures):
            result = future.result()
            results.append(result)

            print(
                f"Case {result['case_id']:02d} | "
                f"Before: {result['initial_accuracy'] * 100:6.2f}% | "
                f"After: {result['final_accuracy'] * 100:6.2f}% | "
                f"Gain: {result['score_gain']:.6f} | "
                f"Rounds: {result['refinement_rounds']}"
            )

    wall_time = time.perf_counter() - wall_start
    results.sort(key=lambda r: r["case_id"])

    print("\nFINAL COMPARISON")
    print("=" * 70)

    for result in results:
        print(
            f"Case {result['case_id']:02d} | "
            f"{result['letters']:3d} letters | "
            f"{result['initial_accuracy'] * 100:6.2f}% -> "
            f"{result['final_accuracy'] * 100:6.2f}% | "
            f"Solver: {result['solver_time']:.2f}s | "
            f"Refiner: {result['refinement_time']:.2f}s"
        )

    before_exact = sum(r["initial_exact"] for r in results)
    after_exact = sum(r["final_exact"] for r in results)

    before_avg = sum(r["initial_accuracy"] for r in results) / len(results)
    after_avg = sum(r["final_accuracy"] for r in results) / len(results)

    print("\nSUMMARY")
    print("=" * 70)
    print(f"Exact before refinement: {before_exact}/{len(results)}")
    print(f"Exact after refinement:  {after_exact}/{len(results)}")
    print(f"Average accuracy before: {before_avg * 100:.2f}%")
    print(f"Average accuracy after:  {after_avg * 100:.2f}%")
    print(f"Wall-clock time: {wall_time:.2f}s")

    output = Path("results/targeted_refinement_benchmark.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "case_id",
        "letters",
        "initial_accuracy",
        "final_accuracy",
        "initial_exact",
        "final_exact",
        "initial_score",
        "final_score",
        "score_gain",
        "refinement_rounds",
        "solver_time",
        "refinement_time",
        "total_time",
    ]

    import csv

    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for result in results:
            writer.writerow({
                field: result[field]
                for field in fields
            })

    print("Saved:", output)


if __name__ == "__main__":
    main()
