import argparse
import json
import os
import random
import re
import string

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from episodic_solver_v2 import (
    ALPHABET,
    DATA,
    SCORER,
    letters,
    split_at_fraction,
    decrypt,
    build_fixed_mapping,
    solve_query,
)
from substitution_solver import LanguageScorer


GLOBAL_SCORER = None


# --------------------------------------------------
# WORKER INITIALISATION
# --------------------------------------------------

def init_worker():
    global GLOBAL_SCORER
    GLOBAL_SCORER = LanguageScorer()


# --------------------------------------------------
# EPISODE EVALUATION
# --------------------------------------------------

def evaluate_episode(args):
    ep, query_plaintext, fraction, restarts, iterations, seed = args

    full_cipher = (
        ep["support_ciphertext"] + ep["query_ciphertext"]
    )

    full_plain = (
        ep["support_plaintext"] + query_plaintext
    )

    if len(letters(full_cipher)) != len(letters(full_plain)):
        raise ValueError(
            f"Full passage alignment error: {ep['episode_id']}"
        )

    # Use one shared character boundary.
    support_c, split_pos = split_at_fraction(
        full_cipher, fraction
    )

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

    # ----------------------------------------------
    # A. ASSOCIATIVE MEMORY ONLY
    # ----------------------------------------------

    associative_prediction = "".join(
        fixed.get(c, "?")
        for c in query_c_letters
    )

    associative_correct = sum(
        a == b
        for a, b in zip(associative_prediction, target)
    )

    # ----------------------------------------------
    # B. LANGUAGE MODEL ONLY
    # ----------------------------------------------
    # No support mappings are passed to the solver.

    lm_key, lm_text, lm_score = solve_query(
        query_c,
        {},
        GLOBAL_SCORER,
        restarts,
        iterations,
        seed,
    )

    lm_prediction = letters(lm_text)

    if len(lm_prediction) != len(target):
        raise ValueError("Language-only prediction length mismatch")

    lm_correct = sum(
        a == b
        for a, b in zip(lm_prediction, target)
    )

    # ----------------------------------------------
    # C. HYBRID: ASSOCIATIVE + LANGUAGE MODEL
    # ----------------------------------------------

    hybrid_key, hybrid_text, hybrid_score = solve_query(
        query_c,
        fixed,
        GLOBAL_SCORER,
        restarts,
        iterations,
        seed,
    )

    hybrid_prediction = letters(hybrid_text)

    if len(hybrid_prediction) != len(target):
        raise ValueError("Hybrid prediction length mismatch")

    # Verify every known support mapping is preserved.
    for c, p in fixed.items():
        if hybrid_key[ord(c) - 65] != p:
            raise RuntimeError(
                f"Hybrid changed known mapping: {c} -> {p}"
            )

    hybrid_correct = sum(
        a == b
        for a, b in zip(hybrid_prediction, target)
    )

    # ----------------------------------------------
    # RESULTS
    # ----------------------------------------------

    n = max(1, len(target))

    return {
        "episode_id": ep["episode_id"],
        "fraction": fraction,
        "query_letters": len(target),
        "fixed_symbols": len(fixed),

        "associative_correct": associative_correct,
        "lm_correct": lm_correct,
        "hybrid_correct": hybrid_correct,

        "associative_accuracy": 100 * associative_correct / n,
        "lm_accuracy": 100 * lm_correct / n,
        "hybrid_accuracy": 100 * hybrid_correct / n,

        "associative_exact": associative_correct == len(target),
        "lm_exact": lm_correct == len(target),
        "hybrid_exact": hybrid_correct == len(target),

        "lm_score": lm_score,
        "hybrid_score": hybrid_score,
    }


# --------------------------------------------------
# AGGREGATION
# --------------------------------------------------

def summarise(results):
    total_letters = sum(r["query_letters"] for r in results)

    systems = {
        "Associative only": "associative",
        "Language model only": "lm",
        "Hybrid": "hybrid",
    }

    summary = {}

    for name, prefix in systems.items():
        correct = sum(
            r[f"{prefix}_correct"]
            for r in results
        )

        exact = sum(
            r[f"{prefix}_exact"]
            for r in results
        )

        summary[name] = {
            "accuracy": 100 * correct / max(1, total_letters),
            "exact": exact,
            "episodes": len(results),
        }

    return summary


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher V2 ablation study"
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
        default=[1, 2, 5],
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
        for line in (
            folder / "episodes.jsonl"
        ).read_text().splitlines()
    ]

    labels = {
        item["episode_id"]: item["query_plaintext"]
        for item in (
            json.loads(line)
            for line in (
                folder / "query_labels.jsonl"
            ).read_text().splitlines()
        )
    }

    print("=" * 76)
    print("FLYCIPHER V2 - ABLATION STUDY")
    print("=" * 76)

    print("Split:", args.split)
    print("Episodes:", len(episodes))
    print("Support fractions:", args.fractions)
    print("Restarts:", args.restarts)
    print("Iterations:", args.iterations)
    print("Workers:", args.workers)

    all_summaries = {}

    for fraction in args.fractions:

        if not 1 <= fraction <= 99:
            raise ValueError(
                "Support fractions must be between 1 and 99"
            )

        print("\n" + "=" * 76)
        print(f"SUPPORT = {fraction}%")
        print("=" * 76)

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

        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_worker,
        ) as executor:

            results = list(
                executor.map(evaluate_episode, tasks)
            )

        for r in results:
            print(
                f"{r['episode_id']:30} "
                f"Known={r['fixed_symbols']:2}/26 "
                f"Assoc={r['associative_accuracy']:6.2f}% "
                f"LM={r['lm_accuracy']:6.2f}% "
                f"Hybrid={r['hybrid_accuracy']:6.2f}%"
            )

        summary = summarise(results)
        all_summaries[str(fraction)] = summary

        print("-" * 76)
        print(
            f"{'SYSTEM':24}"
            f"{'ACCURACY':>14}"
            f"{'EXACT':>14}"
        )

        for name, values in summary.items():
            print(
                f"{name:24}"
                f"{values['accuracy']:13.2f}%"
                f"{values['exact']:10}/{len(results)}"
            )

        print("-" * 76)

        lm_gain = (
            summary["Hybrid"]["accuracy"]
            - summary["Language model only"]["accuracy"]
        )

        hybrid_gain = (
            summary["Hybrid"]["accuracy"]
            - summary["Associative only"]["accuracy"]
        )

        print(
            f"Hybrid vs associative: "
            f"{hybrid_gain:+.2f} percentage points"
        )

        print(
            f"Hybrid vs language-only: "
            f"{lm_gain:+.2f} percentage points"
        )

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    output_dir = DATA / "ablation_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = (
        output_dir / f"ablation_{args.split}.json"
    )

    output_file.write_text(
        json.dumps(
            {
                "split": args.split,
                "fractions": args.fractions,
                "restarts": args.restarts,
                "iterations": args.iterations,
                "seed": args.seed,
                "summaries": all_summaries,
            },
            indent=2,
        )
    )

    print("\nSaved summary:", output_file)
    print("\nABLATION STUDY COMPLETE")


if __name__ == "__main__":
    main()
