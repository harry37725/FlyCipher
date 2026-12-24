#!/usr/bin/env python3
"""
MB-3.11B — Distributed Exact-Key Recovery + MB-3.10F.1 Fallback

Purpose
-------
Compare three inference paths under the same known-plaintext budget:

1. mb310f1_B_five_windows:
   The frozen MB-3.10F.1 five-window support selector, followed by the
   MB-2.5 baseline and MB-3.4 global-assignment arms (boundary off/on).

2. mb311b_exact_key_direct:
   A ciphertext-only selector chooses one first-occurrence anchor for each
   distinct ciphertext symbol, ranking symbols by frequency. The selected
   plaintext labels reveal the substitution key directly. If the support
   budget is too small to reveal every symbol, uncovered output positions are
   marked with U+FFFD and are counted as incorrect in whole-hidden-text
   accuracy.

3. mb311b_exact_key_hybrid:
   Uses the same exact-key support anchors. If all ciphertext symbols are
   revealed, it decodes directly and skips optimisation. Otherwise it fixes
   the revealed mappings and uses the frozen MB-3.10F.1 MB-2.5 + Hungarian
   boundary-off path for remaining mappings.

Protocol and leakage controls
-----------------------------
- Support positions are selected from ciphertext only.
- Query plaintext is used in the parent process only to reveal the selected
  support labels and to evaluate predictions after workers return.
- Workers receive the complete ciphertext and selected support plaintext;
  hidden plaintext is never sent to a worker.
- Training text for the inference model is built only from the TRAIN split's
  selected five-window support positions, matching MB-3.10F.1's B strategy.
- Distributed support is a different task from prefix-only known plaintext.
  It assumes an oracle/user can reveal plaintext at selected positions across
  the passage. It does not solve the prefix-only task.
- Exact recovery is guaranteed only when every ciphertext symbol appearing
  in the passage has at least one correctly revealed plaintext anchor.

Parallelism
-----------
Episode-level ProcessPoolExecutor; default 4 workers; configurable --workers.
Top-level worker functions and __main__ guard support macOS spawn semantics.
BLAS/OpenMP thread pools are limited to one thread per process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "flycipher_v3"
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from scipy.optimize import linear_sum_assignment

import flycipher_v3_mb25_punctuation as mb25
import flycipher_v3_mb33_structural_learning as mb33


BOUNDARY_WEIGHTS = {"boundary_off": 0.0, "boundary_on": 0.08}
REPLACEMENT = "\uFFFD"
_WORKER_BASE = None
_WORKER_SCORERS = None


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def join_episode_text(episode: Mapping, labels: Mapping[str, str]) -> Tuple[str, str]:
    eid = episode["episode_id"]
    if eid not in labels:
        raise ValueError(f"Missing plaintext label for {eid}")
    ciphertext = episode["support_ciphertext"] + episode["query_ciphertext"]
    plaintext = episode["support_plaintext"] + labels[eid]
    if len(ciphertext) != len(plaintext):
        raise ValueError(
            f"{eid}: ciphertext/plaintext length mismatch "
            f"({len(ciphertext)} != {len(plaintext)})"
        )
    if any(ord(char) > 127 for char in ciphertext + plaintext):
        raise ValueError(f"{eid}: V3 requires 7-bit ASCII only")
    return ciphertext, plaintext


def budget_for(length: int, support_fraction: float) -> int:
    if length <= 1:
        return length
    return min(max(1, round(length * support_fraction)), length - 1)


def contiguous_training_runs(text: str, positions: Iterable[int]) -> List[str]:
    """Keep original adjacency; do not join text across hidden gaps."""
    ordered = sorted(positions)
    if not ordered:
        return []
    runs = []
    start = previous = ordered[0]
    for pos in ordered[1:]:
        if pos != previous + 1:
            runs.append(text[start:previous + 1])
            start = pos
        previous = pos
    runs.append(text[start:previous + 1])
    return [run for run in runs if run]


def allocate_sizes(budget: int, count: int) -> List[int]:
    count = min(count, budget)
    base, remainder = divmod(budget, count)
    return [base + (i < remainder) for i in range(count)]


def disjoint_windows(length: int, budget: int, count: int = 5) -> Set[int]:
    """Same five-disjoint-window support construction as MB-3.10F.1."""
    if budget <= 0:
        return set()
    count = min(count, budget)
    sizes = allocate_sizes(budget, count)
    centres = [int((i + 0.5) * length / count) for i in range(count)]
    selected: Set[int] = set()
    for size, desired in zip(sizes, centres):
        starts = range(max(1, length - size + 1))
        candidates = sorted(
            starts,
            key=lambda start: (abs(start + size // 2 - desired), start),
        )
        chosen = None
        for start in candidates:
            candidate = set(range(start, start + size))
            if not candidate.intersection(selected):
                chosen = candidate
                break
        if chosen is None:
            raise RuntimeError("Could not construct disjoint support windows")
        selected.update(chosen)
    if len(selected) != budget:
        raise RuntimeError(f"Window budget mismatch: {len(selected)} != {budget}")
    return selected


def exact_key_support_positions(
    ciphertext: str, episode_id: str, budget: int
) -> Tuple[Set[int], List[int], List[str]]:
    """Ciphertext-only key anchors plus deterministic distributed fillers.

    Anchor ranking is descending symbol frequency, then ASCII ordinal for
    deterministic ties. Each anchor is the first occurrence of that symbol.
    Once anchors are selected, extra budget positions are filled by a
    deterministic modular permutation seeded only by episode_id.
    """
    n = len(ciphertext)
    if n == 0 or budget <= 0:
        return set(), [], []
    budget = min(budget, n)

    counts = Counter(ciphertext)
    first_position: Dict[str, int] = {}
    for index, char in enumerate(ciphertext):
        if char not in first_position:
            first_position[char] = index

    ranked_symbols = sorted(counts, key=lambda char: (-counts[char], ord(char)))
    anchor_symbols = ranked_symbols[:budget]
    anchor_positions = [first_position[char] for char in anchor_symbols]
    selected = set(anchor_positions)

    # Fill the remaining budget without inspecting plaintext. A modular cycle
    # visits every position exactly once when step and n are coprime.
    needed = budget - len(selected)
    if needed > 0:
        digest = hashlib.sha256(episode_id.encode("utf-8")).digest()
        offset = int.from_bytes(digest[:8], "big") % n
        step = (int.from_bytes(digest[8:16], "big") % n) or 1
        while math.gcd(step, n) != 1:
            step = (step + 1) % n or 1
        for i in range(n):
            pos = (offset + i * step) % n
            if pos not in selected:
                selected.add(pos)
                needed -= 1
                if needed == 0:
                    break

    if len(selected) != budget:
        raise RuntimeError(
            f"Exact-key selector chose {len(selected)} positions; expected {budget}"
        )
    return selected, anchor_positions, anchor_symbols


def select_positions(
    ciphertext: str, episode_id: str, strategy: str, budget: int
) -> Tuple[Set[int], List[int], List[str]]:
    if strategy == "B_five_windows":
        positions = disjoint_windows(len(ciphertext), budget, 5)
        return positions, [], []
    if strategy == "exact_key_frequency_anchors":
        return exact_key_support_positions(ciphertext, episode_id, budget)
    raise ValueError(f"Unknown support strategy: {strategy}")


def build_known_mapping(support_ciphertext: str, support_plaintext: str) -> Dict[str, str]:
    if len(support_ciphertext) != len(support_plaintext):
        raise ValueError("Support ciphertext/plaintext lengths differ")
    mapping: Dict[str, str] = {}
    reverse: Dict[str, str] = {}
    for cipher_char, plain_char in zip(support_ciphertext, support_plaintext):
        if cipher_char in mapping and mapping[cipher_char] != plain_char:
            raise ValueError("Support contains inconsistent cipher-to-plain pairs")
        if plain_char in reverse and reverse[plain_char] != cipher_char:
            raise ValueError("Support pairs violate substitution bijection")
        mapping[cipher_char] = plain_char
        reverse[plain_char] = cipher_char
    return mapping


def valid_bijection(mapping: Mapping[str, str], known: Mapping[str, str]) -> bool:
    return (
        all(mapping.get(key) == value for key, value in known.items())
        and len(mapping) == len(set(mapping.values()))
    )


def decode_with_mapping(ciphertext: str, mapping: Mapping[str, str]) -> str:
    try:
        return "".join(mapping[char] for char in ciphertext)
    except KeyError as exc:
        raise ValueError(f"Mapping misses ciphertext symbol {exc.args[0]!r}") from exc


def decode_partial(ciphertext: str, mapping: Mapping[str, str]) -> str:
    return "".join(mapping.get(char, REPLACEMENT) for char in ciphertext)


def mapping_to_json(mapping: Mapping[str, str]) -> Dict[str, int]:
    return {str(ord(cipher_char)): ord(plain_char) for cipher_char, plain_char in mapping.items()}


def mapping_from_json(raw: Mapping[str, int]) -> Dict[str, str]:
    return {chr(int(key)): chr(int(value)) for key, value in raw.items()}


def prepare_task(
    episode: Mapping,
    plaintext: str,
    strategy: str,
    support_fraction: float,
    mode: str,
    seed: int,
    iterations: int,
    restarts: int,
) -> Tuple[dict, dict]:
    ciphertext = episode["support_ciphertext"] + episode["query_ciphertext"]
    if len(ciphertext) != len(plaintext):
        raise ValueError(f"{episode['episode_id']}: full text length mismatch")
    budget = budget_for(len(ciphertext), support_fraction)
    positions, anchor_positions, anchor_symbols = select_positions(
        ciphertext, episode["episode_id"], strategy, budget
    )
    ordered = sorted(positions)
    support_ciphertext = "".join(ciphertext[pos] for pos in ordered)
    support_plaintext = "".join(plaintext[pos] for pos in ordered)
    hidden_positions = [pos for pos in range(len(ciphertext)) if pos not in positions]

    task = {
        "mode": mode,
        "episode_id": episode["episode_id"],
        "split": episode["split"],
        "ciphertext": ciphertext,
        "support_ciphertext": support_ciphertext,
        "support_plaintext": support_plaintext,
        "support_positions": ordered,
        "hidden_positions": hidden_positions,
        "anchor_positions": anchor_positions,
        "anchor_symbols": [ord(char) for char in anchor_symbols],
        "iterations": iterations,
        "restarts": restarts,
        "seed": seed,
    }
    # The full plaintext remains parent-side; this object is never submitted
    # to ProcessPoolExecutor.
    truth = {
        "plaintext": plaintext,
        "ciphertext": ciphertext,
        "hidden_positions": hidden_positions,
        "support_positions": ordered,
    }
    return task, truth


def build_training_texts(
    train_episodes: Sequence[Mapping],
    labels: Mapping[str, str],
    support_fraction: float,
) -> Tuple[List[str], dict]:
    texts: List[str] = []
    selected_characters = 0
    contiguous_runs = 0
    for episode in train_episodes:
        ciphertext, plaintext = join_episode_text(episode, labels)
        budget = budget_for(len(ciphertext), support_fraction)
        positions, _, _ = select_positions(
            ciphertext, episode["episode_id"], "B_five_windows", budget
        )
        runs = contiguous_training_runs(plaintext, positions)
        texts.extend(runs)
        selected_characters += len(positions)
        contiguous_runs += len(runs)
    if not texts:
        raise RuntimeError("No training support text was generated")
    return texts, {
        "training_episodes": len(train_episodes),
        "training_support_characters": selected_characters,
        "training_contiguous_runs": contiguous_runs,
        "training_text_characters": sum(map(len, texts)),
        "training_support_selector": "B_five_windows",
    }


def initialise_worker(training_texts: Sequence[str], boundary_alpha: float) -> None:
    global _WORKER_BASE, _WORKER_SCORERS
    _WORKER_BASE = mb25.StructuralConstraintModel(training_texts, alpha=0.15)
    boundary = mb33.StructuralBoundaryModel(training_texts, alpha=boundary_alpha)
    _WORKER_SCORERS = {
        name: mb33.MB33ScoringModel(_WORKER_BASE, boundary, weight)
        for name, weight in BOUNDARY_WEIGHTS.items()
    }


def build_assignment(
    ciphertext: str,
    known: Mapping[str, str],
    baseline_mapping: Mapping[str, str],
    scorer,
) -> Tuple[Dict[str, str], dict]:
    """MB-3.0/3.4-style unary candidate matrix + global Hungarian assignment."""
    unknown = sorted(set(ciphertext) - set(known), key=ord)
    available = sorted(set(mb25.ALPHABET) - set(known.values()), key=ord)
    if len(unknown) > len(available):
        raise RuntimeError("More unknown cipher symbols than available plaintext symbols")
    if not valid_bijection(baseline_mapping, known):
        raise RuntimeError("Baseline mapping violates support constraints/bijection")

    baseline_decoded = decode_with_mapping(ciphertext, baseline_mapping)
    baseline_score, _ = scorer.score(baseline_decoded)
    if not unknown:
        return dict(baseline_mapping), {
            "accepted": False,
            "reason": "no_unknown_symbols",
            "score_delta": 0.0,
            "changed_symbols": 0,
            "assignment_rows": 0,
            "unknown_symbols": 0,
        }

    positions_by_symbol = {
        symbol: [index for index, char in enumerate(ciphertext) if char == symbol]
        for symbol in unknown
    }
    matrix = np.zeros((len(unknown), len(available)), dtype=np.float64)
    for row, cipher_symbol in enumerate(unknown):
        positions = positions_by_symbol[cipher_symbol]
        for col, plain_symbol in enumerate(available):
            trial = list(baseline_decoded)
            for pos in positions:
                trial[pos] = plain_symbol
            trial_score, _ = scorer.score("".join(trial))
            matrix[row, col] = trial_score - baseline_score

    row_indices, col_indices = linear_sum_assignment(-matrix)
    proposed = dict(baseline_mapping)
    for row, col in zip(row_indices, col_indices):
        proposed[unknown[row]] = available[col]
    if not valid_bijection(proposed, known):
        raise RuntimeError("Hungarian assignment broke mapping bijection")

    proposed_score, _ = scorer.score(decode_with_mapping(ciphertext, proposed))
    accepted = proposed_score > baseline_score + 1e-12
    final_mapping = proposed if accepted else dict(baseline_mapping)
    final_score = proposed_score if accepted else baseline_score
    changed = sum(proposed.get(symbol) != baseline_mapping.get(symbol) for symbol in unknown)
    return final_mapping, {
        "accepted": accepted,
        "reason": "higher_full_text_score" if accepted else "regression_guard",
        "baseline_score": baseline_score,
        "assignment_score": proposed_score,
        "final_score": final_score,
        "score_delta": final_score - baseline_score,
        "changed_symbols": changed,
        "assignment_rows": len(row_indices),
        "unknown_symbols": len(unknown),
        "bijection_valid": valid_bijection(final_mapping, known),
    }


def predict_worker(task: Mapping) -> dict:
    """Worker entry point. No hidden plaintext is present in task."""
    if _WORKER_BASE is None or _WORKER_SCORERS is None:
        raise RuntimeError("Worker scoring models were not initialised")
    started = time.perf_counter()
    mode = task["mode"]
    known = build_known_mapping(task["support_ciphertext"], task["support_plaintext"])
    unique_support_symbols = len(set(task["support_ciphertext"]))
    if len(known) != unique_support_symbols:
        raise RuntimeError(f"{task['episode_id']}: known support mapping is inconsistent")

    if mode == "exact_direct":
        unknown = set(task["ciphertext"]) - set(known)
        prediction = decode_partial(task["ciphertext"], known)
        return {
            "mode": mode,
            "episode_id": task["episode_id"],
            "split": task["split"],
            "known_mapping": mapping_to_json(known),
            "mapping": mapping_to_json(known),
            "prediction": prediction,
            "known_symbol_count": len(known),
            "distinct_cipher_symbols": len(set(task["ciphertext"])),
            "uncovered_symbols": [ord(char) for char in sorted(unknown, key=ord)],
            "support_characters": len(task["support_positions"]),
            "hidden_characters": len(task["hidden_positions"]),
            "support_positions": task["support_positions"],
            "anchor_positions": task["anchor_positions"],
            "anchor_symbols": task["anchor_symbols"],
            "fallback_used": False,
            "runtime_seconds": time.perf_counter() - started,
        }

    if mode == "hybrid":
        unknown = set(task["ciphertext"]) - set(known)
        if not unknown:
            return {
                "mode": mode,
                "episode_id": task["episode_id"],
                "split": task["split"],
                "known_mapping": mapping_to_json(known),
                "mapping": mapping_to_json(known),
                "prediction": decode_with_mapping(task["ciphertext"], known),
                "known_symbol_count": len(known),
                "distinct_cipher_symbols": len(set(task["ciphertext"])),
                "uncovered_symbols": [],
                "support_characters": len(task["support_positions"]),
                "hidden_characters": len(task["hidden_positions"]),
                "support_positions": task["support_positions"],
                "anchor_positions": task["anchor_positions"],
                "anchor_symbols": task["anchor_symbols"],
                "fallback_used": False,
                "fallback_reason": "complete_active_key_from_support",
                "runtime_seconds": time.perf_counter() - started,
            }

        baseline_mapping, baseline_score, baseline_parts = mb25.optimise(
            task["ciphertext"], known, _WORKER_BASE,
            task["iterations"], task["restarts"], task["seed"],
        )
        if not valid_bijection(baseline_mapping, known):
            raise RuntimeError("Hybrid MB-2.5 mapping violates support constraints")
        final_mapping, assignment_info = build_assignment(
            task["ciphertext"], known, baseline_mapping,
            _WORKER_SCORERS["boundary_off"],
        )
        return {
            "mode": mode,
            "episode_id": task["episode_id"],
            "split": task["split"],
            "known_mapping": mapping_to_json(known),
            "mapping": mapping_to_json(final_mapping),
            "prediction": decode_with_mapping(task["ciphertext"], final_mapping),
            "known_symbol_count": len(known),
            "distinct_cipher_symbols": len(set(task["ciphertext"])),
            "uncovered_symbols": [ord(char) for char in sorted(unknown, key=ord)],
            "support_characters": len(task["support_positions"]),
            "hidden_characters": len(task["hidden_positions"]),
            "support_positions": task["support_positions"],
            "anchor_positions": task["anchor_positions"],
            "anchor_symbols": task["anchor_symbols"],
            "fallback_used": True,
            "fallback_method": "MB-2.5 + MB-3.0 Hungarian assignment; boundary weight 0.0",
            "baseline_score": baseline_score,
            "baseline_score_components": baseline_parts,
            "assignment": assignment_info,
            "runtime_seconds": time.perf_counter() - started,
        }

    if mode != "mb310f1_B_five_windows":
        raise ValueError(f"Unknown worker mode: {mode}")

    baseline_mapping, baseline_score, baseline_parts = mb25.optimise(
        task["ciphertext"], known, _WORKER_BASE,
        task["iterations"], task["restarts"], task["seed"],
    )
    if not valid_bijection(baseline_mapping, known):
        raise RuntimeError("MB-3.10F.1 MB-2.5 mapping violates support constraints")

    predictions = {"mb25_baseline": decode_with_mapping(task["ciphertext"], baseline_mapping)}
    mappings = {"mb25_baseline": mapping_to_json(baseline_mapping)}
    diagnostics = {
        "mb25_baseline": {
            "score": baseline_score,
            "score_components": baseline_parts,
            "bijection_valid": valid_bijection(baseline_mapping, known),
        }
    }
    for arm_name, scorer in _WORKER_SCORERS.items():
        final_mapping, assignment_info = build_assignment(
            task["ciphertext"], known, baseline_mapping, scorer
        )
        predictions[arm_name] = decode_with_mapping(task["ciphertext"], final_mapping)
        mappings[arm_name] = mapping_to_json(final_mapping)
        diagnostics[arm_name] = assignment_info

    return {
        "mode": mode,
        "episode_id": task["episode_id"],
        "split": task["split"],
        "known_mapping": mapping_to_json(known),
        "predictions": predictions,
        "mappings": mappings,
        "diagnostics": diagnostics,
        "known_symbol_count": len(known),
        "distinct_cipher_symbols": len(set(task["ciphertext"])),
        "support_characters": len(task["support_positions"]),
        "hidden_characters": len(task["hidden_positions"]),
        "support_positions": task["support_positions"],
        "runtime_seconds": time.perf_counter() - started,
    }


def true_mapping(ciphertext: str, plaintext: str, episode_id: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    reverse: Dict[str, str] = {}
    for cipher_char, plain_char in zip(ciphertext, plaintext):
        if cipher_char in mapping and mapping[cipher_char] != plain_char:
            raise ValueError(f"{episode_id}: inconsistent true substitution")
        if plain_char in reverse and reverse[plain_char] != cipher_char:
            raise ValueError(f"{episode_id}: true substitution is not bijective")
        mapping[cipher_char] = plain_char
        reverse[plain_char] = cipher_char
    return mapping


def evaluate_results(results: Sequence[Mapping], truths: Mapping[str, Mapping], arm: str) -> dict:
    total_hidden = correct_hidden = 0
    total_unseen_chars = correct_unseen_chars = 0
    total_unseen_symbols = correct_unseen_symbols = 0
    complete_key_episodes = exact_episodes = 0
    total_support = total_distinct = 0
    episode_rows = []

    for result in results:
        eid = result["episode_id"]
        truth = truths[eid]
        ciphertext = truth["ciphertext"]
        plaintext = truth["plaintext"]
        hidden_positions = truth["hidden_positions"]
        if "predictions" in result:
            prediction = result["predictions"][arm]
            mapping = mapping_from_json(result["mappings"][arm])
            known = mapping_from_json(result["known_mapping"])
        else:
            prediction = result["prediction"]
            mapping = mapping_from_json(result["mapping"])
            known = mapping_from_json(result["known_mapping"])

        actual_mapping = true_mapping(ciphertext, plaintext, eid)
        hidden_correct = sum(prediction[pos] == plaintext[pos] for pos in hidden_positions)
        hidden_count = len(hidden_positions)
        unseen_symbols = set(ciphertext) - set(known)
        unseen_positions = [pos for pos in hidden_positions if ciphertext[pos] not in known]
        unseen_correct = sum(prediction[pos] == plaintext[pos] for pos in unseen_positions)
        symbol_correct = sum(mapping.get(symbol) == actual_mapping[symbol] for symbol in unseen_symbols)
        exact = hidden_correct == hidden_count
        key_complete = len(set(ciphertext) - set(known)) == 0

        total_hidden += hidden_count
        correct_hidden += hidden_correct
        total_unseen_chars += len(unseen_positions)
        correct_unseen_chars += unseen_correct
        total_unseen_symbols += len(unseen_symbols)
        correct_unseen_symbols += symbol_correct
        total_support += result["support_characters"]
        total_distinct += len(set(ciphertext))
        complete_key_episodes += int(key_complete)
        exact_episodes += int(exact)
        episode_rows.append({
            "episode_id": eid,
            "hidden_characters": hidden_count,
            "hidden_character_accuracy": hidden_correct / hidden_count if hidden_count else 1.0,
            "unseen_characters": len(unseen_positions),
            "unseen_character_accuracy": unseen_correct / len(unseen_positions) if unseen_positions else 1.0,
            "unseen_symbols": len(unseen_symbols),
            "correct_unseen_symbols": symbol_correct,
            "unseen_mapping_accuracy": symbol_correct / len(unseen_symbols) if unseen_symbols else 1.0,
            "known_symbols": len(known),
            "distinct_cipher_symbols": len(set(ciphertext)),
            "complete_key_from_support": key_complete,
            "exact_hidden_plaintext": exact,
            "support_characters": result["support_characters"],
        })

    episode_count = len(results)
    return {
        "episodes": episode_count,
        "hidden_characters": total_hidden,
        "hidden_character_accuracy": correct_hidden / total_hidden if total_hidden else 0.0,
        "unseen_characters": total_unseen_chars,
        "unseen_character_accuracy": correct_unseen_chars / total_unseen_chars if total_unseen_chars else 1.0,
        "unseen_symbols": total_unseen_symbols,
        "unseen_mapping_accuracy": correct_unseen_symbols / total_unseen_symbols if total_unseen_symbols else 1.0,
        "complete_key_episodes": complete_key_episodes,
        "complete_key_rate": complete_key_episodes / episode_count if episode_count else 0.0,
        "exact_hidden_plaintext_episodes": exact_episodes,
        "mean_support_characters": total_support / episode_count if episode_count else 0.0,
        "mean_distinct_cipher_symbols": total_distinct / episode_count if episode_count else 0.0,
        "episode_metrics": episode_rows,
    }


def select_splits(episodes: Sequence[Mapping], requested: str) -> List[str]:
    available = {row["split"] for row in episodes}
    if requested == "all":
        preferred = ["validation", "test", "benchmark"]
        chosen = [split for split in preferred if split in available]
    else:
        chosen = [requested] if requested in available else []
    if not chosen:
        raise RuntimeError(f"Requested split '{requested}' not found. Available: {sorted(available)}")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description="MB-3.11B exact-key and hybrid recovery")
    parser.add_argument("--episodes", default=str(DATA / "episodes.jsonl"))
    parser.add_argument("--labels", default=str(DATA / "query_labels.jsonl"))
    parser.add_argument("--split", choices=("validation", "test", "benchmark", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--support-fraction", type=float, default=0.07)
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--restarts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--boundary-alpha", type=float, default=0.5)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if not 0 < args.support_fraction < 1:
        raise ValueError("--support-fraction must be between 0 and 1")
    if args.iterations < 1 or args.restarts < 1:
        raise ValueError("--iterations and --restarts must be positive")

    episodes_path = Path(args.episodes).expanduser().resolve()
    labels_path = Path(args.labels).expanduser().resolve()
    episodes = read_jsonl(episodes_path)
    label_rows = read_jsonl(labels_path)
    labels = {row["episode_id"]: row["query_plaintext"] for row in label_rows}
    if len(labels) != len(label_rows):
        raise ValueError("Duplicate episode_id rows in query_labels.jsonl")

    train_episodes = [row for row in episodes if row["split"] == "train"]
    splits = select_splits(episodes, args.split)
    eval_episodes = [row for row in episodes if row["split"] in splits]
    if not train_episodes or not eval_episodes:
        raise RuntimeError("Training split or evaluation episodes are empty")
    required = {row["episode_id"] for row in train_episodes + eval_episodes}
    missing = required - set(labels)
    if missing:
        raise ValueError(f"Missing query labels for: {sorted(missing)[:8]}")

    print("=" * 108)
    print("MB-3.11B — DISTRIBUTED EXACT-KEY RECOVERY + MB-3.10F.1 FALLBACK")
    print("=" * 108)
    print(f"Evaluation splits: {', '.join(splits)}")
    print(f"Train episodes: {len(train_episodes)} | Evaluation episodes: {len(eval_episodes)}")
    print(f"Workers: {args.workers} | Support budget: {args.support_fraction:.2%}")
    print(f"MB-2.5 iterations/restarts: {args.iterations}/{args.restarts}")
    print(f"MB-3.3 boundary alpha: {args.boundary_alpha}")
    print("Reference path: MB-3.10F.1 B_five_windows, equal support budget")
    print("Exact-key selector: ciphertext frequency-ranked first-occurrence anchors")
    print("Extra support positions: deterministic fillers; no plaintext used for selection")
    print("Hidden plaintext passed to workers: NO")
    print("Training language model: TRAIN split B_five_windows support only")

    training_texts, training_info = build_training_texts(
        train_episodes, labels, args.support_fraction
    )

    worker_tasks = []
    task_truths: Dict[str, Dict[str, dict]] = {
        "mb310f1_B_five_windows": {},
        "mb311b_exact_key_direct": {},
        "mb311b_exact_key_hybrid": {},
    }
    for index, episode in enumerate(eval_episodes):
        eid = episode["episode_id"]
        _, plaintext = join_episode_text(episode, labels)
        seed = args.seed + index * 1009

        f1_task, f1_truth = prepare_task(
            episode, plaintext, "B_five_windows", args.support_fraction,
            "mb310f1_B_five_windows", seed, args.iterations, args.restarts,
        )
        exact_direct_task, exact_direct_truth = prepare_task(
            episode, plaintext, "exact_key_frequency_anchors", args.support_fraction,
            "exact_direct", seed, args.iterations, args.restarts,
        )
        exact_hybrid_task, exact_hybrid_truth = prepare_task(
            episode, plaintext, "exact_key_frequency_anchors", args.support_fraction,
            "hybrid", seed, args.iterations, args.restarts,
        )
        worker_tasks.extend((f1_task, exact_direct_task, exact_hybrid_task))
        task_truths["mb310f1_B_five_windows"][eid] = f1_truth
        task_truths["mb311b_exact_key_direct"][eid] = exact_direct_truth
        task_truths["mb311b_exact_key_hybrid"][eid] = exact_hybrid_truth

    started = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialise_worker,
        initargs=(training_texts, args.boundary_alpha),
    ) as pool:
        worker_results = list(pool.map(predict_worker, worker_tasks))
    elapsed = time.perf_counter() - started

    by_mode: Dict[str, List[dict]] = {
        "mb310f1_B_five_windows": [],
        "exact_direct": [],
        "hybrid": [],
    }
    for result in worker_results:
        by_mode[result["mode"]].append(result)
    # Preserve deterministic episode order returned by pool.map.
    f1_results = by_mode["mb310f1_B_five_windows"]
    direct_results = by_mode["exact_direct"]
    hybrid_results = by_mode["hybrid"]

    direct_arm_name = "mb311b_exact_key_direct"
    hybrid_arm_name = "mb311b_exact_key_hybrid"
    direct_metrics_by_split = {}
    hybrid_metrics_by_split = {}
    f1_metrics_by_split = {}
    direct_coverage_by_split = {}

    for split in splits:
        split_ids = {row["episode_id"] for row in eval_episodes if row["split"] == split}
        f1_subset = [row for row in f1_results if row["episode_id"] in split_ids]
        direct_subset = [row for row in direct_results if row["episode_id"] in split_ids]
        hybrid_subset = [row for row in hybrid_results if row["episode_id"] in split_ids]
        f1_truths = task_truths["mb310f1_B_five_windows"]
        direct_truths = task_truths[direct_arm_name]
        hybrid_truths = task_truths[hybrid_arm_name]

        # MB-3.10F.1 worker output contains three independent model arms.
        f1_metrics_by_split[split] = {
            arm: {
                **evaluate_results(
                    [dict(row, predictions={arm: row["predictions"][arm]}, mappings={arm: row["mappings"][arm]}) for row in f1_subset],
                    f1_truths,
                    arm,
                ),
                "arm": arm,
            }
            for arm in ("mb25_baseline", "boundary_off", "boundary_on")
        }
        direct_metrics_by_split[split] = evaluate_results(
            direct_subset, direct_truths, "mb311b_exact_key_direct"
        )
        hybrid_metrics_by_split[split] = evaluate_results(
            hybrid_subset, hybrid_truths, "mb311b_exact_key_hybrid"
        )
        direct_coverage_by_split[split] = {
            "episodes": len(direct_subset),
            "complete_key_episodes": sum(
                len(row["uncovered_symbols"]) == 0 for row in direct_subset
            ),
            "incomplete_episode_ids": [
                row["episode_id"] for row in direct_subset if row["uncovered_symbols"]
            ],
        }

    output = {
        "experiment": "MB-3.11B",
        "purpose": "compare distributed exact-key recovery with MB-3.10F.1 and a hybrid fallback",
        "evaluation_split": args.split,
        "evaluation_splits": splits,
        "support_fraction": args.support_fraction,
        "workers": args.workers,
        "baseline_iterations": args.iterations,
        "baseline_restarts": args.restarts,
        "seed": args.seed,
        "boundary_alpha": args.boundary_alpha,
        "boundary_weights": BOUNDARY_WEIGHTS,
        "support_protocol": "distributed known-plaintext positions across the complete passage",
        "prefix_only_protocol": False,
        "exact_key_selector": {
            "method": "rank ciphertext symbols by descending frequency; anchor the first occurrence of each selected symbol; fill remaining budget with deterministic modular positions",
            "uses_plaintext_for_selection": False,
            "uses_ciphertext_symbol_frequencies": True,
            "one_anchor_per_selected_symbol": True,
        },
        "training": training_info,
        "hidden_plaintext_passed_to_workers": False,
        "query_labels_used_for_support_only_in_parent": True,
        "full_ciphertext_order_preserved": True,
        "evaluation_excludes_revealed_support_positions": True,
        "dataset_modified": False,
        "runtime_seconds": elapsed,
        "metrics": {
            "mb310f1_B_five_windows": f1_metrics_by_split,
            direct_arm_name: direct_metrics_by_split,
            hybrid_arm_name: hybrid_metrics_by_split,
            "exact_key_support_coverage": direct_coverage_by_split,
        },
        "results": {
            "mb310f1_B_five_windows": f1_results,
            direct_arm_name: direct_results,
            hybrid_arm_name: hybrid_results,
        },
    }

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    else:
        suffix = args.split
        output_path = DATA / f"mb311b_exact_key_recovery_{suffix}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=True)

    print("\n" + "=" * 108)
    print("MB-3.11B SUMMARY")
    print("=" * 108)
    print(f"{'Split':12s} {'Method':34s} {'Hidden char':>12s} {'Unseen map':>12s} {'Complete key':>13s} {'Exact':>9s}")
    for split in splits:
        groups = [
            ("MB-3.10F.1 B / MB-2.5", f1_metrics_by_split[split]["mb25_baseline"]),
            ("MB-3.10F.1 B / boundary off", f1_metrics_by_split[split]["boundary_off"]),
            ("MB-3.10F.1 B / boundary on", f1_metrics_by_split[split]["boundary_on"]),
            ("MB-3.11B direct key", direct_metrics_by_split[split]),
            ("MB-3.11B hybrid", hybrid_metrics_by_split[split]),
        ]
        for name, metrics in groups:
            exact = f"{metrics['exact_hidden_plaintext_episodes']}/{metrics['episodes']}"
            complete = f"{metrics['complete_key_episodes']}/{metrics['episodes']}"
            print(
                f"{split:12s} {name:34s} "
                f"{100*metrics['hidden_character_accuracy']:11.3f}% "
                f"{100*metrics['unseen_mapping_accuracy']:11.3f}% "
                f"{complete:>13s} {exact:>9s}"
            )
    print("\nExact-key support coverage:")
    for split in splits:
        cov = direct_coverage_by_split[split]
        print(f"  {split}: {cov['complete_key_episodes']}/{cov['episodes']} complete")
        if cov["incomplete_episode_ids"]:
            print("    incomplete:", ", ".join(cov["incomplete_episode_ids"]))
    print(f"\nRuntime: {elapsed:.1f}s")
    print(f"Results saved: {output_path}")
    print("MB-3.11B COMPLETE")


if __name__ == "__main__":
    main()
