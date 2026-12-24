
#!/usr/bin/env python3
"""
FLYCIPHER V3 — MB-5.1 FLYWIRE MUSHROOM BODY META-LEARNING

Core objective:
    Learn to decrypt a fresh random 128-symbol substitution using ciphertext
    alone at inference time.

Biological structure:
    Measured FlyWire KC -> MBON structural projection from MB-1.
    Sparse KC context encoding from flycipher_v3_mb.py.
    APL-inspired KC competition from MB-1.
    Trainable modulation of anatomically present KC -> MBON edges.
    DAN-inspired reward-prediction-error modulation (simulated).

Learning:
    Every training episode receives a newly generated random substitution key.
    The network sees ciphertext and learns aligned plaintext during TRAIN only.
    It is trained both position-wise and with an episode-level key-consistency
    objective.

Inference:
    Target query ciphertext only.
    No target support plaintext.
    No target query labels until predictions are frozen.
    A rectangular one-to-one assignment is applied only to the neural output
    scores for symbols actually observed in the query.

Parallelism:
    Episode-level KC feature extraction with ProcessPoolExecutor.
    Default 4 workers; configurable.
    One encoder initialization per worker.
    No nested numerical-library parallelism.

Scientific note:
    This is a computational fruit-fly-inspired learning model, not a
    biologically faithful simulation. FlyWire anatomy is measured; activity,
    plasticity, recurrent decoding and DAN modulation are simulated.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

# Prevent nested BLAS/OpenMP parallelism inside feature workers.
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from flycipher_v3_mb import (
    DEFAULT_ANNOTATIONS,
    DEFAULT_EDGES,
    FlyWireMushroomBody,
    load_biology,
)

DATA = ROOT / "data" / "flycipher_v3"

DEFAULT_CHECKPOINT = DATA / "mb51_flywire_meta.pt"
DEFAULT_RESULTS = DATA / "mb51_validation_studio.json"

ASCII_SIZE = 128

_WORKER_ENCODER = None


# ============================================================
# GENERAL UTILITIES
# ============================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")

    rows = []

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_no}"
                ) from exc

    return rows


def load_train_labels(
    dataset: Path,
    allowed_ids: set[str],
) -> dict[str, str]:

    path = dataset / "query_labels.jsonl"

    if not path.exists():
        raise FileNotFoundError(path)

    labels = {}

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            row = json.loads(line)
            eid = str(row["episode_id"])

            if eid in allowed_ids:
                labels[eid] = str(row["query_plaintext"])

    return labels


def validate_ascii(text: str, description: str) -> None:
    for i, char in enumerate(text):
        value = ord(char)

        if not 0 <= value < ASCII_SIZE:
            raise ValueError(
                f"{description}: non-ASCII character at {i}: "
                f"U+{value:04X}"
            )


def choose_device(name: str) -> torch.device:

    if name != "auto":
        return torch.device(name)

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ============================================================
# RANDOM SUBSTITUTION EPISODES
# ============================================================

def make_random_substitution(
    plaintext: str,
    rng: np.random.Generator,
) -> tuple[str, np.ndarray]:

    """
    Generate a fresh bijective 128-symbol substitution.

    key[p] = ciphertext ASCII value for plaintext character p.
    """

    key = rng.permutation(ASCII_SIZE).astype(np.int64)

    cipher_values = np.fromiter(
        (key[ord(c)] for c in plaintext),
        dtype=np.int64,
        count=len(plaintext),
    )

    ciphertext = "".join(chr(int(x)) for x in cipher_values)

    return ciphertext, key


def recover_train_passages(
    episodes: list[dict],
    labels: dict[str, str],
) -> list[tuple[str, str]]:

    """
    Recover authorised TRAIN plaintext passages.

    The stored episode ciphertext is not used as a fixed training key.
    Each recovered plaintext passage receives fresh random keys every epoch.
    """

    passages = []

    for ep in episodes:

        if ep.get("split") != "train":
            continue

        eid = str(ep["episode_id"])

        if eid not in labels:
            continue

        support_plain = str(ep.get("support_plaintext", ""))
        query_plain = labels[eid]

        support_cipher = str(ep.get("support_ciphertext", ""))
        query_cipher = str(ep.get("query_ciphertext", ""))

        if len(support_plain) != len(support_cipher):
            raise ValueError(f"{eid}: support length mismatch")

        if len(query_plain) != len(query_cipher):
            raise ValueError(f"{eid}: query length mismatch")

        plaintext = support_plain + query_plain

        if not plaintext:
            continue

        validate_ascii(plaintext, eid)

        passages.append((eid, plaintext))

    if not passages:
        raise ValueError("No usable TRAIN plaintext passages.")

    return passages


# ============================================================
# PARALLEL FLYWIRE KC FEATURE EXTRACTION
# ============================================================

def worker_init(
    edges_path: str,
    annotations_path: str,
    active_kc: int,
    seed: int,
):

    global _WORKER_ENCODER

    biology = load_biology(
        Path(edges_path),
        Path(annotations_path) if annotations_path else None,
    )

    _WORKER_ENCODER = FlyWireMushroomBody(
        biology,
        active_kc=active_kc,
        seed=seed,
    )


def encode_task(task: tuple[str, str]):

    """
    Encode one encrypted episode using the MB-1 KC mechanism.

    Output contains sparse KC indices and values, not a dense KC tensor.
    """

    eid, ciphertext = task

    if _WORKER_ENCODER is None:
        raise RuntimeError("KC worker was not initialised")

    validate_ascii(ciphertext, eid)

    n = len(ciphertext)
    k = _WORKER_ENCODER.active_kc

    indices = np.full((n, k), -1, dtype=np.int32)
    values = np.zeros((n, k), dtype=np.float32)

    for pos in range(n):

        activity = _WORKER_ENCODER.kc_activity(
            ciphertext,
            pos,
        )

        active = np.flatnonzero(activity)

        count = min(k, len(active))

        if count:
            indices[pos, :count] = active[:count]
            values[pos, :count] = activity[active[:count]]

    return eid, ciphertext, indices, values


def encode_parallel(
    tasks,
    executor,
    workers: int,
):

    if workers <= 1:
        return [encode_task(task) for task in tasks]

    return list(executor.map(encode_task, tasks, chunksize=1))


# ============================================================
# FLYWIRE MUSHROOM BODY NETWORK
# ============================================================

class FlyWireMetaBrain(nn.Module):

    """
    Neural-first ciphertext-to-plaintext learner.

    Input:
        Ciphertext symbols.
        Sparse Kenyon-cell activity.

    Neural pathway:
        KC activity
          -> measured KC/MBON structural projection
          -> trainable anatomical gain
          -> MBON representation
          -> recurrent context processing
          -> plaintext symbol readout.

    The model receives the entire encrypted episode during training.
    """

    def __init__(
        self,
        structural: np.ndarray,
        hidden: int = 128,
        embedding: int = 48,
        dropout: float = 0.10,
    ):

        super().__init__()

        structural_t = torch.as_tensor(
            structural,
            dtype=torch.float32,
        )

        self.register_buffer("structural", structural_t)

        # Absent anatomical connections remain absent.
        self.register_buffer(
            "anatomical_mask",
            (structural_t > 0).float(),
        )

        self.n_mbon, self.n_kc = structural_t.shape

        # Simulated plasticity on measured anatomical edges.
        self.kc_mbon_log_gain = nn.Parameter(
            torch.zeros_like(structural_t)
        )

        # Ciphertext symbol representation.
        self.symbol_embedding = nn.Embedding(
            ASCII_SIZE,
            embedding,
        )

        # MBON output representation.
        self.mbon_projection = nn.Sequential(
            nn.Linear(self.n_mbon, 96),
            nn.GELU(),
            nn.LayerNorm(96),
        )

        self.input_projection = nn.Linear(
            embedding + 96,
            hidden,
        )

        self.input_norm = nn.LayerNorm(hidden)

        self.recurrent = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)

        self.readout = nn.Linear(
            hidden * 2,
            ASCII_SIZE,
        )

    def forward(
        self,
        symbols: torch.Tensor,
        kc_indices: torch.Tensor,
        kc_values: torch.Tensor,
    ):

        """
        symbols:    [batch, time]
        kc_indices: [batch, time, active_kc]
        kc_values:  [batch, time, active_kc]
        """

        batch, steps = symbols.shape

        kc = torch.zeros(
            batch,
            steps,
            self.n_kc,
            device=symbols.device,
            dtype=kc_values.dtype,
        )

        valid = kc_indices >= 0
        safe_indices = kc_indices.clamp(min=0)

        kc.scatter_add_(
            2,
            safe_indices,
            kc_values * valid.to(kc_values.dtype),
        )

        # Multiplicative gain preserves the measured anatomy.
        gain = torch.exp(
            torch.clamp(
                self.kc_mbon_log_gain,
                -2.0,
                2.0,
            )
        )

        effective = (
            self.structural
            * gain
            * self.anatomical_mask
        )

        # KC -> MBON projection.
        mbon = torch.matmul(
            kc,
            effective.t(),
        )

        mbon = mbon / mbon.amax(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)

        mbon = self.mbon_projection(mbon)

        embedded = self.symbol_embedding(symbols)

        x = torch.cat(
            [embedded, mbon],
            dim=-1,
        )

        x = self.input_projection(x)
        x = self.input_norm(x)

        recurrent, _ = self.recurrent(x)

        logits = self.readout(
            self.dropout(recurrent)
        )

        return logits


# ============================================================
# EPISODE-LEVEL NEURAL LEARNING OBJECTIVE
# ============================================================

def episode_losses(
    logits: torch.Tensor,
    cipher_symbols: torch.Tensor,
    plaintext_symbols: torch.Tensor,
):

    """
    Position loss:
        Predict the plaintext character at every position.

    Key-consistency loss:
        All occurrences of one ciphertext symbol must map to the same
        plaintext symbol.

    The second objective is important: it teaches episode-level substitution
    consistency rather than merely next-character language prediction.
    """

    position_loss = F.cross_entropy(
        logits.reshape(-1, ASCII_SIZE),
        plaintext_symbols.reshape(-1),
    )

    observed, inverse = torch.unique(
        cipher_symbols[0],
        sorted=True,
        return_inverse=True,
    )

    n_observed = observed.numel()

    summed = torch.zeros(
        n_observed,
        ASCII_SIZE,
        device=logits.device,
        dtype=logits.dtype,
    )

    summed.index_add_(
        0,
        inverse,
        logits[0],
    )

    counts = torch.bincount(
        inverse,
        minlength=n_observed,
    ).to(logits.dtype).unsqueeze(1)

    key_logits = summed / counts.clamp_min(1.0)

    # Every occurrence of a cipher symbol has the same target plaintext.
    key_targets = torch.empty(
        n_observed,
        dtype=torch.long,
        device=logits.device,
    )

    for i in range(n_observed):
        first = torch.nonzero(
            inverse == i,
            as_tuple=True,
        )[0][0]

        key_targets[i] = plaintext_symbols[0, first]

    key_loss = F.cross_entropy(
        key_logits,
        key_targets,
    )

    total = position_loss + 0.75 * key_loss

    return total, position_loss.detach(), key_loss.detach()


# ============================================================
# TENSOR CONVERSION
# ============================================================

def make_tensors(item, plaintext: str, device):

    _, ciphertext, indices, values = item

    if len(ciphertext) != len(plaintext):
        raise ValueError("Ciphertext/plaintext length mismatch")

    symbols = torch.tensor(
        [ord(c) for c in ciphertext],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    targets = torch.tensor(
        [ord(c) for c in plaintext],
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    idx = torch.as_tensor(
        indices,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    val = torch.as_tensor(
        values,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    return symbols, targets, idx, val


# ============================================================
# TRAINING
# ============================================================

def run_train(args):

    seed_everything(args.seed)

    print("=" * 76)
    print("FLYCIPHER MB-5.1 — FLYWIRE META-LEARNING")
    print("=" * 76)

    print("Loading TRAIN episodes...")

    episodes = read_jsonl(
        args.dataset / "episodes.jsonl"
    )

    train_ids = {
        str(ep["episode_id"])
        for ep in episodes
        if ep.get("split") == "train"
    }

    # Only TRAIN labels are opened here.
    labels = load_train_labels(
        args.dataset,
        train_ids,
    )

    passages = recover_train_passages(
        episodes,
        labels,
    )

    print(f"Training passages: {len(passages)}")
    print(f"Training workers:  {args.workers}")
    print(f"Random keys:       freshly generated each epoch")
    print(f"Epochs:            {args.epochs}")

    print("\nLoading measured FlyWire anatomy...")

    biology = load_biology(
        args.edges,
        args.annotations,
    )

    print(
        f"KC population:   {len(biology['kc_ids']):,}"
    )

    print(
        f"MBON population: {len(biology['mbon_ids']):,}"
    )

    print(
        f"KC-MBON edges:   {biology['edge_rows']:,}"
    )

    print(
        f"Synapses:        {biology['synapses']:,}"
    )

    device = choose_device(args.device)

    print(f"\nTraining device: {device}")

    model = FlyWireMetaBrain(
        biology["structural"],
        hidden=args.hidden,
        embedding=args.embedding,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    rng = np.random.default_rng(args.seed)

    best_loss = float("inf")
    history = []

    previous_episode_losses = {}

    # One persistent pool. Each worker loads its MB-1 encoder once.
    context = get_context("spawn")

    pool = ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        initializer=worker_init,
        initargs=(
            str(args.edges),
            str(args.annotations) if args.annotations else "",
            args.active_kc,
            args.seed,
        ),
    ) if args.workers > 1 else None

    start_time = time.perf_counter()

    try:

        for epoch in range(1, args.epochs + 1):

            print("\n" + "-" * 76)
            print(f"EPOCH {epoch}/{args.epochs}")
            print("-" * 76)

            # A NEW key for every passage on every epoch.
            encrypted = []

            for eid, plaintext in passages:

                ciphertext, key = make_random_substitution(
                    plaintext,
                    rng,
                )

                encrypted.append(
                    (eid, ciphertext, plaintext, key)
                )

            tasks = [
                (eid, ciphertext)
                for eid, ciphertext, _, _ in encrypted
            ]

            print(
                f"Encoding {len(tasks)} fresh encrypted episodes "
                f"with {args.workers} workers..."
            )

            if pool is not None:
                encoded = list(
                    pool.map(encode_task, tasks, chunksize=1)
                )
            else:
                worker_init(
                    str(args.edges),
                    str(args.annotations) if args.annotations else "",
                    args.active_kc,
                    args.seed,
                )
                encoded = [
                    encode_task(task)
                    for task in tasks
                ]

            encoded_by_id = {
                row[0]: row
                for row in encoded
            }

            model.train()

            losses = []
            position_losses = []
            key_losses = []

            order = list(range(len(encrypted)))
            random.shuffle(order)

            for count, index in enumerate(order, 1):

                eid, _, plaintext, _ = encrypted[index]

                item = encoded_by_id[eid]

                # Limit exceptionally long passages if requested.
                if args.max_train_chars > 0:
                    item = (
                        item[0],
                        item[1][:args.max_train_chars],
                        item[2][:args.max_train_chars],
                        item[3][:args.max_train_chars],
                    )
                    plaintext = plaintext[:args.max_train_chars]

                symbols, targets, idx, val = make_tensors(
                    item,
                    plaintext,
                    device,
                )

                optimizer.zero_grad(set_to_none=True)

                logits = model(
                    symbols,
                    idx,
                    val,
                )

                loss, pos_loss, key_loss = episode_losses(
                    logits,
                    symbols,
                    targets,
                )

                loss.backward()

                current_loss = float(loss.detach().cpu())

                # DAN-inspired global reward-prediction-error modulation.
                # This is a computational learning rule, not measured DAN data.
                old_loss = previous_episode_losses.get(eid)

                if (
                    old_loss is not None
                    and model.kc_mbon_log_gain.grad is not None
                ):

                    rpe = (
                        old_loss - current_loss
                    ) / max(abs(old_loss), 0.10)

                    modulation = (
                        1.0
                        + args.dan_gain * math.tanh(rpe)
                    )

                    model.kc_mbon_log_gain.grad.mul_(
                        modulation
                    )

                previous_episode_losses[eid] = current_loss

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0,
                )

                optimizer.step()

                with torch.no_grad():
                    model.kc_mbon_log_gain.clamp_(
                        -2.0,
                        2.0,
                    )

                losses.append(current_loss)
                position_losses.append(
                    float(pos_loss.cpu())
                )
                key_losses.append(
                    float(key_loss.cpu())
                )

                if (
                    count % max(1, len(order) // 5) == 0
                    or count == len(order)
                ):

                    print(
                        f"Episode {count:03d}/{len(order):03d} "
                        f"| total={current_loss:.4f} "
                        f"| position={float(pos_loss):.4f} "
                        f"| key={float(key_loss):.4f}"
                    )

            mean_loss = float(np.mean(losses))
            mean_position = float(np.mean(position_losses))
            mean_key = float(np.mean(key_losses))

            history.append({
                "epoch": epoch,
                "total_loss": mean_loss,
                "position_loss": mean_position,
                "key_consistency_loss": mean_key,
            })

            print("\nEPOCH SUMMARY")
            print(f"Total loss:       {mean_loss:.6f}")
            print(f"Position loss:    {mean_position:.6f}")
            print(f"Key loss:         {mean_key:.6f}")

            if mean_loss < best_loss:

                best_loss = mean_loss

                args.output.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "structural": biology["structural"],
                        "active_kc": args.active_kc,
                        "hidden": args.hidden,
                        "embedding": args.embedding,
                        "seed": args.seed,
                        "history": history,
                        "biology": {
                            k: v
                            for k, v in biology.items()
                            if k not in {
                                "structural",
                                "kc_ids",
                                "mbon_ids",
                            }
                        },
                        "kc_ids": biology["kc_ids"],
                        "mbon_ids": biology["mbon_ids"],
                        "scientific_note": (
                            "Measured FlyWire KC-MBON anatomy; "
                            "simulated KC activity, APL competition, "
                            "plasticity, recurrent decoder and DAN modulation."
                        ),
                    },
                    args.output,
                )

                print(
                    f"BEST CHECKPOINT SAVED: {args.output}"
                )

    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 76)
    print("MB-5.1 TRAINING COMPLETE")
    print("=" * 76)

    print(f"Best training loss: {best_loss:.6f}")
    print(f"Runtime:            {elapsed:.1f} seconds")
    print(f"Checkpoint:         {args.output}")

    print(
        "\nTraining loss is not cryptanalysis accuracy. "
        "Run held-out evaluation before judging the model."
    )


# ============================================================
# INFERENCE — NEURAL OUTPUT + ONE-TO-ONE KEY CONSTRAINT
# ============================================================

@torch.no_grad()
def infer_mapping(
    model,
    item,
    device,
    max_inference_chars: int,
):

    """
    Aggregate neural plaintext logits by observed ciphertext symbol.

    Only symbols present in the ciphertext are included in the assignment.
    Unobserved dummy symbols cannot consume plaintext assignments.
    """

    _, ciphertext, indices, values = item

    model.eval()

    total_scores = np.zeros(
        (ASCII_SIZE, ASCII_SIZE),
        dtype=np.float64,
    )

    counts = np.zeros(
        ASCII_SIZE,
        dtype=np.float64,
    )

    length = len(ciphertext)

    for start in range(0, length, max_inference_chars):

        end = min(
            length,
            start + max_inference_chars,
        )

        part = ciphertext[start:end]

        symbols = torch.tensor(
            [ord(c) for c in part],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

        idx = torch.as_tensor(
            indices[start:end],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

        val = torch.as_tensor(
            values[start:end],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)

        logits = model(
            symbols,
            idx,
            val,
        )[0].float().cpu().numpy()

        for local_pos, char in enumerate(part):

            cipher_value = ord(char)

            total_scores[cipher_value] += logits[local_pos]
            counts[cipher_value] += 1.0

    observed = np.flatnonzero(counts > 0)

    if len(observed) == 0:
        raise ValueError("No ciphertext symbols found")

    scores = (
        total_scores[observed]
        / counts[observed, None]
    )

    # Rectangular assignment:
    # observed ciphertext symbols compete for 128 plaintext symbols.
    row_indices, plain_indices = linear_sum_assignment(
        -scores
    )

    mapping = {}

    for row, col in zip(row_indices, plain_indices):

        cipher_value = int(observed[row])
        plain_value = int(col)

        mapping[chr(cipher_value)] = chr(plain_value)

    prediction = "".join(
        mapping[char]
        for char in ciphertext
    )

    return prediction, mapping, scores, observed


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_model(checkpoint_path: Path, device):

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = FlyWireMetaBrain(
        checkpoint["structural"],
        hidden=checkpoint["hidden"],
        embedding=checkpoint["embedding"],
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.to(device)
    model.eval()

    return model, checkpoint


# ============================================================
# CIPHERTEXT-ONLY EVALUATION
# ============================================================

def run_evaluate(args):

    print("=" * 76)
    print("MB-5.1 — ZERO-SUPPORT CIPHERTEXT-ONLY EVALUATION")
    print("=" * 76)

    # PHASE 1:
    # Load target ciphertext and model.
    # Do NOT load query_labels.jsonl.
    episodes = [
        ep
        for ep in read_jsonl(
            args.dataset / "episodes.jsonl"
        )
        if ep.get("split") == args.split
    ]

    if not episodes:
        raise ValueError(
            f"No episodes found for split {args.split}"
        )

    tasks = [
        (
            str(ep["episode_id"]),
            str(ep["query_ciphertext"]),
        )
        for ep in episodes
    ]

    for eid, ciphertext in tasks:
        validate_ascii(ciphertext, eid)

    device = choose_device(args.device)

    model, checkpoint = load_model(
        args.checkpoint,
        device,
    )

    print(f"Split:          {args.split}")
    print(f"Episodes:       {len(episodes)}")
    print(f"Target support: 0")
    print(f"Device:         {device}")
    print("Target labels:  CLOSED")

    # Reuse the same parallel feature-worker pattern.
    context = get_context("spawn")

    pool = ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        initializer=worker_init,
        initargs=(
            str(args.edges),
            str(args.annotations) if args.annotations else "",
            int(checkpoint["active_kc"]),
            int(checkpoint["seed"]),
        ),
    ) if args.workers > 1 else None

    try:

        if pool is not None:
            encoded = list(
                pool.map(encode_task, tasks, chunksize=1)
            )
        else:
            worker_init(
                str(args.edges),
                str(args.annotations) if args.annotations else "",
                int(checkpoint["active_kc"]),
                int(checkpoint["seed"]),
            )
            encoded = [
                encode_task(task)
                for task in tasks
            ]

    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    encoded_by_id = {
        row[0]: row
        for row in encoded
    }

    predictions = []

    start_time = time.perf_counter()

    for ep in episodes:

        eid = str(ep["episode_id"])

        ciphertext = str(ep["query_ciphertext"])

        pred, mapping, scores, observed = infer_mapping(
            model,
            encoded_by_id[eid],
            device,
            args.max_inference_chars,
        )

        predictions.append({
            "episode_id": eid,
            "ciphertext": ciphertext,
            "prediction": pred,
            "mapping": {
                str(ord(k)): ord(v)
                for k, v in mapping.items()
            },
            "observed_cipher_symbols": len(observed),
        })

        print(
            f"{eid} | predicted={len(pred):,} characters "
            f"| truth remains closed"
        )

    prediction_seconds = (
        time.perf_counter() - start_time
    )

    # Freeze blind predictions before reading target labels.
    frozen_predictions = list(predictions)

    blind_path = args.results.with_name(
        args.results.stem + "_blind.json"
    )

    blind_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    blind_payload = {
        "model": "FlyCipher MB-5.1 FlyWire Meta-Learning",
        "version": "MB-5.1",
        "split": args.split,
        "target_support_used": 0,
        "target_query_labels_loaded_before_prediction": False,
        "prediction_runtime_seconds": prediction_seconds,
        "predictions": frozen_predictions,
    }

    blind_path.write_text(
        json.dumps(
            blind_payload,
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nBlind predictions frozen: {blind_path}")

    # PHASE 2:
    # Only now open the target query labels.
    print("\nPHASE 2 — OPENING LABELS FOR EVALUATION")

    target_ids = {
        str(ep["episode_id"])
        for ep in episodes
    }

    labels = load_train_labels(
        args.dataset,
        target_ids,
    )

    rows = []

    total_chars = 0
    correct_chars = 0
    exact_count = 0

    prediction_by_id = {
        row["episode_id"]: row
        for row in frozen_predictions
    }

    for ep in episodes:

        eid = str(ep["episode_id"])

        if eid not in labels:
            print(f"{eid}: missing query label; skipped")
            continue

        truth = labels[eid]
        pred = prediction_by_id[eid]["prediction"]

        if len(pred) != len(truth):
            raise ValueError(
                f"{eid}: prediction/truth length mismatch"
            )

        correct_mask = [
            a == b
            for a, b in zip(pred, truth)
        ]

        correct = sum(correct_mask)
        exact = pred == truth

        accuracy = correct / max(1, len(truth))

        total_chars += len(truth)
        correct_chars += correct
        exact_count += int(exact)

        rows.append({
            "episode_id": eid,
            "ciphertext": prediction_by_id[eid]["ciphertext"],
            "prediction": pred,
            "truth": truth,
            "correct_mask": correct_mask,
            "characters": len(truth),
            "correct": correct,
            "accuracy": accuracy,
            "exact": exact,
            "mapping": prediction_by_id[eid]["mapping"],
        })

        print(
            f"{eid:<20} "
            f"character={accuracy:7.3%} "
            f"exact={'YES' if exact else 'NO'}"
        )

    metrics = {
        "episodes": len(rows),
        "characters": total_chars,
        "correct_characters": correct_chars,
        "character_accuracy": (
            correct_chars / max(1, total_chars)
        ),
        "exact_episodes": exact_count,
        "exact_rate": (
            exact_count / max(1, len(rows))
        ),
    }

    # Export a combined result for inspection.
    result = {
        **blind_payload,
        "target_query_labels_loaded_after_predictions": True,
        "metrics": metrics,
        "episodes": rows,
        "studio_export": {
            "format": "flycipher_episode_results",
            "version": 1,
            "description": (
                "Episode records with ciphertext, prediction, truth "
                "and per-character correctness."
            ),
        },
    }

    args.results.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.results.write_text(
        json.dumps(
            result,
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("MB-5.1 FINAL RESULTS")
    print("=" * 76)

    print(
        f"Character accuracy: "
        f"{metrics['character_accuracy']:.3%}"
    )

    print(
        f"Exact recovery:     "
        f"{exact_count}/{len(rows)}"
    )

    print(f"Blind predictions:  {blind_path}")
    print(f"Studio export:      {args.results}")


# ============================================================
# COMMAND LINE
# ============================================================

def build_parser():

    parser = argparse.ArgumentParser(
        description="FlyCipher MB-5.1 FlyWire Meta-Learning"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    train = sub.add_parser("train")

    train.add_argument(
        "--edges",
        type=Path,
        default=DEFAULT_EDGES,
    )

    train.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
    )

    train.add_argument(
        "--dataset",
        type=Path,
        default=DATA,
    )

    train.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    train.add_argument(
        "--active-kc",
        type=int,
        default=48,
    )

    train.add_argument(
        "--seed",
        type=int,
        default=51,
    )

    train.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    train.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    train.add_argument(
        "--hidden",
        type=int,
        default=128,
    )

    train.add_argument(
        "--embedding",
        type=int,
        default=48,
    )

    train.add_argument(
        "--lr",
        type=float,
        default=0.0003,
    )

    train.add_argument(
        "--weight-decay",
        type=float,
        default=0.0001,
    )

    train.add_argument(
        "--dan-gain",
        type=float,
        default=0.25,
    )

    train.add_argument(
        "--max-train-chars",
        type=int,
        default=2048,
    )

    train.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )

    evaluate = sub.add_parser("evaluate")

    evaluate.add_argument(
        "--edges",
        type=Path,
        default=DEFAULT_EDGES,
    )

    evaluate.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
    )

    evaluate.add_argument(
        "--dataset",
        type=Path,
        default=DATA,
    )

    evaluate.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    evaluate.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )

    evaluate.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )

    evaluate.add_argument(
        "--split",
        choices=["validation", "test", "benchmark"],
        default="validation",
    )

    evaluate.add_argument(
        "--max-inference-chars",
        type=int,
        default=1024,
    )

    evaluate.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
    )

    return parser


def main():

    args = build_parser().parse_args()

    if args.workers < 1:
        raise ValueError("--workers must be >= 1")

    if args.command == "train":

        if args.active_kc < 1:
            raise ValueError("--active-kc must be >= 1")

        if args.epochs < 1:
            raise ValueError("--epochs must be >= 1")

        if args.max_train_chars < 1:
            raise ValueError("--max-train-chars must be >= 1")

        run_train(args)

    elif args.command == "evaluate":

        if args.max_inference_chars < 1:
            raise ValueError(
                "--max-inference-chars must be >= 1"
            )

        run_evaluate(args)


if __name__ == "__main__":
    main()
