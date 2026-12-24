#!/usr/bin/env python3
"""FlyCipher V3 — MB-5.0 trainable FlyWire mushroom-body experiment.

This is a neural-first experimental baseline, not a claim of biological
fidelity or guaranteed exact cryptanalysis. It preserves measured KC->MBON
anatomy as a structural prior and adds trainable KC->MBON modulation, a
DAN-inspired global reward-prediction-error gate, and a recurrent decoder.

Training uses labelled, independently keyed TRAIN episodes only. Validation
and test predictions are generated from query ciphertext alone; query labels
are opened only after predictions have been frozen.

Run from the FlyCipher/brain project root after placing this file in src/:
  python src/flycipher_v3_mb50_trainable_mushroom_body.py train --workers 4
  python src/flycipher_v3_mb50_trainable_mushroom_body.py evaluate --checkpoint data/flycipher_v3/mb50_best.pt --split validation
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

# Keep numerical libraries from starting nested thread pools inside workers.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from flycipher_v3_mb import (  # noqa: E402
    DEFAULT_ANNOTATIONS,
    DEFAULT_EDGES,
    FlyWireMushroomBody,
    load_biology,
)

DEFAULT_DATA = ROOT / "data" / "flycipher_v3"
DEFAULT_OUTPUT = DEFAULT_DATA / "mb50_trainable_mushroom_body.pt"
DEFAULT_RESULTS = DEFAULT_DATA / "mb50_results.json"
ASCII_SIZE = 128
_WORKER_ENCODER = None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}")
    return rows


def load_episodes(dataset_dir: Path):
    return read_jsonl(dataset_dir / "episodes.jsonl")


def load_label_map(dataset_dir: Path, allowed_ids: set[str]):
    """Retain labels only for explicitly authorised episode IDs."""
    path = dataset_dir / "query_labels.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    label_map = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            eid = str(row.get("episode_id", ""))
            if eid in allowed_ids:
                label_map[eid] = str(row["query_plaintext"])
    return label_map


def validate_ascii(text: str, where: str) -> None:
    for i, ch in enumerate(text):
        if not 0 <= ord(ch) < ASCII_SIZE:
            raise ValueError(f"Non-ASCII character in {where} at index {i}: U+{ord(ch):04X}")


def worker_init(edges_path: str, annotations_path: str, active_kc: int, seed: int):
    global _WORKER_ENCODER
    biology = load_biology(Path(edges_path), Path(annotations_path) if annotations_path else None)
    _WORKER_ENCODER = FlyWireMushroomBody(biology, active_kc=active_kc, seed=seed)


def encode_text_task(task: tuple[str, str]):
    """Return sparse KC indices/values for one sequence; safe for spawn workers."""
    episode_id, text = task
    if _WORKER_ENCODER is None:
        raise RuntimeError("Feature worker was not initialised")
    validate_ascii(text, episode_id)
    n = len(text)
    k = _WORKER_ENCODER.active_kc
    indices = np.full((n, k), -1, dtype=np.int32)
    values = np.zeros((n, k), dtype=np.float32)
    for pos in range(n):
        activity = _WORKER_ENCODER.kc_activity(text, pos)
        active = np.flatnonzero(activity)
        count = min(k, len(active))
        if count:
            indices[pos, :count] = active[:count]
            values[pos, :count] = activity[active[:count]]
    return episode_id, text, indices, values


def encode_tasks(tasks, edges: Path, annotations: Path | None, active_kc: int,
                 seed: int, workers: int):
    if workers <= 1:
        worker_init(str(edges), str(annotations) if annotations else "", active_kc, seed)
        return [encode_text_task(task) for task in tasks]
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=worker_init,
        initargs=(str(edges), str(annotations) if annotations else "", active_kc, seed),
    ) as pool:
        return list(pool.map(encode_text_task, tasks, chunksize=1))


class TrainableFlyWireMB(nn.Module):
    """Sparse KC input -> plastic KC/MBON projection -> recurrent symbol readout."""
    def __init__(self, structural: np.ndarray, active_kc: int, hidden: int = 96,
                 embedding: int = 32, dropout: float = 0.10):
        super().__init__()
        structural_t = torch.as_tensor(structural, dtype=torch.float32)
        self.register_buffer("structural", structural_t)
        self.register_buffer("anatomical_mask", (structural_t > 0).float())
        self.n_mbon, self.n_kc = structural_t.shape
        self.active_kc = int(active_kc)

        # Multiplicative plasticity preserves absent anatomical edges.
        self.kc_mbon_log_gain = nn.Parameter(torch.zeros_like(structural_t))
        self.symbol_embedding = nn.Embedding(ASCII_SIZE, embedding)
        self.mbon_projection = nn.Linear(self.n_mbon, 64)
        self.input_projection = nn.Linear(embedding + 64, hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.recurrent = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(hidden * 2, ASCII_SIZE)

    def forward(self, symbols: torch.Tensor, kc_indices: torch.Tensor,
                kc_values: torch.Tensor) -> torch.Tensor:
        # Input shapes: [batch,time], [batch,time,active_kc], same for values.
        batch, steps = symbols.shape
        kc = torch.zeros(batch, steps, self.n_kc, device=symbols.device,
                         dtype=kc_values.dtype)
        valid = kc_indices >= 0
        safe_idx = kc_indices.clamp(min=0)
        kc.scatter_add_(2, safe_idx, kc_values * valid.to(kc_values.dtype))
        gains = torch.exp(torch.clamp(self.kc_mbon_log_gain, -2.0, 2.0))
        effective = self.structural * gains * self.anatomical_mask
        mbon = torch.matmul(kc, effective.t())
        mbon = mbon / mbon.amax(dim=-1, keepdim=True).clamp_min(1e-6)
        mbon = torch.tanh(self.mbon_projection(mbon))
        embedded = self.symbol_embedding(symbols)
        x = self.input_norm(self.input_projection(torch.cat([embedded, mbon], dim=-1)))
        recurrent, _ = self.recurrent(x)
        return self.readout(self.dropout(recurrent))


def to_tensors(item, device):
    _, text, indices, values = item
    symbols = torch.tensor([ord(c) for c in text], dtype=torch.long, device=device).unsqueeze(0)
    idx = torch.as_tensor(indices, dtype=torch.long, device=device).unsqueeze(0)
    val = torch.as_tensor(values, dtype=torch.float32, device=device).unsqueeze(0)
    return symbols, idx, val


def windows(length: int, width: int):
    for start in range(0, length, width):
        end = min(length, start + width)
        yield start, end


def train_one_batch(model, optimizer, batch_items, device, previous_loss, dan_gain):
    """Synchronous minibatch update over independent episode sequences."""
    batch_size = len(batch_items)
    max_steps = max(end - start for _, _, start, end in batch_items)
    active_kc = batch_items[0][0][2].shape[1]
    symbols = np.zeros((batch_size, max_steps), dtype=np.int64)
    indices = np.full((batch_size, max_steps, active_kc), -1, dtype=np.int64)
    values = np.zeros((batch_size, max_steps, active_kc), dtype=np.float32)
    targets = np.zeros((batch_size, max_steps), dtype=np.int64)
    mask = np.zeros((batch_size, max_steps), dtype=np.float32)

    for row, (item, plaintext, start, end) in enumerate(batch_items):
        text = item[1]
        length = end - start
        symbols[row, :length] = [ord(c) for c in text[start:end]]
        targets[row, :length] = [ord(c) for c in plaintext[start:end]]
        indices[row, :length] = item[2][start:end]
        values[row, :length] = item[3][start:end]
        mask[row, :length] = 1.0

    symbols_t = torch.as_tensor(symbols, dtype=torch.long, device=device)
    indices_t = torch.as_tensor(indices, dtype=torch.long, device=device)
    values_t = torch.as_tensor(values, dtype=torch.float32, device=device)
    targets_t = torch.as_tensor(targets, dtype=torch.long, device=device)
    mask_t = torch.as_tensor(mask, dtype=torch.float32, device=device)

    optimizer.zero_grad(set_to_none=True)
    logits = model(symbols_t, indices_t, values_t)
    per_symbol = F.cross_entropy(logits.reshape(-1, ASCII_SIZE),
                                 targets_t.reshape(-1), reduction="none").reshape_as(targets_t)
    loss = (per_symbol * mask_t).sum() / mask_t.sum().clamp_min(1.0)
    loss.backward()
    current = float(loss.detach().cpu())
    # DAN-inspired global modulatory signal: improvement in prediction error
    # modulates plastic KC->MBON updates. This is simulated, not measured DAN activity.
    if previous_loss is not None and model.kc_mbon_log_gain.grad is not None:
        rpe = (previous_loss - current) / max(abs(previous_loss), 0.10)
        modulation = 1.0 + dan_gain * math.tanh(rpe)
        model.kc_mbon_log_gain.grad.mul_(modulation)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    with torch.no_grad():
        model.kc_mbon_log_gain.clamp_(-2.0, 2.0)
    return current


@torch.no_grad()
def predict_item(model, item, device, max_len: int):
    symbols, indices, values = to_tensors(item, device)
    out = []
    for start, end in windows(symbols.shape[1], max_len):
        logits = model(symbols[:, start:end], indices[:, start:end], values[:, start:end])
        pred = logits.argmax(dim=-1)[0].cpu().numpy().tolist()
        out.extend(chr(int(v)) for v in pred)
    return "".join(out)


def choose_device(requested: str):
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collect_training_tasks(episodes, label_map):
    tasks, targets = [], []
    for ep in episodes:
        if ep.get("split") != "train":
            continue
        eid = str(ep["episode_id"])
        support_c = str(ep.get("support_ciphertext", ""))
        support_p = str(ep.get("support_plaintext", ""))
        query_c = str(ep.get("query_ciphertext", ""))
        query_p = label_map.get(eid)
        if not support_c or not query_c or query_p is None:
            continue
        if len(support_c) != len(support_p) or len(query_c) != len(query_p):
            raise ValueError(f"Training episode {eid} has mismatched cipher/plain lengths")
        tasks.extend([(f"{eid}:support", support_c), (f"{eid}:query", query_c)])
        targets.extend([support_p, query_p])
    if not tasks:
        raise ValueError("No usable labelled train episodes found")
    return tasks, targets


def run_train(args):
    seed_everything(args.seed)
    episodes = load_episodes(args.dataset)
    train_ids = {str(ep["episode_id"]) for ep in episodes if ep.get("split") == "train"}
    labels = load_label_map(args.dataset, train_ids)
    train_tasks, train_targets = collect_training_tasks(episodes, labels)
    print(f"Training sequences: {len(train_tasks)} | workers: {args.workers}")
    print("Preparing sparse KC activity using the FlyWire MB-1 encoder...")
    encoded = encode_tasks(train_tasks, args.edges, args.annotations, args.active_kc,
                           args.seed, args.workers)
    by_id = {row[0]: row for row in encoded}

    biology = load_biology(args.edges, args.annotations)
    device = choose_device(args.device)
    model = TrainableFlyWireMB(biology["structural"], args.active_kc,
                               hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best = float("inf")
    history = []
    # Build fixed-length windows once; shuffle and batch independent sequences
    # each epoch. The minibatch is computed together on CPU/MPS, while the
    # four-worker pool above parallelises episode-level KC feature extraction.
    chunks = []
    for task, target in zip(train_tasks, train_targets):
        item = by_id[task[0]]
        for start, end in windows(len(item[1]), args.max_len):
            chunks.append((item, target, start, end))
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(chunks)))
        random.shuffle(order)
        model.train()
        epoch_losses = []
        previous_loss = None
        batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        for n, batch_ids in enumerate(batches, 1):
            batch_items = [chunks[i] for i in batch_ids]
            loss = train_one_batch(model, optimizer, batch_items, device,
                                   previous_loss, args.dan_gain)
            previous_loss = loss
            epoch_losses.append(loss)
            if n % max(1, len(batches) // 5) == 0 or n == len(batches):
                print(f"epoch {epoch:03d}/{args.epochs} | minibatch {n:04d}/{len(batches)} | loss {loss:.4f}")
        mean_loss = float(np.mean(epoch_losses))
        history.append({"epoch": epoch, "train_loss": mean_loss})
        print(f"EPOCH {epoch:03d} COMPLETE | mean train loss={mean_loss:.5f}")
        if mean_loss < best:
            best = mean_loss
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "structural": biology["structural"],
                "active_kc": args.active_kc,
                "hidden": args.hidden,
                "seed": args.seed,
                "history": history,
                "biology": {k: v for k, v in biology.items() if k not in {"structural", "kc_ids", "mbon_ids"}},
                "kc_ids": biology["kc_ids"],
                "mbon_ids": biology["mbon_ids"],
                "config": vars(args) | {"output": str(args.output), "dataset": str(args.dataset),
                                         "edges": str(args.edges), "annotations": str(args.annotations)},
                "scientific_note": "Measured FlyWire KC->MBON anatomy; simulated activity, plasticity, DAN gate and decoder.",
            }, args.output)
            print(f"  saved best checkpoint: {args.output}")
    print(f"\nTraining finished. Best train loss: {best:.5f}")
    print("This is a training-loss checkpoint; held-out exact recovery must be measured separately.")


def load_checkpoint(path: Path, device):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = TrainableFlyWireMB(checkpoint["structural"], checkpoint["active_kc"],
                               hidden=checkpoint["hidden"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def run_evaluate(args):
    # Phase 1: do not load query_labels.jsonl. Only ciphertext and checkpoint.
    episodes = [ep for ep in read_jsonl(args.dataset / "episodes.jsonl")
                if ep.get("split") == args.split]
    if not episodes:
        raise ValueError(f"No episodes found for split {args.split!r}")
    tasks = [(str(ep["episode_id"]), str(ep["query_ciphertext"])) for ep in episodes]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    device = choose_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device)
    print(f"PHASE 1 — CIPHERTEXT-ONLY PREDICTION | split={args.split} | episodes={len(tasks)}")
    encoded = encode_tasks(tasks, args.edges, args.annotations,
                           int(checkpoint["active_kc"]), int(checkpoint["seed"]), args.workers)
    encoded_map = {row[0]: row for row in encoded}
    predictions = {}
    for ep in episodes:
        eid = str(ep["episode_id"])
        predictions[eid] = predict_item(model, encoded_map[eid], device, args.max_len)
        print(f"{eid} | predicted {len(predictions[eid]):,} characters | truth still closed")

    # Freeze predictions before opening any query truth.
    frozen = dict(predictions)
    print("\nPHASE 2 — OPEN QUERY LABELS AFTER PREDICTIONS ARE FROZEN")
    target_ids = {str(ep["episode_id"]) for ep in episodes}
    label_map = load_label_map(args.dataset, target_ids)
    rows = []
    total_chars = correct_chars = exact = 0
    for ep in episodes:
        eid = str(ep["episode_id"])
        truth = label_map.get(eid)
        pred = frozen[eid]
        if truth is None:
            print(f"{eid} | truth missing; prediction retained, metrics skipped")
            continue
        if len(truth) != len(pred):
            raise ValueError(f"Truth length mismatch for {eid}: {len(truth)} vs {len(pred)}")
        correct = sum(a == b for a, b in zip(pred, truth))
        acc = correct / max(1, len(truth))
        is_exact = pred == truth
        total_chars += len(truth)
        correct_chars += correct
        exact += int(is_exact)
        rows.append({"episode_id": eid, "characters": len(truth), "correct": correct,
                     "accuracy": acc, "exact": is_exact, "prediction": pred, "truth": truth})
        print(f"{eid} | char={acc*100:7.3f}% | exact={'YES' if is_exact else 'NO'}")
        if args.show_text:
            print("PRED:", repr(pred))
            print("TRUE:", repr(truth))
    result = {
        "model": "MB-5.0 trainable FlyWire mushroom body",
        "split": args.split,
        "target_support_used": 0,
        "target_labels_loaded_after_predictions": True,
        "episodes_scored": len(rows),
        "characters": total_chars,
        "character_accuracy": correct_chars / max(1, total_chars),
        "exact_episodes": exact,
        "exact_rate": exact / max(1, len(rows)),
        "episodes": rows,
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(result, ensure_ascii=True, indent=2), encoding="utf-8")
    print("\nSUMMARY")
    print(f"Character accuracy: {result['character_accuracy']*100:.3f}%")
    print(f"Exact recovery:     {exact}/{len(rows)}")
    print(f"Saved: {args.results}")


def build_parser():
    parser = argparse.ArgumentParser(description="MB-5.0 trainable FlyWire mushroom-body experiment")
    parser.add_argument("--edges", type=Path, default=DEFAULT_EDGES)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--active-kc", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train using labelled train episodes only")
    # Repeat common options on the subcommands so the natural CLI form works:
    # `script train --workers 4` as well as `script --workers 4 train`.
    for flag, kwargs in [
        ("--edges", {"type": Path, "default": argparse.SUPPRESS}),
        ("--annotations", {"type": Path, "default": argparse.SUPPRESS}),
        ("--dataset", {"type": Path, "default": argparse.SUPPRESS}),
        ("--workers", {"type": int, "default": argparse.SUPPRESS}),
        ("--active-kc", {"type": int, "default": argparse.SUPPRESS}),
        ("--seed", {"type": int, "default": argparse.SUPPRESS}),
        ("--device", {"choices": ["auto", "cpu", "mps", "cuda"], "default": argparse.SUPPRESS}),
    ]:
        train.add_argument(flag, **kwargs)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--max-len", type=int, default=256)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--hidden", type=int, default=96)
    train.add_argument("--lr", type=float, default=0.0005)
    train.add_argument("--weight-decay", type=float, default=0.0001)
    train.add_argument("--dan-gain", type=float, default=0.25)
    train.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    train.set_defaults(func=run_train)

    evaluate = sub.add_parser("evaluate", help="ciphertext-only held-out evaluation")
    for flag, kwargs in [
        ("--edges", {"type": Path, "default": argparse.SUPPRESS}),
        ("--annotations", {"type": Path, "default": argparse.SUPPRESS}),
        ("--dataset", {"type": Path, "default": argparse.SUPPRESS}),
        ("--workers", {"type": int, "default": argparse.SUPPRESS}),
        ("--active-kc", {"type": int, "default": argparse.SUPPRESS}),
        ("--seed", {"type": int, "default": argparse.SUPPRESS}),
        ("--device", {"choices": ["auto", "cpu", "mps", "cuda"], "default": argparse.SUPPRESS}),
    ]:
        evaluate.add_argument(flag, **kwargs)
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    evaluate.add_argument("--split", choices=["validation", "test", "benchmark"], default="validation")
    evaluate.add_argument("--max-len", type=int, default=256)
    evaluate.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    evaluate.add_argument("--show-text", action="store_true")
    evaluate.set_defaults(func=run_evaluate)
    return parser


def main():
    args = build_parser().parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.active_kc < 1:
        raise ValueError("--active-kc must be >= 1")
    if hasattr(args, "batch_size") and args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    args.func(args)


if __name__ == "__main__":
    main()
