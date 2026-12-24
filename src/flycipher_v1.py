#!/usr/bin/env python3
"""
FlyCipher v1.1 — measured KC→MBON structural projection.

Architecture:
  Text context -> sparse KC activity (synthetic feature encoder)
  APL-inspired competition -> sparse KC population
  Measured FlyWire KC→MBON matrix -> 96 MBON activity channels
  DAN-inspired reward -> modulates supervised MBON readout learning
  DPM-inspired trace -> slow modulation of learning rate

The KC→MBON matrix is built from measured synapse counts in the user's
MB-local graph. Neural activity, APL inhibition, reward plasticity, and
DPM memory dynamics remain explicit computational assumptions.

This first version is a supervised aligned-example learner, not yet a
blind cryptanalysis solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EDGES = ROOT / "data" / "mushroom_body" / "mb_neuron_edges.parquet"
DEFAULT_ANNOTATIONS = ROOT / "annotations" / "neuron_annotations.tsv"
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def stable_hash(text: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little"
    )


def load_biology(edges_path: Path, annotations_path: Path) -> dict:
    if not edges_path.exists():
        raise FileNotFoundError(f"Missing MB graph: {edges_path}")
    if not annotations_path.exists():
        raise FileNotFoundError(f"Missing annotation table: {annotations_path}")

    edges = pd.read_parquet(edges_path)
    rename = {}
    if "pre_pt_root_id" in edges.columns and "pre_root_id" not in edges.columns:
        rename["pre_pt_root_id"] = "pre_root_id"
    if "post_pt_root_id" in edges.columns and "post_root_id" not in edges.columns:
        rename["post_pt_root_id"] = "post_root_id"
    if "synapses" in edges.columns and "syn_count" not in edges.columns:
        rename["synapses"] = "syn_count"
    edges = edges.rename(columns=rename)


    required = {
        "pre_root_id", "post_root_id", "pre_population",
        "post_population", "syn_count", "neuropil"
    }
    missing = required - set(edges.columns)
    if missing:
        raise ValueError(f"Missing edge columns {sorted(missing)}; got {list(edges.columns)}")

    ann = pd.read_csv(annotations_path, sep="\t", low_memory=False)
    required_ann = {"root_id", "cell_class"}
    if not required_ann.issubset(ann.columns):
        raise ValueError(f"Annotation table must contain {required_ann}")

    # Use annotation IDs as strings consistently; retain exact biological IDs.
    ann["root_id"] = ann["root_id"].astype(str)
    ann_by_id = ann.drop_duplicates("root_id").set_index("root_id", drop=False)

    kc_mbon = edges[
        edges["pre_population"].astype(str).eq("KC")
        & edges["post_population"].astype(str).eq("MBON")
    ].copy()
    if kc_mbon.empty:
        raise ValueError("No KC→MBON edges found in the MB graph.")

    kc_ids = sorted(kc_mbon["pre_root_id"].astype(str).unique())
    mbon_ids = sorted(kc_mbon["post_root_id"].astype(str).unique())
    kc_index = {root: i for i, root in enumerate(kc_ids)}
    mbon_index = {root: i for i, root in enumerate(mbon_ids)}

    # Build the anatomical projection matrix from measured synapse counts.
    # Rows are MBONs; columns are KCs.
    structural = np.zeros((len(mbon_ids), len(kc_ids)), dtype=np.float32)
    grouped = (
        kc_mbon.assign(
            pre_root_id=kc_mbon["pre_root_id"].astype(str),
            post_root_id=kc_mbon["post_root_id"].astype(str),
            syn_count=pd.to_numeric(kc_mbon["syn_count"], errors="coerce").fillna(0),
        )
        .groupby(["post_root_id", "pre_root_id"], as_index=False)["syn_count"]
        .sum()
    )
    for row in grouped.itertuples(index=False):
        structural[mbon_index[str(row.post_root_id)], kc_index[str(row.pre_root_id)]] = float(row.syn_count)

    # Compress dynamic range, then normalise each MBON's incoming structural
    # weights. This is a modelling choice, not a measured synaptic efficacy.
    structural = np.log1p(structural)
    row_sums = structural.sum(axis=1, keepdims=True)
    structural = np.divide(
        structural, row_sums, out=np.zeros_like(structural), where=row_sums > 0
    )

    mbin = ann[ann["cell_class"].astype(str).str.upper().eq("MBIN")].copy()
    mbin_rows = []
    for row in mbin.itertuples(index=False):
        d = row._asdict()
        mbin_rows.append({
            "root_id": str(d.get("root_id")),
            "cell_type": str(d.get("cell_type", "unknown")),
            "side": str(d.get("side", "unknown")),
            "top_nt": str(d.get("top_nt", "unknown")),
            "top_nt_conf": (
                float(d["top_nt_conf"])
                if d.get("top_nt_conf") is not None and pd.notna(d["top_nt_conf"])
                else None
            ),
        })

    dan_ids = ann.loc[
        ann["cell_class"].astype(str).str.upper().eq("DAN"), "root_id"
    ].astype(str).tolist()

    return {
        "edges": edges,
        "annotations": ann,
        "kc_mbon": kc_mbon,
        "kc_ids": kc_ids,
        "mbon_ids": mbon_ids,
        "structural_matrix": structural,
        "mbin": mbin_rows,
        "dan_count": len(dan_ids),
        "neuron_count": len(set(edges["pre_root_id"].astype(str)) | set(edges["post_root_id"].astype(str))),
        "edge_count": len(edges),
        "synapses": int(pd.to_numeric(edges["syn_count"]).sum()),
    }


class FlyCipher:
    def __init__(
        self,
        kc_ids: list[str],
        mbon_ids: list[str],
        structural_matrix: np.ndarray,
        active_kc: int = 48,
        seed: int = 42,
        learning_rate: float = 0.03,
        dpm_decay: float = 0.92,
    ):
        self.kc_ids = list(kc_ids)
        self.mbon_ids = list(mbon_ids)
        self.structural = np.asarray(structural_matrix, dtype=np.float32)
        self.n_kc = len(self.kc_ids)
        self.n_mbon = len(self.mbon_ids)
        self.active_kc = min(int(active_kc), self.n_kc)
        self.seed = int(seed)
        self.learning_rate = float(learning_rate)
        self.dpm_decay = float(dpm_decay)

        if self.structural.shape != (self.n_mbon, self.n_kc):
            raise ValueError("Structural matrix dimensions do not match KC/MBON IDs.")

        if not np.isfinite(self.structural).all():
            raise ValueError("Structural matrix contains NaN or infinity.")

        if np.any(self.structural < 0):
            raise ValueError("Structural matrix contains negative weights.")

        if self.n_kc == 0 or self.n_mbon == 0:
            raise ValueError("KC and MBON populations cannot be empty.")

        print(
            f"Validated projection: shape={self.structural.shape}, "
            f"min={self.structural.min():.6g}, "
            f"max={self.structural.max():.6g}"
        )

        # MBONs read out into 26 candidate plaintext symbols.
        self.readout = np.zeros((len(ALPHABET), self.n_mbon), dtype=np.float32)
        self.output_bias = np.zeros(len(ALPHABET), dtype=np.float32)
        self.dpm_trace = 0.0
        self.steps = 0
        self.metadata = {}

    def context_features(self, text: str, i: int) -> list[str]:
        left = text[max(0, i - 2):i]
        center = text[i]
        right = text[i + 1:i + 3]
        return [f"L:{left:>2}{center}", f"C:{left[-1:]}{center}{right[:1]}",
                f"R:{center}{right:<2}", f"T:{left[-1:]}{center}{right[:1]}"]

    def kc_activity(self, ciphertext: str, i: int) -> np.ndarray:
        x = np.zeros(self.n_kc, dtype=np.float32)
        for feature in self.context_features(ciphertext, i):
            h = stable_hash(feature) + self.seed
            for j in range(16):
                idx = (h + j * 2654435761) % self.n_kc
                x[int(idx)] += 1.0 / (1.0 + 0.04 * j)

        # APL-inspired winner-take-most competition.
        # This sparse competition is simulated, not read from APL physiology.
        if self.active_kc < self.n_kc:
            winners = np.argpartition(x, -self.active_kc)[-self.active_kc:]
            sparse = np.zeros_like(x)
            sparse[winners] = x[winners]
            x = sparse
        peak = x.max()
        if peak > 0:
            x /= peak
        return x

    def mbon_activity(self, ciphertext: str, i: int) -> np.ndarray:
        kc = self.kc_activity(ciphertext, i)

        if not np.isfinite(kc).all():
            raise FloatingPointError(f"Invalid KC activity at position {i}")

        # Compute MBON activity using an independent float64
        # row-wise sum instead of the BLAS matmul path.
        # This avoids the floating-point status-reporting issue
        # observed with this NumPy environment.
        mbon = np.sum(
            self.structural.astype(np.float64)
            * kc.astype(np.float64)[None, :],
            axis=1,
        )

        if not np.isfinite(mbon).all():
            raise FloatingPointError(
                f"Invalid MBON activity at position {i}"
            )

        mbon = mbon.astype(np.float32)

        peak = float(mbon.max())
        if peak > 0:
            mbon = mbon / peak

        return mbon.astype(np.float32, copy=False)

    def probabilities_from_activity(self, mbon: np.ndarray) -> np.ndarray:
        logits = self.readout @ mbon + self.output_bias

        if not np.isfinite(logits).all():
            raise FloatingPointError("Non-finite output logits detected.")

        logits = logits - logits.max()
        exp = np.exp(np.clip(logits, -40, 40))
        probs = exp / (exp.sum() + 1e-12)

        if not np.isfinite(probs).all():
            raise FloatingPointError("Non-finite output probabilities detected.")

        return probs

    def probabilities(self, ciphertext: str, i: int) -> np.ndarray:
        mbon = self.mbon_activity(ciphertext, i)
        return self.probabilities_from_activity(mbon)

    def train(self, ciphertext: str, plaintext: str, epochs: int = 10) -> list[dict]:
        cipher = "".join(c for c in ciphertext.upper() if c in ALPHABET)
        plain = "".join(c for c in plaintext.upper() if c in ALPHABET)

        if len(cipher) != len(plain):
            raise ValueError(
                f"Filtered ciphertext/plaintext lengths differ: "
                f"{len(cipher)} vs {len(plain)}"
            )
        if len(cipher) < 4:
            raise ValueError("Provide at least four aligned letters.")
        if epochs < 1:
            raise ValueError("Epoch count must be at least 1.")

        history = []

        for epoch in range(1, epochs + 1):
            correct = 0
            loss_sum = 0.0

            for i, char in enumerate(plain):
                mbon = self.mbon_activity(cipher, i)
                probs = self.probabilities_from_activity(mbon)

                target = ALPHABET.index(char)
                prediction = int(np.argmax(probs))

                correct += int(prediction == target)
                loss_sum += -np.log(float(probs[target]) + 1e-12)

                # Standard supervised cross-entropy gradient.
                # The gradient direction is NEVER reversed by reward.
                error = -probs.copy()
                error[target] += 1.0

                # DAN-inspired reward: correctness modulates the
                # learning strength, not the direction of learning.
                reward = 1.0 if prediction == target else 0.0
                reward_gate = 0.5 + 0.5 * reward

                # DPM-inspired bounded slow trace.
                dpm_gain = 1.0 + self.dpm_trace

                rate = self.learning_rate * reward_gate * dpm_gain

                # Gradient clipping for additional numerical stability.
                grad_w = np.outer(error, mbon)
                grad_b = error

                grad_norm = float(np.sqrt(
                    np.sum(grad_w * grad_w) + np.sum(grad_b * grad_b)
                ))
                if grad_norm > 5.0:
                    scale = 5.0 / grad_norm
                    grad_w *= scale
                    grad_b *= scale

                self.readout += rate * grad_w
                self.output_bias += rate * grad_b

                # Slow memory trace, bounded between zero and one.
                self.dpm_trace = (
                    self.dpm_decay * self.dpm_trace
                    + (1.0 - self.dpm_decay) * reward
                )
                self.dpm_trace = float(np.clip(self.dpm_trace, 0.0, 1.0))

                self.steps += 1

                if not (
                    np.isfinite(self.readout).all()
                    and np.isfinite(self.output_bias).all()
                ):
                    raise FloatingPointError(
                        f"Model parameters became invalid at epoch {epoch}, "
                        f"character {i}."
                    )

            history.append({
                "epoch": epoch,
                "accuracy": correct / len(plain),
                "cross_entropy": loss_sum / len(plain),
            })

        return history

    def decode(self, text: str) -> str:
        out = []
        upper = text.upper()
        for i, char in enumerate(upper):
            if char in ALPHABET:
                p = self.probabilities(upper, i)
                out.append(ALPHABET[int(np.argmax(p))])
            else:
                out.append(char)
        return "".join(out)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            kc_ids=np.asarray(self.kc_ids, dtype=str),
            mbon_ids=np.asarray(self.mbon_ids, dtype=str),
            structural=self.structural,
            readout=self.readout,
            output_bias=self.output_bias,
            active_kc=np.array(self.active_kc),
            seed=np.array(self.seed),
            learning_rate=np.array(self.learning_rate),
            dpm_decay=np.array(self.dpm_decay),
            dpm_trace=np.array(self.dpm_trace),
            steps=np.array(self.steps),
            metadata=np.array(json.dumps(self.metadata)),
        )

    @classmethod
    def load(cls, path: Path):
        z = np.load(path, allow_pickle=False)
        model = cls(
            z["kc_ids"].tolist(), z["mbon_ids"].tolist(), z["structural"],
            active_kc=int(z["active_kc"]), seed=int(z["seed"]),
            learning_rate=float(z["learning_rate"]), dpm_decay=float(z["dpm_decay"]),
        )
        model.readout = z["readout"].astype(np.float32)
        model.output_bias = z["output_bias"].astype(np.float32)
        model.dpm_trace = float(z["dpm_trace"])
        model.steps = int(z["steps"])
        model.metadata = json.loads(str(z["metadata"]))
        return model


def cmd_inspect(args):
    b = load_biology(args.edges, args.annotations)
    print("FLYCIPHER STRUCTURAL PROJECTION")
    print("=" * 58)
    print(f"MB graph: {b['neuron_count']:,} neurons, {b['edge_count']:,} neuropil-edge rows")
    print(f"Synapses: {b['synapses']:,}")
    print(f"Measured KC→MBON edge rows: {len(b['kc_mbon']):,}")
    print(f"KC IDs represented in KC→MBON edges: {len(b['kc_ids']):,}")
    print(f"MBON IDs represented in KC→MBON edges: {len(b['mbon_ids']):,}")
    print(f"Structural matrix shape (MBON × KC): {b['structural_matrix'].shape}")
    print(f"DAN annotation count: {b['dan_count']:,}")
    print("MBIN identities:")
    for x in b["mbin"]:
        conf = "n/a" if x["top_nt_conf"] is None else f"{x['top_nt_conf']:.3f}"
        print(f"  {x['cell_type']} {x['side']} | {x['root_id']} | {x['top_nt']} ({conf})")
    print("\nKC→MBON projection uses log1p(synapse_count), row-normalised per MBON.")
    print("This is a structural prior, not a measurement of synaptic efficacy.")


def cmd_train(args):
    b = load_biology(args.edges, args.annotations)
    model = FlyCipher(
        b["kc_ids"], b["mbon_ids"], b["structural_matrix"],
        active_kc=args.active_kc, seed=args.seed,
        learning_rate=args.learning_rate, dpm_decay=args.dpm_decay,
    )
    model.metadata = {
        "measured_kc_mbon_edge_rows": len(b["kc_mbon"]),
        "kc_count_in_projection": len(b["kc_ids"]),
        "mbon_count_in_projection": len(b["mbon_ids"]),
        "dan_annotation_count": b["dan_count"],
        "mbin": b["mbin"],
        "plasticity_and_activity_are_simulated": True,
    }
    cipher = Path(args.ciphertext).read_text(encoding="utf-8")
    plain = Path(args.plaintext).read_text(encoding="utf-8")
    history = model.train(cipher, plain, args.epochs)
    model.save(args.model)
    for row in history:
        print(f"Epoch {row['epoch']:>2}: accuracy={row['accuracy']:.3f}, loss={row['cross_entropy']:.4f}")
    print(f"Saved: {args.model}")
    print("Training is supervised and requires aligned plaintext/ciphertext.")


def cmd_decode(args):
    model = FlyCipher.load(args.model)
    text = Path(args.ciphertext).read_text(encoding="utf-8")
    print(model.decode(text))


def main():
    parser = argparse.ArgumentParser(description="FlyCipher v1.2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect")
    p.add_argument("--edges", type=Path, default=DEFAULT_EDGES)
    p.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("train")
    p.add_argument("--edges", type=Path, default=DEFAULT_EDGES)
    p.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    p.add_argument("--ciphertext", required=True)
    p.add_argument("--plaintext", required=True)
    p.add_argument("--model", type=Path, default=Path("models/flycipher_v1_1.npz"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--active-kc", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float, default=0.03)
    p.add_argument("--dpm-decay", type=float, default=0.92)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("decode")
    p.add_argument("--ciphertext", required=True)
    p.add_argument("--model", type=Path, required=True)
    p.set_defaults(func=cmd_decode)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
