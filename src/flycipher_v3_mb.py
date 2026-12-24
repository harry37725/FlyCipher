#!/usr/bin/env python3
"""
FlyCipher V3 — FlyWire Mushroom Body Engine

MB-1:
    128-symbol ASCII input
    Context-sensitive sparse KC encoding
    APL-inspired competitive sparsification
    Measured FlyWire KC -> MBON structural projection

Important:
    The connectome supplies measured anatomical connectivity.
    Neural activity and competition are computational simulations.
    This stage does not yet perform cryptanalysis or claim biological
    synaptic plasticity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EDGES = (
    ROOT / "data" / "mushroom_body" / "mb_neuron_edges.parquet"
)

DEFAULT_ANNOTATIONS = (
    ROOT / "annotations" / "neuron_annotations.tsv"
)

DEFAULT_DATASET = ROOT / "data" / "flycipher_v3"

ASCII_SIZE = 128


def stable_hash(value: str, seed: int) -> int:
    """Deterministic hash independent of Python's randomised hash()."""
    payload = f"{seed}:{value}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "little")


def load_biology(edges_path: Path, annotations_path: Path | None = None):
    """Load measured KC -> MBON connectivity and build its projection."""

    if not edges_path.exists():
        raise FileNotFoundError(f"Missing FlyWire graph: {edges_path}")

    edges = pd.read_parquet(edges_path)

    rename = {}

    if "pre_pt_root_id" in edges.columns:
        rename["pre_pt_root_id"] = "pre_root_id"

    if "post_pt_root_id" in edges.columns:
        rename["post_pt_root_id"] = "post_root_id"

    if "synapses" in edges.columns and "syn_count" not in edges.columns:
        rename["synapses"] = "syn_count"

    edges = edges.rename(columns=rename)

    required = {
        "pre_root_id",
        "post_root_id",
        "pre_population",
        "post_population",
        "syn_count",
    }

    missing = required - set(edges.columns)

    if missing:
        raise ValueError(
            f"Missing graph columns: {sorted(missing)}. "
            f"Available columns: {list(edges.columns)}"
        )

    kc_mbon = edges[
        edges["pre_population"].astype(str).eq("KC")
        & edges["post_population"].astype(str).eq("MBON")
    ].copy()

    if kc_mbon.empty:
        raise ValueError("No KC -> MBON connections were found.")

    kc_mbon["pre_root_id"] = kc_mbon["pre_root_id"].astype(str)
    kc_mbon["post_root_id"] = kc_mbon["post_root_id"].astype(str)

    kc_mbon["syn_count"] = pd.to_numeric(
        kc_mbon["syn_count"], errors="coerce"
    ).fillna(0).clip(lower=0)

    kc_ids = sorted(kc_mbon["pre_root_id"].unique())
    mbon_ids = sorted(kc_mbon["post_root_id"].unique())

    kc_index = {root: i for i, root in enumerate(kc_ids)}
    mbon_index = {root: i for i, root in enumerate(mbon_ids)}

    grouped = (
        kc_mbon.groupby(
            ["post_root_id", "pre_root_id"], as_index=False
        )["syn_count"]
        .sum()
    )

    structural = np.zeros(
        (len(mbon_ids), len(kc_ids)),
        dtype=np.float32,
    )

    rows = grouped["post_root_id"].map(mbon_index).to_numpy()
    cols = grouped["pre_root_id"].map(kc_index).to_numpy()
    values = grouped["syn_count"].to_numpy(dtype=np.float32)

    np.add.at(structural, (rows, cols), values)

    # Structural prior: compressed and normalised anatomical synapse counts.
    structural = np.log1p(structural)

    row_sums = structural.sum(axis=1, keepdims=True)

    structural = np.divide(
        structural,
        row_sums,
        out=np.zeros_like(structural),
        where=row_sums > 0,
    )

    annotations = None
    dan_count = None
    mbin_count = None

    if annotations_path is not None and annotations_path.exists():
        annotations = pd.read_csv(
            annotations_path,
            sep="\t",
            low_memory=False,
        )

        if "cell_class" in annotations.columns:
            classes = annotations["cell_class"].astype(str).str.upper()
            dan_count = int(classes.eq("DAN").sum())
            mbin_count = int(classes.eq("MBIN").sum())

    return {
        "kc_ids": kc_ids,
        "mbon_ids": mbon_ids,
        "structural": structural,
        "edge_rows": len(kc_mbon),
        "connection_pairs": len(grouped),
        "synapses": int(kc_mbon["syn_count"].sum()),
        "dan_count": dan_count,
        "mbin_count": mbin_count,
    }


class FlyWireMushroomBody:
    """
    Computational MB model using measured KC -> MBON anatomy.

    KC encoding and APL-inspired competition are simulated.
    """

    def __init__(
        self,
        biology: dict,
        active_kc: int = 48,
        seed: int = 42,
        hashes_per_feature: int = 16,
    ):
        self.kc_ids = list(biology["kc_ids"])
        self.mbon_ids = list(biology["mbon_ids"])

        self.structural = np.asarray(
            biology["structural"],
            dtype=np.float32,
        )

        self.n_kc = len(self.kc_ids)
        self.n_mbon = len(self.mbon_ids)

        self.active_kc = min(int(active_kc), self.n_kc)
        self.seed = int(seed)
        self.hashes_per_feature = int(hashes_per_feature)

        if self.n_kc == 0 or self.n_mbon == 0:
            raise ValueError("KC and MBON populations must be non-empty.")

        if self.structural.shape != (self.n_mbon, self.n_kc):
            raise ValueError("Structural projection dimensions are invalid.")

        if not np.isfinite(self.structural).all():
            raise ValueError("Structural matrix contains invalid values.")

        if self.active_kc < 1:
            raise ValueError("active_kc must be positive.")

        if self.hashes_per_feature < 1:
            raise ValueError("hashes_per_feature must be positive.")

    @staticmethod
    def _symbol(text: str, index: int) -> int:
        """Return ASCII value or -1 for a sequence boundary."""
        if index < 0 or index >= len(text):
            return -1

        value = ord(text[index])

        if not 0 <= value < ASCII_SIZE:
            raise ValueError(
                f"Non-ASCII character at position {index}: "
                f"U+{value:04X}"
            )

        return value

    def context_features(self, text: str, index: int) -> list[str]:
        """
        Build local context features.

        Each feature preserves the distinction between:
        - uppercase and lowercase
        - letters and punctuation
        - spaces and control characters
        """

        left2 = self._symbol(text, index - 2)
        left1 = self._symbol(text, index - 1)
        center = self._symbol(text, index)
        right1 = self._symbol(text, index + 1)
        right2 = self._symbol(text, index + 2)

        return [
            f"L:{left2}:{left1}:{center}",
            f"C:{left1}:{center}:{right1}",
            f"R:{center}:{right1}:{right2}",
            f"T:{left1}:{center}:{right1}:{right2}",
        ]

    def kc_activity(self, text: str, index: int) -> np.ndarray:
        """Generate sparse KC activity for one ciphertext position."""

        x = np.zeros(self.n_kc, dtype=np.float32)

        for feature in self.context_features(text, index):
            h = stable_hash(feature, self.seed)

            for j in range(self.hashes_per_feature):
                kc = (
                    h + j * 2654435761
                ) % self.n_kc

                x[int(kc)] += 1.0 / (1.0 + 0.04 * j)

        # APL-inspired winner-take-most competition.
        # This is a computational approximation, not measured APL activity.
        nonzero = np.flatnonzero(x)

        if len(nonzero) > self.active_kc:
            candidates = x[nonzero]
            winners = np.argpartition(
                candidates,
                -self.active_kc,
            )[-self.active_kc:]

            selected = nonzero[winners]

            sparse = np.zeros_like(x)
            sparse[selected] = x[selected]
            x = sparse

        peak = float(x.max())

        if peak > 0:
            x /= peak

        return x

    def mbon_activity(self, text: str, index: int) -> np.ndarray:
        """Project KC activity through the measured anatomical matrix."""

        kc = self.kc_activity(text, index)

        # Float64 accumulation for numerical stability.
        mbon = np.sum(
            self.structural.astype(np.float64)
            * kc.astype(np.float64)[None, :],
            axis=1,
        )

        mbon = mbon.astype(np.float32)

        peak = float(mbon.max())

        if peak > 0:
            mbon /= peak

        return mbon

    def encode(self, text: str) -> dict:
        """Generate KC and MBON activity statistics for a text sequence."""

        if not text:
            raise ValueError("Cannot encode an empty sequence.")

        # Validate the entire input before processing it.
        for i, char in enumerate(text):
            value = ord(char)
            if not 0 <= value < ASCII_SIZE:
                raise ValueError(
                    f"Non-ASCII character at position {i}: U+{value:04X}"
                )

        kc_active_counts = []
        mbon_activity_sum = np.zeros(self.n_mbon, dtype=np.float64)

        for i in range(len(text)):
            kc = self.kc_activity(text, i)
            mbon = self.mbon_activity(text, i)

            kc_active_counts.append(int(np.count_nonzero(kc)))
            mbon_activity_sum += mbon

        mean_mbon = mbon_activity_sum / len(text)

        return {
            "characters": len(text),
            "mean_active_kc": float(np.mean(kc_active_counts)),
            "min_active_kc": int(np.min(kc_active_counts)),
            "max_active_kc": int(np.max(kc_active_counts)),
            "mean_mbon_activity": float(mean_mbon.mean()),
            "max_mean_mbon_activity": float(mean_mbon.max()),
            "active_mbon_channels": int(np.count_nonzero(mean_mbon)),
        }


def inspect_model(model: FlyWireMushroomBody, biology: dict):
    print("\nFLYCIPHER V3 — FLYWIRE MUSHROOM BODY")
    print("=" * 64)

    print(f"Kenyon cells:                 {model.n_kc:,}")
    print(f"Mushroom body output neurons: {model.n_mbon:,}")
    print(f"KC -> MBON edge rows:         {biology['edge_rows']:,}")
    print(f"Unique KC -> MBON pairs:      {biology['connection_pairs']:,}")
    print(f"Measured synapses:            {biology['synapses']:,}")

    if biology["dan_count"] is not None:
        print(f"DAN annotations:              {biology['dan_count']:,}")

    if biology["mbin_count"] is not None:
        print(f"MBIN annotations:             {biology['mbin_count']:,}")

    print(f"Structural matrix:            {model.structural.shape}")
    print(f"Active KC target:              {model.active_kc}")
    print(f"Hashes per context feature:    {model.hashes_per_feature}")

    print(
        "Structural matrix range:     "
        f"{model.structural.min():.6f} to "
        f"{model.structural.max():.6f}"
    )

    print(
        "Mean MBON incoming weight:    "
        f"{model.structural.sum(axis=1).mean():.6f}"
    )

    print("\nBiological interpretation:")
    print("  KC -> MBON connectivity: measured FlyWire anatomy")
    print("  KC context encoding:      simulated")
    print("  APL competition:          simulated")
    print("  MBON activity:            simulated projection")


def load_first_episode(dataset_dir: Path):
    path = dataset_dir / "episodes.jsonl"

    if not path.exists():
        raise FileNotFoundError(f"Missing dataset: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return json.loads(line)

    raise ValueError("No episodes found in dataset.")


def cmd_inspect(args):
    biology = load_biology(args.edges, args.annotations)

    model = FlyWireMushroomBody(
        biology,
        active_kc=args.active_kc,
        seed=args.seed,
    )

    inspect_model(model, biology)


def cmd_probe(args):
    biology = load_biology(args.edges, args.annotations)

    model = FlyWireMushroomBody(
        biology,
        active_kc=args.active_kc,
        seed=args.seed,
    )

    episode = load_first_episode(args.dataset)

    support_cipher = episode["support_ciphertext"]
    query_cipher = episode["query_ciphertext"]

    # Query labels and plaintext are deliberately not loaded.
    support_stats = model.encode(support_cipher)
    query_stats = model.encode(query_cipher)

    print("\nFLYCIPHER V3 — MB-1 INPUT PROBE")
    print("=" * 64)
    print(f"Episode: {episode['episode_id']}")
    print(f"Split:   {episode['split']}")
    print(f"Alphabet size: {episode['alphabet_size']}")

    print("\nSUPPORT CIPHERTEXT")
    for key, value in support_stats.items():
        print(f"{key:28s} {value}")

    print("\nQUERY CIPHERTEXT")
    for key, value in query_stats.items():
        print(f"{key:28s} {value}")

    print("\nQuery plaintext was not loaded or used.")
    print("No model parameters were trained during this probe.")


def main():
    parser = argparse.ArgumentParser(
        description="FlyCipher V3 FlyWire Mushroom Body Engine"
    )

    parser.add_argument(
        "--edges",
        type=Path,
        default=DEFAULT_EDGES,
    )

    parser.add_argument(
        "--annotations",
        type=Path,
        default=DEFAULT_ANNOTATIONS,
    )

    parser.add_argument(
        "--active-kc",
        type=int,
        default=48,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect")
    p_inspect.set_defaults(func=cmd_inspect)

    p_probe = sub.add_parser("probe")
    p_probe.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )
    p_probe.set_defaults(func=cmd_probe)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
