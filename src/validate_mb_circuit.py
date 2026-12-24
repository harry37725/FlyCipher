
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mushroom_body"

df = pd.read_parquet(DATA / "mushroom_body_connections.parquet")

print("\nFLYCIPHER CIRCUIT VALIDATION")
print("=" * 60)

# 1. Basic dataset integrity
print("\nDATASET")
print("Rows:", len(df))
print("Missing values:\n", df.isna().sum())

# 2. Unique neurons
pre_ids = set(df["pre_pt_root_id"].unique())
post_ids = set(df["post_pt_root_id"].unique())

print("\nNEURON COUNTS")
print("Presynaptic:", len(pre_ids))
print("Postsynaptic:", len(post_ids))
print("Only presynaptic:", len(pre_ids - post_ids))
print("Only postsynaptic:", len(post_ids - pre_ids))

# 3. Distinct pairs per population and neuropil
pair_counts = (
    df.groupby(
        ["neuropil", "pre_population", "post_population"]
    )
    .apply(
        lambda g: g[
            ["pre_pt_root_id", "post_pt_root_id"]
        ].drop_duplicates().shape[0]
    )
    .rename("distinct_pairs")
    .reset_index()
)

print("\nPAIR COUNTS")
print(pair_counts.to_string(index=False))

# 4. Investigate MBIN connections
mbin = df[
    (df["pre_population"] == "MBIN") |
    (df["post_population"] == "MBIN")
]

print("\nMBIN CONNECTIONS")
print("Rows:", len(mbin))
print("Unique MBIN presynaptic IDs:",
      mbin.loc[
          mbin["pre_population"] == "MBIN",
          "pre_pt_root_id"
      ].nunique())
print("Unique MBIN postsynaptic IDs:",
      mbin.loc[
          mbin["post_population"] == "MBIN",
          "post_pt_root_id"
      ].nunique())

print("\nMBIN NEURON PAIRS")
print(
    mbin.groupby(
        ["neuropil", "pre_population", "post_population"]
    )
    .agg(
        records=("syn_count", "size"),
        synapses=("syn_count", "sum"),
        distinct_pre=("pre_pt_root_id", "nunique"),
        distinct_post=("post_pt_root_id", "nunique"),
    )
    .to_string()
)

# 5. Synapse count integrity
print("\nSYNAPSE COUNTS")
print("Total synapses:", df["syn_count"].sum())
print("Zero/negative synapse rows:",
      (df["syn_count"] <= 0).sum())

print("\nVALIDATION COMPLETE")
