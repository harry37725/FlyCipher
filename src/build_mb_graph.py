
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mushroom_body"

source = DATA / "mushroom_body_connections.parquet"

mb_regions = [
    "MB_CA_L", "MB_CA_R",
    "MB_PED_L", "MB_PED_R",
    "MB_ML_L", "MB_ML_R",
    "MB_VL_L", "MB_VL_R",
]

print("Loading FlyCipher connection dataset...")
df = pd.read_parquet(source)

# Keep only connections physically localised to MB neuropils.
mb = df[df["neuropil"].isin(mb_regions)].copy()

# Count actual neuron pairs, not just unique presynaptic neurons.
pair_columns = [
    "neuropil",
    "pre_pt_root_id",
    "post_pt_root_id",
    "pre_population",
    "post_population",
]

duplicate_rows = mb.duplicated(pair_columns).sum()

# Build neuron-to-neuron edges.
edges = (
    mb.groupby(pair_columns, as_index=False)
    .agg(
        records=("syn_count", "size"),
        synapses=("syn_count", "sum"),
    )
)

# Save the filtered raw connection records.
raw_path = DATA / "mb_local_connections.parquet"
mb.to_parquet(raw_path, index=False)

# Save the neuron-level edge table.
edge_path = DATA / "mb_neuron_edges.parquet"
edges.to_parquet(edge_path, index=False)

# Population-level summary.
summary = (
    edges.groupby(
        ["neuropil", "pre_population", "post_population"],
        as_index=False
    )
    .agg(
        distinct_pairs=("synapses", "size"),
        records=("records", "sum"),
        synapses=("synapses", "sum"),
    )
    .sort_values("synapses", ascending=False)
)

summary_path = DATA / "mb_graph_summary.csv"
summary.to_csv(summary_path, index=False)

print("\nFLYCIPHER MB GRAPH")
print("=" * 60)
print("MB-local records:", len(mb))
print("MB-local synapses:", int(mb["syn_count"].sum()))
print("Unique neurons:", len(
    set(mb["pre_pt_root_id"]) | set(mb["post_pt_root_id"])
))
print("Duplicate neuron-pair rows:", duplicate_rows)
print("Unique neuron-level edges:", len(edges))

print("\nPOPULATION CONNECTIVITY")
print(summary.to_string(index=False))

print("\nSAVED FILES")
print(raw_path)
print(edge_path)
print(summary_path)
