from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BRAIN = ROOT
OUT = ROOT / "data" / "mushroom_body"

connections = pd.read_feather(
    BRAIN / "proofread_connections_783.feather",
    columns=[
        "pre_pt_root_id",
        "post_pt_root_id",
        "neuropil",
        "syn_count"
    ]
)

annotations = pd.read_csv(
    BRAIN / "annotations" / "neuron_annotations.tsv",
    sep="\t",
    low_memory=False
)

# Exact biological population labels
annotations["population"] = annotations["cell_class"].map({
    "Kenyon_Cell": "KC",
    "MBON": "MBON",
    "DAN": "DAN",
    "MBIN": "MBIN"
})

annotations = annotations.dropna(subset=["population"]).copy()
annotations["root_id"] = annotations["root_id"].astype("uint64")

# Focus on the four anatomical MB neuropil regions
mb_regions = ["MB_CA", "MB_PED", "MB_ML", "MB_VL"]

connections = connections[
    connections["neuropil"].str.replace(
        r"_[LR]$", "", regex=True
    ).isin(mb_regions)
].copy()

# Map neuron populations
population_map = annotations.set_index(
    "root_id"
)["population"].to_dict()

connections["pre_population"] = (
    connections["pre_pt_root_id"].map(population_map)
)

connections["post_population"] = (
    connections["post_pt_root_id"].map(population_map)
)

# Keep connections with both endpoints classified
connections = connections.dropna(
    subset=["pre_population", "post_population"]
)

# Summarise actual MB-localised connectivity
summary = (
    connections.groupby(
        ["neuropil", "pre_population", "post_population"],
        observed=True
    )
    .agg(
        records=("syn_count", "size"),
        synapses=("syn_count", "sum"),
        distinct_pairs=("pre_pt_root_id", "nunique")
    )
    .reset_index()
    .sort_values("synapses", ascending=False)
)

OUT.mkdir(parents=True, exist_ok=True)

summary.to_csv(OUT / "mb_local_connectivity.csv", index=False)

print("\nFLYCIPHER - BIOLOGICAL MB CIRCUIT")
print("=" * 60)
print(summary.to_string(index=False))

print("\nTotal MB-localised connection records:", len(connections))
print("Unique presynaptic neurons:", connections["pre_pt_root_id"].nunique())
print("Unique postsynaptic neurons:", connections["post_pt_root_id"].nunique())

print("\nSaved: mb_local_connectivity.csv")
