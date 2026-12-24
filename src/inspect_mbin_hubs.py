
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mushroom_body"

edges = pd.read_parquet(DATA / "mb_neuron_edges.parquet")

mbin_ids = (
    set(edges.loc[
        edges["pre_population"] == "MBIN",
        "pre_pt_root_id"
    ].astype("uint64"))
    |
    set(edges.loc[
        edges["post_population"] == "MBIN",
        "post_pt_root_id"
    ].astype("uint64"))
)

print(f"\nMBIN neurons found: {len(mbin_ids)}")

results = []

for neuron_id in sorted(mbin_ids):
    incoming = edges[edges["post_pt_root_id"] == neuron_id]
    outgoing = edges[edges["pre_pt_root_id"] == neuron_id]

    print("\n" + "=" * 65)
    print(f"MBIN NEURON: {neuron_id}")
    print("=" * 65)

    print("\nINCOMING CONNECTIONS BY POPULATION AND NEUROPIL")

    incoming_summary = (
        incoming.groupby(["neuropil", "pre_population"])
        .agg(
            edges=("synapses", "size"),
            synapses=("synapses", "sum"),
        )
        .sort_values("synapses", ascending=False)
    )
    print(incoming_summary.to_string())

    print("\nOUTGOING CONNECTIONS BY POPULATION AND NEUROPIL")

    outgoing_summary = (
        outgoing.groupby(["neuropil", "post_population"])
        .agg(
            edges=("synapses", "size"),
            synapses=("synapses", "sum"),
        )
        .sort_values("synapses", ascending=False)
    )
    print(outgoing_summary.to_string())

    results.append({
        "mbin_id": int(neuron_id),
        "incoming_edges": len(incoming),
        "outgoing_edges": len(outgoing),
        "incoming_synapses": int(incoming["synapses"].sum()),
        "outgoing_synapses": int(outgoing["synapses"].sum()),
    })

pd.DataFrame(results).to_csv(
    DATA / "mbin_hub_audit.csv",
    index=False
)

print("\nSaved:", DATA / "mbin_hub_audit.csv")
