
from pathlib import Path
import pandas as pd

# Resolve paths relative to this script, not Terminal's working directory.
ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_FILE = ROOT / "annotations" / "neuron_annotations.tsv"
CONNECTION_FILE = ROOT / "proofread_connections_783.feather"
OUTPUT_DIR = ROOT / "data" / "mushroom_body"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 65)
    print("FLYCIPHER - MUSHROOM BODY CIRCUIT EXTRACTOR")
    print("=" * 65)

    # Load biological annotations
    annotations = pd.read_csv(
        ANNOTATION_FILE,
        sep="\t",
        low_memory=False
    )

    annotations["root_id"] = pd.to_numeric(
        annotations["root_id"], errors="coerce"
    )

    annotations = annotations.dropna(subset=["root_id"])
    annotations["root_id"] = annotations["root_id"].astype("uint64")

    # Identify the neuron populations using their annotated classes
    classes = {
        "KC": "Kenyon_Cell",
        "MBON": "MBON",
        "DAN": "DAN",
        "MBIN": "MBIN",
    }

    annotations["population"] = None

    for population, cell_class in classes.items():
        mask = annotations["cell_class"].eq(cell_class)
        annotations.loc[mask, "population"] = population

    selected = annotations[
        annotations["population"].notna()
    ].copy()

    print("\nANNOTATED POPULATIONS")

    for population in classes:
        count = (selected["population"] == population).sum()
        print(f"{population}: {count:,}")

    # Map biological neuron IDs to their populations
    population_map = dict(
        zip(selected["root_id"], selected["population"])
    )

    neuron_ids = set(population_map)

    print(f"\nUnique selected neurons: {len(neuron_ids):,}")

    # Read only the columns needed from the large connection dataset
    print("\nLoading connectivity records...")

    connections = pd.read_feather(
        CONNECTION_FILE,
        columns=[
            "pre_pt_root_id",
            "post_pt_root_id",
            "neuropil",
            "syn_count",
        ]
    )

    print(f"Total connections: {len(connections):,}")

    # Retain connections where both endpoints are annotated
    # members of our selected populations.
    mask = (
        connections["pre_pt_root_id"].isin(neuron_ids)
        & connections["post_pt_root_id"].isin(neuron_ids)
    )

    circuit = connections.loc[mask].copy()

    circuit["pre_population"] = (
        circuit["pre_pt_root_id"].map(population_map)
    )

    circuit["post_population"] = (
        circuit["post_pt_root_id"].map(population_map)
    )

    # Save extracted connectivity
    output_file = OUTPUT_DIR / "mushroom_body_connections.parquet"
    circuit.to_parquet(output_file, index=False)

    # Summarise population-to-population connectivity
    summary = (
        circuit.groupby(
            ["pre_population", "post_population"],
            observed=True
        )
        .agg(
            connection_records=("syn_count", "size"),
            total_synapses=("syn_count", "sum"),
            average_synapses=("syn_count", "mean")
        )
        .reset_index()
    )

    summary_file = OUTPUT_DIR / "population_connectivity.csv"
    summary.to_csv(summary_file, index=False)

    print("\nPOPULATION CONNECTIVITY")
    print(summary.to_string(index=False))

    print("\nRESULTS")
    print(f"Extracted records: {len(circuit):,}")
    print(f"Connectivity file: {output_file}")
    print(f"Summary file: {summary_file}")

    print("\nEXTRACTION COMPLETE")


if __name__ == "__main__":
    main()
