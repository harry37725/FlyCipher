from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/mushroom_body/mushroom_body_connections.parquet"
OUTPUT = ROOT / "data/mushroom_body"

def main():
    print("=" * 65)
    print("FLYCIPHER - MUSHROOM BODY COMPARTMENT ANALYSIS")
    print("=" * 65)

    df = pd.read_parquet(DATA)

    # 1. Discover neuropil regions
    neuropil_summary = (
        df.groupby("neuropil", dropna=False)
        .agg(
            connection_records=("syn_count", "size"),
            total_synapses=("syn_count", "sum"),
            average_synapses=("syn_count", "mean")
        )
        .sort_values("total_synapses", ascending=False)
    )

    print("\n1. NEUROPIL DISTRIBUTION")
    print(neuropil_summary.to_string())

    neuropil_summary.to_csv(
        OUTPUT / "neuropil_summary.csv"
    )

    # 2. Population connectivity by neuropil
    compartment_pairs = (
        df.groupby(
            ["neuropil", "pre_population", "post_population"],
            dropna=False
        )
        .agg(
            records=("syn_count", "size"),
            synapses=("syn_count", "sum")
        )
        .reset_index()
        .sort_values("synapses", ascending=False)
    )

    print("\n2. TOP 40 POPULATION CONNECTIONS BY REGION")
    print(compartment_pairs.head(40).to_string(index=False))

    compartment_pairs.to_csv(
        OUTPUT / "compartment_connectivity.csv",
        index=False
    )

    # 3. Distinct neurons in each population
    neurons = {}

    for population in ["KC", "DAN", "MBON", "MBIN"]:
        outgoing = df.loc[
            df["pre_population"] == population,
            "pre_pt_root_id"
        ].nunique()

        incoming = df.loc[
            df["post_population"] == population,
            "post_pt_root_id"
        ].nunique()

        neurons[population] = {
            "outgoing_neurons": outgoing,
            "incoming_neurons": incoming
        }

    print("\n3. CONNECTED NEURONS")
    for population, values in neurons.items():
        print(population, values)

    print("\nANALYSIS COMPLETE")
    print("Results saved in:", OUTPUT)


if __name__ == "__main__":
    main()
