
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import networkx as nx


# ============================================================
# FLYCIPHER - MUSHROOM BODY TOPOLOGY ANALYSIS
# ============================================================

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "mushroom_body"

INPUT_FILE = DATA_DIR / "mb_neuron_edges.parquet"

OUTPUT_NEURON_METRICS = DATA_DIR / "mb_neuron_metrics.csv"
OUTPUT_POPULATION_METRICS = DATA_DIR / "mb_population_metrics.csv"
OUTPUT_HUBS = DATA_DIR / "mb_hub_neurons.csv"
OUTPUT_REPORT = DATA_DIR / "mb_topology_report.txt"

TOP_N_HUBS = 100

REQUIRED_COLUMNS = {
    "neuropil",
    "pre_pt_root_id",
    "post_pt_root_id",
    "pre_population",
    "post_population",
    "records",
    "synapses",
}


def load_edges():
    """Load and validate the MB-local neuron-level edge dataset."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}\n"
            "Run build_mb_graph.py first."
        )

    print("\nLoading MB neuron edges...")
    df = pd.read_parquet(INPUT_FILE)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()

    df["pre_pt_root_id"] = df["pre_pt_root_id"].astype("uint64")
    df["post_pt_root_id"] = df["post_pt_root_id"].astype("uint64")
    df["records"] = pd.to_numeric(df["records"], errors="raise")
    df["synapses"] = pd.to_numeric(df["synapses"], errors="raise")

    if df[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Null values found in required columns.")

    if (df["synapses"] <= 0).any():
        raise ValueError("Non-positive synapse counts found.")

    print(f"Loaded edges: {len(df):,}")
    print(f"Neuropils: {df['neuropil'].nunique():,}")

    return df


def build_population_map(df):
    """Create one population label for each neuron."""

    pre = df[["pre_pt_root_id", "pre_population"]].rename(
        columns={
            "pre_pt_root_id": "neuron_id",
            "pre_population": "population",
        }
    )

    post = df[["post_pt_root_id", "post_population"]].rename(
        columns={
            "post_pt_root_id": "neuron_id",
            "post_population": "population",
        }
    )

    combined = pd.concat([pre, post], ignore_index=True).drop_duplicates()

    conflicts = combined.groupby("neuron_id")["population"].nunique()
    conflicts = conflicts[conflicts > 1]

    if not conflicts.empty:
        raise ValueError(
            f"{len(conflicts)} neurons have conflicting population labels."
        )

    return (
        combined.drop_duplicates("neuron_id")
        .set_index("neuron_id")["population"]
        .to_dict()
    )


def build_global_graph(df, population_map):
    """
    Build a directed graph collapsed across neuropils.

    An edge A -> B means neuron A has a recorded connection
    to neuron B in at least one MB neuropil.
    """

    print("\nBuilding global directed graph...")

    collapsed = (
        df.groupby(
            ["pre_pt_root_id", "post_pt_root_id"],
            as_index=False,
        )
        .agg(
            records=("records", "sum"),
            synapses=("synapses", "sum"),
            neuropil_count=("neuropil", "nunique"),
        )
    )

    graph = nx.DiGraph()

    for neuron_id, population in population_map.items():
        graph.add_node(
            int(neuron_id),
            population=population,
        )

    for row in collapsed.itertuples(index=False):
        graph.add_edge(
            int(row.pre_pt_root_id),
            int(row.post_pt_root_id),
            records=int(row.records),
            synapses=int(row.synapses),
            neuropil_count=int(row.neuropil_count),
        )

    print(f"Graph nodes: {graph.number_of_nodes():,}")
    print(f"Graph edges: {graph.number_of_edges():,}")

    return graph


def calculate_neuron_metrics(graph):
    """Calculate degree and synaptic strength for every neuron."""

    print("\nCalculating neuron metrics...")

    rows = []

    for neuron_id, attributes in graph.nodes(data=True):
        incoming_edges = graph.in_edges(neuron_id, data=True)
        outgoing_edges = graph.out_edges(neuron_id, data=True)

        incoming_synapses = sum(
            edge_data["synapses"]
            for _, _, edge_data in incoming_edges
        )

        outgoing_synapses = sum(
            edge_data["synapses"]
            for _, _, edge_data in outgoing_edges
        )

        rows.append({
            "neuron_id": neuron_id,
            "population": attributes["population"],
            "in_degree": graph.in_degree(neuron_id),
            "out_degree": graph.out_degree(neuron_id),
            "total_degree": graph.degree(neuron_id),
            "incoming_synapses": incoming_synapses,
            "outgoing_synapses": outgoing_synapses,
            "total_synapses": incoming_synapses + outgoing_synapses,
        })

    result = pd.DataFrame(rows)

    return result.sort_values(
        ["total_degree", "total_synapses"],
        ascending=False,
    )


def calculate_population_metrics(neuron_metrics):
    """Summarise connectivity distributions by neuron population."""

    print("\nCalculating population metrics...")

    metrics = [
        "in_degree",
        "out_degree",
        "total_degree",
        "incoming_synapses",
        "outgoing_synapses",
        "total_synapses",
    ]

    summary = (
        neuron_metrics.groupby("population")[metrics]
        .agg(["count", "mean", "median", "max", "std"])
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()
    summary = summary.rename(
        columns={"in_degree_count": "neuron_count"}
    )

    return summary


def calculate_hubs(neuron_metrics):
    """Identify high-connectivity neurons using several hub definitions."""

    print("\nIdentifying hub neurons...")

    hub_tables = []

    hub_definitions = {
        "highest_in_degree": "in_degree",
        "highest_out_degree": "out_degree",
        "highest_total_degree": "total_degree",
        "highest_synaptic_strength": "total_synapses",
    }

    for hub_type, metric in hub_definitions.items():
        top = neuron_metrics.nlargest(TOP_N_HUBS, metric).copy()

        top.insert(0, "hub_type", hub_type)
        top.insert(1, "rank", range(1, len(top) + 1))

        hub_tables.append(top)

    return pd.concat(hub_tables, ignore_index=True)


def calculate_neuropil_summary(df):
    """Compare connectivity and population pairs across neuropils."""

    print("\nCalculating neuropil comparisons...")

    summary = (
        df.groupby("neuropil")
        .agg(
            records=("records", "sum"),
            synapses=("synapses", "sum"),
            neuron_edges=("pre_pt_root_id", "size"),
            presynaptic_neurons=("pre_pt_root_id", "nunique"),
            postsynaptic_neurons=("post_pt_root_id", "nunique"),
        )
        .reset_index()
        .sort_values("synapses", ascending=False)
    )

    return summary


def calculate_population_pairs(df):
    """Summarise directed population-to-population connections."""

    return (
        df.groupby(
            ["neuropil", "pre_population", "post_population"],
            as_index=False,
        )
        .agg(
            neuron_edges=("synapses", "size"),
            records=("records", "sum"),
            synapses=("synapses", "sum"),
            presynaptic_neurons=("pre_pt_root_id", "nunique"),
            postsynaptic_neurons=("post_pt_root_id", "nunique"),
        )
        .sort_values("synapses", ascending=False)
    )


def calculate_components(graph):
    """Calculate weakly and strongly connected components."""

    print("\nAnalysing connected components...")

    weak_components = list(nx.weakly_connected_components(graph))
    strong_components = list(nx.strongly_connected_components(graph))

    weak_sizes = sorted(
        [len(component) for component in weak_components],
        reverse=True,
    )

    strong_sizes = sorted(
        [len(component) for component in strong_components],
        reverse=True,
    )

    return {
        "weak_component_count": len(weak_components),
        "largest_weak_component": weak_sizes[0] if weak_sizes else 0,
        "strong_component_count": len(strong_components),
        "largest_strong_component": strong_sizes[0] if strong_sizes else 0,
        "weak_component_sizes": weak_sizes[:10],
        "strong_component_sizes": strong_sizes[:10],
    }


def calculate_edge_statistics(df):
    """Calculate basic synapse-count distribution statistics."""

    values = df["synapses"].to_numpy(dtype=np.float64)

    return {
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def write_report(
    df,
    graph,
    neuron_metrics,
    population_metrics,
    hubs,
    neuropil_summary,
    population_pairs,
    components,
    edge_stats,
):
    """Write a human-readable topology report."""

    lines = []

    def add(value=""):
        lines.append(str(value))

    add("=" * 65)
    add("FLYCIPHER - MUSHROOM BODY TOPOLOGY REPORT")
    add("=" * 65)

    add("\nGLOBAL GRAPH")
    add("-" * 65)
    add(f"Input edge rows: {len(df):,}")
    add(f"Unique neurons: {graph.number_of_nodes():,}")
    add(f"Directed neuron-to-neuron edges: {graph.number_of_edges():,}")
    add(f"Total synapses: {int(df['synapses'].sum()):,}")
    add(f"Neuropils: {df['neuropil'].nunique():,}")

    add("\nEDGE SYNAPSE-COUNT DISTRIBUTION")
    add("-" * 65)

    for key, value in edge_stats.items():
        add(f"{key}: {value:,.2f}")

    add("\nCONNECTED COMPONENTS")
    add("-" * 65)
    add(f"Weak components: {components['weak_component_count']:,}")
    add(f"Largest weak component: {components['largest_weak_component']:,}")
    add(f"Strong components: {components['strong_component_count']:,}")
    add(f"Largest strong component: {components['largest_strong_component']:,}")
    add(f"Largest weak component sizes: {components['weak_component_sizes']}")
    add(f"Largest strong component sizes: {components['strong_component_sizes']}")

    add("\nPOPULATION METRICS")
    add("-" * 65)
    add(population_metrics.to_string(index=False))

    add("\nNEUROPIL SUMMARY")
    add("-" * 65)
    add(neuropil_summary.to_string(index=False))

    add("\nTOP 20 NEURONS BY TOTAL DEGREE")
    add("-" * 65)
    add(
        neuron_metrics.nlargest(20, "total_degree")[
            [
                "neuron_id",
                "population",
                "in_degree",
                "out_degree",
                "total_degree",
                "total_synapses",
            ]
        ].to_string(index=False)
    )

    add("\nTOP 20 POPULATION CONNECTIONS")
    add("-" * 65)
    add(population_pairs.head(20).to_string(index=False))

    add("\nIMPORTANT INTERPRETATION")
    add("-" * 65)
    add(
        "This graph represents structural connectivity, not neural activity "
        "or measured synaptic plasticity."
    )
    add(
        "Synapse counts are anatomical connection measurements and should "
        "not automatically be interpreted as biological learning weights."
    )
    add(
        "Connected-component results describe graph reachability, not "
        "functional communication or information flow in an active brain."
    )

    OUTPUT_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = load_edges()
    population_map = build_population_map(df)

    graph = build_global_graph(df, population_map)

    neuron_metrics = calculate_neuron_metrics(graph)
    population_metrics = calculate_population_metrics(neuron_metrics)
    hubs = calculate_hubs(neuron_metrics)

    neuropil_summary = calculate_neuropil_summary(df)
    population_pairs = calculate_population_pairs(df)

    components = calculate_components(graph)
    edge_stats = calculate_edge_statistics(df)

    # Save analysis outputs.
    neuron_metrics.to_csv(OUTPUT_NEURON_METRICS, index=False)
    population_metrics.to_csv(OUTPUT_POPULATION_METRICS, index=False)
    hubs.to_csv(OUTPUT_HUBS, index=False)

    neuropil_summary.to_csv(
        DATA_DIR / "mb_neuropil_metrics.csv",
        index=False,
    )

    population_pairs.to_csv(
        DATA_DIR / "mb_population_pair_metrics.csv",
        index=False,
    )

    write_report(
        df,
        graph,
        neuron_metrics,
        population_metrics,
        hubs,
        neuropil_summary,
        population_pairs,
        components,
        edge_stats,
    )

    # Print final summary.
    print("\n" + "=" * 60)
    print("FLYCIPHER TOPOLOGY ANALYSIS COMPLETE")
    print("=" * 60)

    print(f"Neurons: {graph.number_of_nodes():,}")
    print(f"Directed edges: {graph.number_of_edges():,}")
    print(f"Synapses: {int(df['synapses'].sum()):,}")

    print("\nPOPULATION METRICS")
    print(population_metrics.to_string(index=False))

    print("\nTOP 10 HUB NEURONS")
    print(
        neuron_metrics.nlargest(10, "total_degree")[
            [
                "neuron_id",
                "population",
                "in_degree",
                "out_degree",
                "total_degree",
                "total_synapses",
            ]
        ].to_string(index=False)
    )

    print("\nCONNECTED COMPONENTS")
    print(f"Weak components: {components['weak_component_count']}")
    print(f"Largest weak component: {components['largest_weak_component']}")
    print(f"Strong components: {components['strong_component_count']}")
    print(f"Largest strong component: {components['largest_strong_component']}")

    print("\nSAVED FILES")
    print(OUTPUT_NEURON_METRICS)
    print(OUTPUT_POPULATION_METRICS)
    print(OUTPUT_HUBS)
    print(DATA_DIR / "mb_neuropil_metrics.csv")
    print(DATA_DIR / "mb_population_pair_metrics.csv")
    print(OUTPUT_REPORT)


if __name__ == "__main__":
    main()
