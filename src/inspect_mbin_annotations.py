
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ANNOTATION_FILE = ROOT / "annotations" / "neuron_annotations.tsv"

MBIN_IDS = {
    "720575940613583001",
    "720575940620975696",
    "720575940624547622",
    "720575940625934094",
}


def main():
    print("Loading FlyWire neuron annotations...")

    annotations = pd.read_csv(
        ANNOTATION_FILE,
        sep="\t",
        dtype=str,
        low_memory=False,
    )

    print(f"Annotation rows: {len(annotations):,}")
    print(f"Annotation columns: {len(annotations.columns)}")

    # Find which annotation column contains the neuron root IDs.
    matching_columns = []

    for column in annotations.columns:
        values = set(annotations[column].dropna().astype(str))
        overlap = values.intersection(MBIN_IDS)

        if overlap:
            matching_columns.append((column, overlap))

    if not matching_columns:
        print("\nCould not automatically identify the root ID column.")
        print("Available columns:")
        print(list(annotations.columns))
        return

    for id_column, matched_ids in matching_columns:
        print(f"\nMatching ID column: {id_column}")
        print(f"Matched neurons: {len(matched_ids)}")

        selected = annotations[
            annotations[id_column].astype(str).isin(MBIN_IDS)
        ].copy()

        print("\nFULL ANNOTATION RECORDS")
        print("=" * 75)
        print(selected.to_string(index=False))

        output = ROOT / "data" / "mushroom_body" / "mbin_annotations.csv"
        selected.to_csv(output, index=False)

        print("\nSaved:", output)


if __name__ == "__main__":
    main()
