
from pathlib import Path
import numpy as np
import pandas as pd

# Relative paths from the directory where Python is launched
BRAIN_DIRS = [
    Path("brain"),
    Path("."),
]

FILES = [
    "proofread_connections_783.feather",
    "proofread_root_ids_783.npy",
    "per_neuron_neuropil_count_pre_783.feather",
    "per_neuron_neuropil_count_post_783.feather",
]


def find_file(filename):
    for directory in BRAIN_DIRS:
        path = directory / filename
        if path.is_file():
            return path
    return None


def inspect_brain():
    print("=" * 60)
    print("       FLYCIPHER - FLYWIRE BRAIN EXPLORER")
    print("=" * 60)

    print(f"\nWorking directory: {Path.cwd()}")

    for filename in FILES:
        print(f"\nChecking: {filename}")

        path = find_file(filename)

        if path is None:
            print("ERROR: File not found")
            continue

        print(f"Location: {path}")
        print(f"Size: {path.stat().st_size / 1024**2:.2f} MB")

        if path.suffix == ".feather":
            df = pd.read_feather(path)

            print(f"Rows: {len(df):,}")
            print(f"Columns: {list(df.columns)}")
            print("\nSample records:")
            print(df.head(3).to_string(index=False))

        elif path.suffix == ".npy":
            data = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False
            )

            print(f"Shape: {data.shape}")
            print(f"Data type: {data.dtype}")
            print(f"Number of neuron IDs: {len(data):,}")

    print("\n" + "=" * 60)
    print("BRAIN INSPECTION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    inspect_brain()
