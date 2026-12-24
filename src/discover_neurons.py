
from pathlib import Path
import pandas as pd

ANNOTATIONS = Path("/Users/harry/FlyStudy/FlyCipher/brain/annotations/neuron_annotations.tsv")

def main():
    if not ANNOTATIONS.exists():
        raise FileNotFoundError(ANNOTATIONS)

    df = pd.read_csv(ANNOTATIONS, sep="\t", low_memory=False)

    print("\nFLYCIPHER - NEURON DISCOVERY")
    print("=" * 60)

    print("\nDataset shape:", df.shape)
    print("\nAvailable columns:")
    print(df.columns.tolist())

    targets = ["Kenyon", "MBON", "DAN", "MBIN"]

    for target in targets:
        matches = df[
            df.astype(str).apply(
                lambda col: col.str.contains(
                    target, case=False, na=False
                )
            ).any(axis=1)
        ]

        print(f"\n{target}: {len(matches):,} matching records")

        if not matches.empty:
            print(matches.head(5).to_string(index=False))

    print("\nDISCOVERY COMPLETE")

if __name__ == "__main__":
    main()