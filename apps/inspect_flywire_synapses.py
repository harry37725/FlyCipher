
from pathlib import Path
import sys
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parent
FILENAME = "flywire_synapses_783.feather"

if len(sys.argv) > 1:
    path = Path(sys.argv[1]).expanduser()
else:
    matches = list(ROOT.rglob(FILENAME))
    if len(matches) != 1:
        print(f"Found {len(matches)} matching files.")
        for p in matches:
            print(p)
        print("\nRun again with the exact file path:")
        print("python inspect_flywire_synapses.py /path/to/" + FILENAME)
        sys.exit(1)
    path = matches[0]

if not path.is_file():
    sys.exit(f"File not found: {path}")

print("=" * 75)
print("FLYWIRE SYNAPSE DATASET INSPECTION")
print("=" * 75)
print("File:", path)
print("Size (GB):", round(path.stat().st_size / 1e9, 3))

reader = ipc.open_file(path)
schema = reader.schema

print("\nRECORD BATCHES:", reader.num_record_batches)
print("\nSCHEMA:")
print(schema)

print("\nCOLUMN NAMES:")
for name in schema.names:
    print(" -", name)

print("\nCOORDINATE / POSITION CANDIDATES:")
for name in schema.names:
    if any(term in name.lower() for term in
           ("position", "coord", "location", "_x", "_y", "_z")):
        print(" -", name)

print("\nNEURON ID CANDIDATES:")
for name in schema.names:
    if any(term in name.lower() for term in
           ("root_id", "pre_pt", "post_pt", "neuron_id")):
        print(" -", name)

if reader.num_record_batches:
    batch = reader.get_batch(0)
    print("\nFIRST BATCH ROWS:", batch.num_rows)
    print("\nSAMPLE VALUES (first 3 rows):")
    for name in schema.names:
        column = batch.column(schema.get_field_index(name))
        print(f"\n{name}:")
        print(column.slice(0, 3).to_pylist())

print("\nInspection complete. The full dataset was not loaded.")
