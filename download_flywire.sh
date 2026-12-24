#!/bin/bash
set -e

BASE="https://zenodo.org/records/10676866/files"
FILES=(
  "flywire_synapses_783.feather"
  "proofread_connections_783.feather"
  "proofread_root_ids_783.npy"
  "per_neuron_neuropil_count_pre_783.feather"
  "per_neuron_neuropil_count_post_783.feather"
)

for FILE in "${FILES[@]}"; do
    echo ""
    echo "Downloading: $FILE"
    curl -fL --retry 5 --retry-delay 3 -C - "$BASE/$FILE?download=1" -o "$FILE"
    echo "Completed: $FILE"
done

echo ""
echo "All five FlyWire datasets downloaded!"
