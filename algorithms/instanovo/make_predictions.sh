#!/bin/bash

set -euo pipefail

# Dataset tags are unused. Never reuse a previous run's CSV in the overlay.
rm -f -- /algo/denovo_outputs.csv /algo/outputs.csv

# Run de novo algorithm on the input data.
# The three InstaNovo 1.3.0 seeds predict as an ensemble with knapsack beam search (10 beams).
# Keep the winning prediction and its scores. The mapper discards all other beams.
CKPT_DIR=/algo/checkpoints
instanovo predict --data-path="$1/*.mgf" --output-path=/algo/denovo_outputs.csv --denovo \
    --instanovo-model="$CKPT_DIR/instanovo-v1.3.0-seed102.ckpt" \
    --instanovo-model="$CKPT_DIR/instanovo-v1.3.0-seed101.ckpt" \
    --instanovo-model="$CKPT_DIR/instanovo-v1.3.0-seed103.ckpt" \
    num_beams=10 use_knapsack=true save_all_predictions=false
if [[ ! -s /algo/denovo_outputs.csv ]]; then
    echo "InstaNovo did not produce a prediction CSV. Check input and charge filters." >&2
    exit 1
fi

# Convert predictions to the general output format
python output_mapper.py --output_path=/algo/denovo_outputs.csv
