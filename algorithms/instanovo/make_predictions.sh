#!/bin/bash

# Get dataset property tags
DSET_TAGS=$(python /algo/base/dataset_tags_parser.py --dataset "$@")
# Parse tags and set individual environment variables for each of them
# (variable names are identical to tag names
#  -- check DatasetTag values in dataset_config.py)
while IFS='=' read -r key value; do
    echo "exporting: $key = $value"
    export "$key"="$value"
done <<< "$DSET_TAGS"

# Run de novo algorithm on the input data.
# The three InstaNovo 1.3.0 seeds predict as an ensemble with knapsack beam search (10 beams),
# and InstaNovo+ refines the predictions. Everything else keeps the 1.3.0 defaults.
CKPT_DIR=/algo/checkpoints
instanovo predict --data-path="$1/*.mgf" --output-path=/algo/denovo_outputs.csv --denovo \
    --instanovo-model="$CKPT_DIR/instanovo-v1.3.0-seed102.ckpt" \
    --instanovo-model="$CKPT_DIR/instanovo-v1.3.0-seed101.ckpt" \
    --instanovo-model="$CKPT_DIR/instanovo-v1.3.0-seed103.ckpt" \
    --with-refinement --instanovo-plus-model="$CKPT_DIR/instanovoplus-v1.3.0-alpha.ckpt" \
    num_beams=10 use_knapsack=true

# Convert predictions to the general output format
python output_mapper.py --output_path=/algo/denovo_outputs.csv
