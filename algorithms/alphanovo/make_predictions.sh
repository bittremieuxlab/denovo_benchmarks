#!/bin/bash
set -eu

alphanovo-inference \
    inference.model.checkpoint=alphanovo.ckpt \
    inference.peak_path="$1" \
    inference.output_path=work/predictions \
    inference.precursor_match_mode=ppm \
    inference.mgf_spec_idx_by_position=true \
    compute.devices=1

python output_mapper.py --output_path work/predictions/*_predictions.csv
