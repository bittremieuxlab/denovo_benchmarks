"""
Script to convert predictions from the algorithm output format
to the common output format.
"""
import argparse

import numpy as np
import pandas as pd
from base import OutputMapperBase


class OutputMapper(OutputMapperBase):
    """Output mapper for InstaNovo predictions.

    InstaNovo writes sequences in ProForma with Unimod accessions, with N-terminal
    modifications before a dash, e.g. `[UNIMOD:5][UNIMOD:385]-PEPTIDE`.
    The sequences need no change.

    With refinement, InstaNovo+ writes the final sequence and scores whole sequences only,
    so there are no per-residue scores. `format_output` gives every token the peptide score.
    """


parser = argparse.ArgumentParser()
parser.add_argument(
    "--output_path", required=True, help="The path to the algorithm predictions file."
)
args = parser.parse_args()

# Read predictions from output file
output_data = pd.read_csv(args.output_path, keep_default_na=False, na_values=[""])

# Spectra without a prediction count as unanswered, leave them out
output_data = output_data[output_data["predictions"].notnull()]

# `spectrum_id` is {filename}:{index}. InstaNovo's own spectrum_id holds the scan number
# when the MGF title has one, so build it from the file name and the 0-based spectrum index.
output_data["spectrum_id"] = (
    output_data["experiment_name"].astype(str) + ":" + output_data["spectrum_index"].astype(str)
)

# `log_probs` is the transformer's log probability of the reported (refined) sequence
output_data["score"] = output_data["log_probs"].apply(np.exp)
output_data = output_data.rename(columns={"predictions": "sequence"})

# Select only the necessary columns. Without an `aa_scores` column,
# `format_output` repeats the peptide score once per token.
output_data = output_data[["sequence", "score", "spectrum_id"]]

# Transform data to the common output format
output_mapper = OutputMapper()
output_data = output_mapper.format_output(output_data)

# Save processed predictions to outputs.csv
# (the expected name for the algorithm output file)
output_data.to_csv("outputs.csv", index=False)
