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

    `token_log_probs` holds the log probability of each token from the N-terminus,
    written as a Python list, e.g. `[-0.1, -0.2]`. A token is a residue with its
    modifications, or a whole N-terminal group such as `[UNIMOD:5][UNIMOD:385]-`,
    which is how the evaluation counts tokens.
    """

    def format_scores(self, token_log_probs):
        """Convert the list of per-token log probabilities to per-token probabilities."""
        log_probs = [float(x) for x in token_log_probs.strip("[]").split(",")]
        return self._format_scores(np.exp(log_probs))

    def format_sequence_and_scores(self, sequence, aa_scores):
        return self.format_sequence(sequence), self.format_scores(aa_scores)


parser = argparse.ArgumentParser()
parser.add_argument(
    "--output_path", required=True, help="The path to the algorithm predictions file."
)
args = parser.parse_args()

# Read predictions from output file
output_data = pd.read_csv(
    args.output_path,
    usecols=["experiment_name", "spectrum_index", "predictions", "log_probs", "token_log_probs"],
    dtype={"experiment_name": "string", "spectrum_index": "Int64"},
    keep_default_na=False,
    na_values=[""],
)

# Spectra without a prediction count as unanswered, leave them out
output_data = output_data[output_data["predictions"].notnull()]

# `spectrum_id` is {filename}:{index}. InstaNovo's own spectrum_id holds the scan number
# when the MGF title has one, so build it from the file name and the 0-based spectrum index.
output_data["spectrum_id"] = (
    output_data["experiment_name"].astype(str) + ":" + output_data["spectrum_index"].astype(str)
)

if output_data[["experiment_name", "spectrum_index"]].isna().any().any():
    raise ValueError("Missing experiment name or spectrum index")
if output_data["spectrum_id"].duplicated().any():
    raise ValueError("Duplicate spectrum_id in InstaNovo output")

output_data["score"] = output_data["log_probs"].apply(np.exp)
output_data = output_data.rename(columns={"predictions": "sequence", "token_log_probs": "aa_scores"})

# Select only the necessary columns
output_data = output_data[["sequence", "score", "aa_scores", "spectrum_id"]]

# Transform data to the common output format
output_mapper = OutputMapper()
if not output_data.empty:
    output_data = output_mapper.format_output(output_data)

# Save processed predictions to outputs.csv
# (the expected name for the algorithm output file)
output_data.to_csv("outputs.csv", index=False)
