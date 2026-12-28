import argparse
import json
from pathlib import Path
from statistics import mean

import pandas as pd
from alphanovo.peptides import format_sequence_with_mods
from alphanovo.tokenizers import Alphabet
from base import OutputMapperBase


class OutputMapper(OutputMapperBase):
    def __init__(self):
        self.alphabet = Alphabet()
        self.n_term_tokens = set(self.alphabet.possible_n_term_mod_tokens.tolist())
        self.c_term_tokens = set(self.alphabet.possible_c_term_mod_tokens.tolist())

    def format_sequence_and_scores(self, sequence, aa_scores):
        tokens = json.loads(sequence)
        try:
            sequence = format_sequence_with_mods(*self.alphabet.tokens_to_mod_annotations(tokens))
        except ValueError:
            return "", ""

        n_term, residues, c_term = [], [], []
        for token, score in zip(tokens, json.loads(aa_scores)):
            if token in self.n_term_tokens:
                n_term.append(score)
            elif token in self.c_term_tokens:
                c_term.append(score)
            elif token not in self.alphabet.special_indices:
                residues.append(score)
        scores = ([mean(n_term)] if n_term else []) + residues + ([mean(c_term)] if c_term else [])
        return sequence, self._format_scores(scores)


parser = argparse.ArgumentParser()
parser.add_argument(
    "--output_path", required=True, help="The path to the algorithm predictions file."
)
args = parser.parse_args()

output_data = pd.read_csv(
    args.output_path,
    usecols=["source_file", "spec_idx", "beam_rank", "peptide_prediction", "calibrated_score", "aa_scores"],
)
output_data = output_data[output_data["beam_rank"] == 0]
output_data["spectrum_id"] = (
    output_data["source_file"].map(lambda name: Path(name).stem) + ":" + output_data["spec_idx"].astype(str)
)
output_data = output_data.rename(columns={"peptide_prediction": "sequence", "calibrated_score": "score"})

output_data = OutputMapper().format_output(output_data)
output_data = output_data[output_data["sequence"] != ""]
output_data[["spectrum_id", "sequence", "score", "aa_scores"]].to_csv("outputs.csv", index=False)
