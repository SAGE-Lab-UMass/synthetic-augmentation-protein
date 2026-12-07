#!/usr/bin/env python3
"""Convert our verified original_filtered/{drug}.csv (matching paper Table 1)
into the legacy per-gene schema protein_augment/evo_aug/bigtb_legacy_source.py
expects: {gene}_{DRUG}_combined_sequence_data.csv with Filename/Phenotype/
Protein_Sequence columns.

This isolates the data-correctness question: same downstream pipeline, same
legacy 80/20 split logic, only the labeled BigTB data source changes from the
(now-empty/untraceable) Data-Curation-for-MTB source to our verified data.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = REPO_ROOT / "datasets" / "original_filtered"
OUTPUT_DIR = REPO_ROOT / "datasets" / "legacy_schema_verified"

GENE_COL_TO_NAME = {
    "seq_rpoB": "rpoB", "seq_pncA": "pncA", "seq_tlyA": "tlyA", "seq_eis": "eis",
    "seq_rpsL": "rpsL", "seq_gid": "gid",
    "seq_katG": "katG", "seq_inhA": "inhA",
    "seq_ethA": "ethA", "seq_ethR": "ethR",
    "seq_embC": "embC", "seq_embA": "embA", "seq_embB": "embB",
    "seq_gyrA": "gyrA", "seq_gyrB": "gyrB",
}

DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for drug in DRUGS:
        df = pd.read_csv(INPUT_DIR / f"{drug}.csv")
        seq_cols = [c for c in df.columns if c.startswith("seq_")]
        for col in seq_cols:
            gene = GENE_COL_TO_NAME.get(col, col.replace("seq_", ""))
            out = pd.DataFrame({
                "Filename": df["Filename"].astype(str),
                "Phenotype": df["Phenotype"].map({1: "R", 0: "S"}),
                "Protein_Sequence": df[col],
            })
            out_path = OUTPUT_DIR / f"{gene}_{drug.upper()}_combined_sequence_data.csv"
            out.to_csv(out_path, index=False)
            print(f"[{drug}] {gene}: {len(out)} rows -> {out_path.name}")


if __name__ == "__main__":
    main()
