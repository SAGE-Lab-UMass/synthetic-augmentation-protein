#!/usr/bin/env python3
"""Random-retention control for the ProteinGym similarity100 panel,
matched in COUNT to the existing PPPL-based mut1_top50 arm (per protein,
same as generate_random_retention_datasets.py's BigTB logic, adapted since
this panel's base single_mut pool has no PPPL/norm_score columns to rank
by -- only mut1_top50's own already-filtered output does).

For each protein: n_keep = however many augmented rows mut1_top50 kept for
that protein; sample n_keep rows uniformly at random from the FULL
single_mut pool (not from mut1_top50's own rows, to give an independent
random draw from the same base candidates, seed=42 matching every other
random-control arm in this investigation).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SINGLE_MUT_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_augmented"
DEFAULT_TOP50_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_augmented_top50"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_random50"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-mut-dir", type=Path, default=DEFAULT_SINGLE_MUT_DIR)
    parser.add_argument("--top50-dir", type=Path, default=DEFAULT_TOP50_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    protein_ids = sorted(p.stem.replace("_augmented", "") for p in args.single_mut_dir.glob("*_augmented.csv"))

    total_kept = 0
    for protein_id in protein_ids:
        single_mut_df = pd.read_csv(args.single_mut_dir / f"{protein_id}_augmented.csv")
        top50_df = pd.read_csv(args.top50_dir / f"{protein_id}_augmented.csv")

        df_wt = single_mut_df[single_mut_df["aug_mutations"] == 0].copy()
        df_aug = single_mut_df[single_mut_df["aug_mutations"] > 0].copy()
        n_keep = int((top50_df["aug_mutations"] > 0).sum())
        n_keep = min(n_keep, len(df_aug))

        df_aug_keep = df_aug.sample(n=n_keep, random_state=args.seed) if n_keep > 0 else df_aug.iloc[0:0]
        out_df = pd.concat([df_wt, df_aug_keep], ignore_index=True)
        out_df.to_csv(args.output_dir / f"{protein_id}_augmented.csv", index=False)
        total_kept += n_keep

    print(f"[INFO] Proteins processed: {len(protein_ids)}")
    print(f"[INFO] Total random-kept augmented rows: {total_kept}")
    print(f"[INFO] Wrote to {args.output_dir}")


if __name__ == "__main__":
    main()
