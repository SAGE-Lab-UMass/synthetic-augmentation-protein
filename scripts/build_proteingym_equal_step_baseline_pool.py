#!/usr/bin/env python3
"""Equal-step baseline control for D1 (per-protein), mirroring
build_equal_step_baseline_pool.py's BigTB logic: literal duplicates of each
protein's own original rows (aug_mutations=1, zero actual mutation), giving
baseline the same per-epoch pretrain volume as the real augmented arms without
any synthetic content -- isolates step-count parity from augmentation content.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_equal_step"


def build_one(protein_id: str, input_dir: Path, output_dir: Path) -> None:
    orig_df = pd.read_csv(input_dir / f"{protein_id}.csv")

    wt_rows = orig_df.copy()
    wt_rows["aug_mutations"] = 0

    dup_rows = orig_df.copy()
    dup_rows["aug_mutations"] = 1
    # Filename intentionally NOT suffixed: matches the convention every real
    # augmented pool uses (candidates share their parent's exact Filename),
    # which nested-validation's group-based train/inner-val filter relies on
    # to match augmented rows back to their parent's outer-training group.

    combined = pd.concat([wt_rows, dup_rows], ignore_index=True)
    combined.to_csv(output_dir / f"{protein_id}_augmented.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    protein_ids = sorted(p.stem for p in args.input_dir.glob("*.csv"))
    for protein_id in protein_ids:
        build_one(protein_id, args.input_dir, args.output_dir)
    print(f"[INFO] Wrote equal-step control pools for {len(protein_ids)} proteins to {args.output_dir}")


if __name__ == "__main__":
    main()
