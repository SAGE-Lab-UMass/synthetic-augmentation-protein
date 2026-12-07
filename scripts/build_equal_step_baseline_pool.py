#!/usr/bin/env python3
"""Equal-step baseline control: fair pretrain-volume parity.

Augmented arms see up to 2x the per-epoch pretrain volume of baseline
(N originals + up to N drawn from the augmented pool), so any observed benefit
could partly reflect more gradient steps/data exposure rather than the
augmented content itself. This builds a "duplicate-original" pool: literal
copies of each drug's own original rows (same sequence, same label, zero
mutations), flagged aug_mutations=1 so it flows through the exact same
--aug-mode offline / OfflineAugDataset sampling path as the real augmented
arms, at the same --aug-multiplier. The per-epoch row *count* matches the
augmented arms exactly; the *content* added is not synthetic at all, just
repetition of real originals -- isolating step-count/data-volume parity from
the augmentation content's own contribution.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "datasets" / "original_filtered"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "augmented_1_equal_step"

DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]


def build_one(drug: str, input_dir: Path, output_dir: Path) -> dict:
    orig_path = input_dir / f"{drug}.csv"
    orig_df = pd.read_csv(orig_path)

    seq_cols = [c for c in orig_df.columns if c.startswith("seq_")]

    wt_rows = orig_df.copy()
    wt_rows["aug_mutations"] = 0  # kept as the WT/original half of the pool

    dup_rows = orig_df.copy()
    dup_rows["aug_mutations"] = 1  # duplicate-original "augmented" row: same sequence, no mutation
    # Filename intentionally NOT suffixed: matches the convention every real
    # augmented pool uses (candidates share their parent's exact Filename),
    # which nested-validation's group-based train/inner-val filter relies on
    # to match augmented rows back to their parent's outer-training group.

    combined = pd.concat([wt_rows, dup_rows], ignore_index=True)
    out_path = output_dir / f"{drug}_augmented.csv"
    combined.to_csv(out_path, index=False)
    return {"drug": drug, "original_rows": len(orig_df), "duplicate_rows": len(dup_rows), "seq_cols": seq_cols}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = [build_one(drug, args.input_dir, args.output_dir) for drug in DRUGS]
    for row in summary:
        print(f"[{row['drug']}] original={row['original_rows']} duplicate_pool={row['duplicate_rows']}")
    print(f"[INFO] Wrote equal-step control pools to {args.output_dir}")


if __name__ == "__main__":
    main()
