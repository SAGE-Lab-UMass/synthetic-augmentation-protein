#!/usr/bin/env python3
"""Build LLR-based retention pools for the ProteinGym similarity100 panel,
mirroring generate_proteingym_llr_retention_datasets.py's D1 logic exactly
(same three rules), pointed at this panel's own freshly-scored LLR pool
(datasets/proteingym_mtb_similarity100_within5_llr, scored by
score_proteingym_sim100_with_llr.py directly on this panel's own single_mut
candidates -- NOT the differently-generated D1-wide LLR pool).

mut1_llr_top50: highest-llr_mean 50% of augmented candidates per protein.
mut1_llr0: llr_mean >= 0 (natural dimensionless threshold).
mut1_llr_random50: matched-count random control at the llr_top50 count.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_llr"


def build_top50(df: pd.DataFrame) -> pd.DataFrame:
    df_wt = df[df["aug_mutations"] == 0].copy()
    df_aug = df[df["aug_mutations"] > 0].dropna(subset=["llr_mean"]).copy()
    n_keep = max(int(len(df_aug) * 0.5), 1) if len(df_aug) else 0
    df_keep = df_aug.nlargest(n_keep, "llr_mean")
    return pd.concat([df_wt, df_keep], ignore_index=True)


def build_llr0(df: pd.DataFrame) -> pd.DataFrame:
    df_wt = df[df["aug_mutations"] == 0].copy()
    df_aug = df[df["aug_mutations"] > 0].dropna(subset=["llr_mean"]).copy()
    df_keep = df_aug[df_aug["llr_mean"] >= 0.0]
    return pd.concat([df_wt, df_keep], ignore_index=True)


def build_random_matched(df: pd.DataFrame, n_keep: int, seed: int) -> pd.DataFrame:
    df_wt = df[df["aug_mutations"] == 0].copy()
    df_aug = df[df["aug_mutations"] > 0].dropna(subset=["llr_mean"]).copy()
    n_keep = min(n_keep, len(df_aug))
    df_keep = df_aug.sample(n=n_keep, random_state=seed) if n_keep > 0 else df_aug.iloc[0:0]
    return pd.concat([df_wt, df_keep], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--top50-out", type=Path, default=REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_llr_top50")
    parser.add_argument("--llr0-out", type=Path, default=REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_llr0")
    parser.add_argument("--random50-out", type=Path, default=REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_llr_random50")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for d in [args.top50_out, args.llr0_out, args.random50_out]:
        d.mkdir(parents=True, exist_ok=True)

    protein_ids = sorted(p.stem.replace("_augmented", "") for p in args.input_dir.glob("*_augmented.csv"))
    totals = {"top50": 0, "llr0": 0, "random50": 0}

    for protein_id in protein_ids:
        df = pd.read_csv(args.input_dir / f"{protein_id}_augmented.csv")

        top50 = build_top50(df)
        top50.to_csv(args.top50_out / f"{protein_id}_augmented.csv", index=False)
        n_top50_aug = int((top50["aug_mutations"] > 0).sum())
        totals["top50"] += n_top50_aug

        llr0 = build_llr0(df)
        llr0.to_csv(args.llr0_out / f"{protein_id}_augmented.csv", index=False)
        totals["llr0"] += int((llr0["aug_mutations"] > 0).sum())

        random50 = build_random_matched(df, n_keep=n_top50_aug, seed=args.seed)
        random50.to_csv(args.random50_out / f"{protein_id}_augmented.csv", index=False)
        totals["random50"] += int((random50["aug_mutations"] > 0).sum())

    print(f"[INFO] Proteins processed: {len(protein_ids)}")
    print(f"[INFO] Total retained augmented rows: top50={totals['top50']} llr0={totals['llr0']} random50={totals['random50']}")
    print(f"[INFO] Wrote {args.top50_out}, {args.llr0_out}, {args.random50_out}")


if __name__ == "__main__":
    main()
