#!/usr/bin/env python3
"""Build D1: every ProteinGym clinical protein for which task-local 5-fold
stratified CV is even possible, task-local from the start.

There is no chosen eligibility panel here (no "269" or "532" cutoff) -- the only inclusion rule is the mechanical minimum StratifiedKFold
needs to run at n_splits=5: at least 5 examples of each class. Proteins are
selected purely by data availability (no MTB-similarity narrowing), and each
protein's own within-protein stratified 5-fold split is assigned directly here --
there is no separate pooled-fold stage to undo later.

Source: proteingym_clinical_variants.csv (protein_id, mutant, sequence, label),
already adapted from the raw ProteinGym clinical substitutions release.

Inclusion rule: n_positive >= n_splits, n_negative >= n_splits (5 and 5 by default).

Output, one file per included protein (MTB-pipeline schema):
    datasets/proteingym_clinical_all_original/{protein_id}.csv
        columns: Filename, Phenotype, is_val, seq_1, protein_id, aug_mutations
    datasets/proteingym_clinical_all_manifest.csv
        columns: protein_id, n_total, n_positive, n_negative, fold_0_pos, fold_0_neg, ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path(
    "/project/pi_annagreen_umass_edu/mahbuba/all_projects/homolog_augmentation/"
    "protein_augment/data/proteingym_clinical/proteingym_clinical_variants.csv"
)

def make_min_fold_rule(n_splits: int) -> dict:
    """The only defensible inclusion rule: what StratifiedKFold mechanically needs."""
    return {"min_total": 2 * n_splits, "min_pos": n_splits, "min_neg": n_splits}


def compute_protein_stats(df: pd.DataFrame) -> pd.DataFrame:
    stats = (
        df.groupby("protein_id")
        .agg(n_total=("label", "size"), n_positive=("label", "sum"))
        .reset_index()
    )
    stats["n_negative"] = stats["n_total"] - stats["n_positive"]
    return stats


def select_eligible_proteins(stats: pd.DataFrame, rule: dict) -> set[str]:
    eligible = stats[
        (stats["n_total"] >= rule["min_total"])
        & (stats["n_positive"] >= rule["min_pos"])
        & (stats["n_negative"] >= rule["min_neg"])
    ]
    return set(eligible["protein_id"].astype(str))


def assign_within_protein_folds(protein_df: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame:
    work = protein_df.copy().reset_index(drop=True)
    labels = work["Phenotype"].astype(int).to_numpy()
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = [-1] * len(work)
    for fold, (_, test_idx) in enumerate(splitter.split(work.index.to_numpy(), labels)):
        for idx in test_idx:
            fold_ids[idx] = fold
    work["is_val"] = fold_ids
    return work


def build_panel(
    source_df: pd.DataFrame,
    stats: pd.DataFrame,
    panel_name: str,
    rule: dict,
    out_root: Path,
    n_splits: int,
    seed: int,
    overwrite: bool,
) -> None:
    eligible_ids = select_eligible_proteins(stats, rule)
    if not eligible_ids:
        raise ValueError(f"No proteins satisfy the {panel_name} rule {rule}.")

    out_dir = out_root / f"proteingym_clinical_{panel_name}_original"
    manifest_csv = out_root / f"proteingym_clinical_{panel_name}_manifest.csv"
    if not overwrite and out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} already has files. Use --overwrite to replace them.")
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for protein_id in sorted(eligible_ids):
        rows = source_df[source_df["protein_id"] == protein_id]
        protein_df = pd.DataFrame(
            {
                "Filename": rows["variant_id"].astype(str).to_numpy(),
                "Phenotype": rows["label"].astype(int).to_numpy(),
                "seq_1": rows["sequence"].astype(str).to_numpy(),
                "protein_id": protein_id,
                "aug_mutations": 0,
            }
        )
        folded = assign_within_protein_folds(protein_df, n_splits=n_splits, seed=seed)
        folded.to_csv(out_dir / f"{protein_id}.csv", index=False)

        fold_counts = folded.groupby(["is_val", "Phenotype"]).size().unstack(fill_value=0)
        summary = {
            "protein_id": protein_id,
            "n_total": len(folded),
            "n_positive": int(folded["Phenotype"].sum()),
            "n_negative": int(len(folded) - folded["Phenotype"].sum()),
        }
        for fold in range(n_splits):
            summary[f"fold_{fold}_neg"] = int(fold_counts.loc[fold, 0]) if fold in fold_counts.index and 0 in fold_counts.columns else 0
            summary[f"fold_{fold}_pos"] = int(fold_counts.loc[fold, 1]) if fold in fold_counts.index and 1 in fold_counts.columns else 0
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries).sort_values("protein_id")
    summary_df.to_csv(manifest_csv, index=False)

    print(f"[{panel_name}] proteins: {len(summaries)}")
    print(f"[{panel_name}] total rows: {summary_df['n_total'].sum()}")
    print(f"[{panel_name}] wrote: {out_dir}")
    print(f"[{panel_name}] manifest: {manifest_csv}")


def run(args: argparse.Namespace) -> None:
    source_df = pd.read_csv(args.source)
    required = {"protein_id", "variant_id", "sequence", "label"}
    missing = required - set(source_df.columns)
    if missing:
        raise ValueError(f"Source CSV missing columns: {sorted(missing)}")

    stats = compute_protein_stats(source_df)
    print(f"[INFO] Source rows: {len(source_df)}  Proteins: {stats['protein_id'].nunique()}")

    rule = make_min_fold_rule(args.n_splits)
    print(f"[INFO] Inclusion rule (mechanical minimum for {args.n_splits}-fold CV): {rule}")
    build_panel(
        source_df=source_df,
        stats=stats,
        panel_name="all",
        rule=rule,
        out_root=Path(args.out_root),
        n_splits=args.n_splits,
        seed=args.seed,
        overwrite=args.overwrite,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--out-root", type=Path, default=REPO_ROOT / "datasets")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
