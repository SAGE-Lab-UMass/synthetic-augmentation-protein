#!/usr/bin/env python3
"""Reconstruct the paper's deduplicated BigTB cohort from the raw isolate-level merge.

Implements Methods 2.1 exactly:
  "Within each drug task, we deduplicate rows by joint protein-sequence input
  with majority-label resolution for conflicts and remove rows with more than
  10% non-standard tokens (X or gap symbols)."

Input:
    datasets/original_filtered/{drug}.csv   (raw isolate-level merge, one row
    per isolate, NOT deduplicated -- this is what build_legacy_bigtb_datasets.py
    produces from the legacy per-gene source files)

Output:
    datasets/original_dedup/{drug}.csv      (one row per unique joint sequence,
    majority-label resolved, >10% non-standard-token rows removed, fresh 5-fold
    StratifiedKFold split assigned)

Validation:
    Prints per-drug and total row counts at each stage so they can be checked
    against the paper's Table 1 (n=1409/354/679/47/189/471/661/529, summing to
    4339) and the stated "4,378 raw task rows" pre-token-filter total.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = REPO_ROOT / "datasets" / "original_filtered"
OUTPUT_DIR = REPO_ROOT / "datasets" / "original_dedup"

NON_STANDARD_CHARS = {"X", "-"}
NON_STANDARD_FRACTION_LIMIT = 0.10
SEED = 42

# Paper Table 1, for validation only.
TABLE1_N = {
    "ethambutol": 1409,
    "ethionamide": 354,
    "isoniazid": 679,
    "levofloxacin": 47,
    "moxifloxacin": 189,
    "pyrazinamide": 471,
    "rifampicin": 661,
    "streptomycin": 529,
}

DRUGS = list(TABLE1_N.keys())


def joint_sequence(row: pd.Series, seq_cols: list[str]) -> str:
    return "||".join(str(row[c]) if pd.notna(row[c]) else "" for c in seq_cols)


def non_standard_fraction(seq: str) -> float:
    total = len(seq.replace("||", ""))
    if total == 0:
        return 0.0
    bad = sum(1 for ch in seq if ch in NON_STANDARD_CHARS)
    return bad / total


def dedup_drug(drug: str) -> dict:
    df = pd.read_csv(INPUT_DIR / f"{drug}.csv")
    seq_cols = [c for c in df.columns if c.startswith("seq_")]

    df["__joint_seq"] = df.apply(lambda r: joint_sequence(r, seq_cols), axis=1)

    n_raw = len(df)
    n_unique_isolates = df["Filename"].nunique()

    grouped = df.groupby("__joint_seq")
    n_groups = grouped.ngroups

    ties = 0
    records = []
    for joint_seq, g in grouped:
        counts = g["Phenotype"].value_counts()
        if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
            ties += 1
        majority_label = int(counts.idxmax())
        rep = g.iloc[0]
        rec = {"Filename": rep["Filename"], "Phenotype": majority_label}
        for c in seq_cols:
            rec[c] = rep[c]
        records.append(rec)

    dedup_df = pd.DataFrame(records)
    n_post_dedup = len(dedup_df)

    dedup_df["__ns_frac"] = dedup_df.apply(
        lambda r: non_standard_fraction(joint_sequence(r, seq_cols)), axis=1
    )
    keep_mask = dedup_df["__ns_frac"] <= NON_STANDARD_FRACTION_LIMIT
    n_removed_token = int((~keep_mask).sum())
    final_df = dedup_df.loc[keep_mask].drop(columns=["__ns_frac"]).reset_index(drop=True)

    y = final_df["Phenotype"].astype(int).to_numpy()
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold = pd.Series(index=final_df.index, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(splitter.split(final_df, y)):
        fold.iloc[val_idx] = fold_idx
    final_df["is_val"] = fold.astype(int)
    final_df["aug_mutations"] = 0

    cols = ["Filename", "Phenotype", "is_val", "aug_mutations"] + seq_cols
    final_df = final_df.loc[:, cols]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_DIR / f"{drug}.csv", index=False)

    n_final = len(final_df)
    n_r = int((final_df["Phenotype"] > 0.5).sum())
    n_s = int((final_df["Phenotype"] <= 0.5).sum())

    return {
        "drug": drug,
        "n_raw_isolates": n_raw,
        "n_unique_isolates": n_unique_isolates,
        "n_post_dedup": n_post_dedup,
        "ties_in_majority_vote": ties,
        "n_removed_nonstandard_token": n_removed_token,
        "n_final": n_final,
        "resistant": n_r,
        "susceptible": n_s,
        "table1_n": TABLE1_N[drug],
        "matches_table1": n_final == TABLE1_N[drug],
    }


def main() -> None:
    results = [dedup_drug(drug) for drug in DRUGS]
    summary = pd.DataFrame(results)
    pd.set_option("display.width", 160)
    print(summary.to_string(index=False))

    total_post_dedup = summary["n_post_dedup"].sum()
    total_final = summary["n_final"].sum()
    total_removed_token = summary["n_removed_nonstandard_token"].sum()
    print()
    print(f"TOTAL post-dedup (pre-token-filter) across 8 drugs: {total_post_dedup}  (paper states 4378)")
    print(f"TOTAL removed for >10% non-standard tokens:         {total_removed_token}  (paper states 39)")
    print(f"TOTAL final:                                        {total_final}  (paper states 4339)")
    print(f"All drugs match Table 1 exactly: {bool(summary['matches_table1'].all())}")


if __name__ == "__main__":
    main()
