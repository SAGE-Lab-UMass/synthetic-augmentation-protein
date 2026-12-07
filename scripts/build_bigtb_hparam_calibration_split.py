#!/usr/bin/env python3
"""Build a leakage-safe hyperparameter-calibration substrate for BigTB (path C).

BigTB has no spare data: every row already belongs to exactly one of the 5
reported CV folds (val in one, train in the other four). Carving out a further
slice for calibration would either shrink the reported fold count or risk
reusing rows across tuning and reporting roles. This pools a RANDOM subset of
proteins from proteingym_clinical_all_original (D1's own protein pool, selected
only by the mechanical minimum StratifiedKFold(5) needs -- no MTB-similarity
narrowing) into one calibration-only dataset with a single fresh stratified
train/val split.

This deliberately does NOT reuse similarity100_within5: that dataset was built
by narrowing ProteinGym proteins via MMseqs similarity to BigTB's own drug
targets, so using it as a "generic" calibration substrate would mean the
calibration data was selected specifically to resemble the target task --
tuning in disguise, not disinterested calibration. A calibration source must be
selected by a criterion independent of the task it will be applied to; the
clinical_all pool satisfies that (same "no cherry-picking" logic as the rest of
D1), similarity100 does not.

The proteins drawn for calibration here are excluded from D1's own reported
evaluation set (a separate step subtracts them from proteingym_clinical_all
before D1's augmentation/scoring pipeline runs), so there is no overlap between
what's used to pick BigTB's frozen hyperparameters and what D1 later reports.

Only original (non-augmented) rows are pooled: the hyperparameters being tuned
(LR, weight decay, batch size, architecture capacity, epoch count) are
optimization/capacity choices, not augmentation-policy parameters, so a plain
baseline-style calibration task is sufficient and keeps this step decoupled
from any augmentation arm.
"""

from __future__ import annotations

import argparse
import glob
import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
DEFAULT_OUT_DIR = REPO_ROOT / "datasets" / "bigtb_hparam_calibration"
DEFAULT_RESERVE_LIST = REPO_ROOT / "datasets" / "proteingym_clinical_calibration_reserve.csv"


def run(source_dir: Path, out_dir: Path, reserve_list_path: Path, num_proteins: int, val_fraction: float, seed: int) -> None:
    all_files = sorted(source_dir.glob("*.csv"))
    rng = random.Random(seed)
    reserved = rng.sample(all_files, num_proteins)
    reserved_ids = sorted(p.stem for p in reserved)

    reserve_list_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"protein_id": reserved_ids}).to_csv(reserve_list_path, index=False)
    print(f"[INFO] Reserved {len(reserved_ids)} proteins for calibration (excluded from D1's reported set).")
    print(f"[INFO] Reserve list: {reserve_list_path}")

    frames = []
    for path in reserved:
        df = pd.read_csv(path)
        frames.append(df[["Filename", "Phenotype", "seq_1"]].copy())
    pooled = pd.concat(frames, ignore_index=True)
    pooled["aug_mutations"] = 0

    train_idx, val_idx = train_test_split(
        pooled.index,
        test_size=val_fraction,
        stratify=pooled["Phenotype"],
        random_state=seed,
    )
    pooled["is_val"] = 0
    pooled.loc[val_idx, "is_val"] = 1

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "calibration.csv"
    pooled.to_csv(out_csv, index=False)

    n_train = int((pooled["is_val"] == 0).sum())
    n_val = int((pooled["is_val"] == 1).sum())
    print(f"[INFO] Pooled rows: {len(pooled)} (from {len(frames)} proteins)")
    print(f"[INFO] Calibration train: {n_train}  Calibration val: {n_val}")
    print(f"[INFO] Wrote {out_csv}")
    print("[INFO] This split is unrelated to BigTB's is_val fold labels; the "
          "source proteins are excluded from D1's reported evaluation set.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--reserve-list", type=Path, default=DEFAULT_RESERVE_LIST)
    p.add_argument("--num-proteins", type=int, default=50)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.source_dir, args.out_dir, args.reserve_list, args.num_proteins, args.val_fraction, args.seed)
