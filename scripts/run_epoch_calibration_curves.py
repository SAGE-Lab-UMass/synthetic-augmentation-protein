#!/usr/bin/env python3
"""Per-protein epoch-vs-overfitting calibration curves (path B/C fix).

Runs each of the 50 disjoint calibration-reserve proteins INDIVIDUALLY (not
pooled), baseline/no-augmentation, with a generous epoch cap, so the resulting
pretrain_history.csv shows each protein's own peak epoch as a function of its
own size. This replaces the pooled-substrate calibration, which represented a
~2,617-row task -- 80x the median real D1 protein (32 rows) -- and was
therefore blind to how fast small tasks overfit.

Still fully disjoint from D1's reported 667 proteins and from BigTB.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
RESERVE_LIST = REPO_ROOT / "datasets" / "proteingym_clinical_calibration_reserve.csv"
OUTPUT_ROOT = REPO_ROOT / "datasets" / "bigtb_hparam_calibration" / "per_protein_epoch_curves"

# Frozen from the existing config_005 search (LR/WD/batch/capacity kept as-is;
# only epoch count is being recalibrated here).
LR = "3e-05"
FINETUNE_LR = "3e-05"
WD = "1e-05"
BATCH = "64"
STEM = "64"
GENEROUS_PRETRAIN_EPOCHS = "150"
GENEROUS_FINETUNE_EPOCHS = "60"


def main() -> None:
    protein_ids = pd.read_csv(RESERVE_LIST)["protein_id"].astype(str).tolist()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for i, protein_id in enumerate(protein_ids):
        out_dir = OUTPUT_ROOT / protein_id
        if (out_dir / "pretrain_history.csv").exists():
            continue
        data_path = ORIG_DIR / f"{protein_id}.csv"
        n_rows = len(pd.read_csv(data_path))
        cmd = [
            sys.executable, str(TRAIN),
            "--data-path", str(data_path),
            "--output-dir", str(out_dir),
            "--phenotype-col", "Phenotype",
            "--val-fold", "0",
            "--model-type", "resnet",
            "--stem-channels", STEM,
            "--pretrain-epochs", GENEROUS_PRETRAIN_EPOCHS,
            "--finetune-epochs", GENEROUS_FINETUNE_EPOCHS,
            "--batch-size", BATCH,
            "--learning-rate", LR,
            "--finetune-lr", FINETUNE_LR,
            "--weight-decay", WD,
            "--fixed-epochs",
            "--aug-mode", "none",
            "--aug-multiplier", "0.0",
            "--seed", "42",
        ]
        print(f"[{i+1}/{len(protein_ids)}] {protein_id} (n={n_rows})", flush=True)
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[FAILED] {protein_id}\n{result.stderr[-1500:]}", flush=True)


if __name__ == "__main__":
    main()
