#!/usr/bin/env python3
"""Per-protein nested-CV baseline (one-hot ResNet, no ESM embeddings), restricted
to the 150 shortest D1 proteins, baseline arm, fold 0 -- for direct comparison
against the multi-head model and the (overfitting-suspect) fixed-epoch per-protein
model on the identical proteins/fold. Reuses the exact nested-CV hyperparameters
from run_proteingym_d1_nested_shard.py, just scoped to one arm/fold/protein subset.
"""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "runs_nested_cv" / "proteingym_d1_small150"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
SMALL_PROTEIN_LIST = REPO_ROOT / "datasets" / "proteingym_d1_small150_protein_ids.csv"
FOLD = 0

HPARAMS = dict(
    learning_rate="3e-05", finetune_lr="3e-05", weight_decay="1e-05",
    batch_size="64", stem_channels="64", pretrain_epochs="150",
    finetune_epochs="60", patience="5", min_improvement="0.001",
    inner_val_fraction="0.2",
)

def run_job(protein_id: str) -> str:
    out_dir = OUTPUT_ROOT / "baseline" / protein_id / f"val_{FOLD}"
    if (out_dir / "final_results.json").exists():
        return "skipped"
    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{protein_id}.csv"),
        "--output-dir", str(out_dir),
        "--phenotype-col", "Phenotype",
        "--val-fold", str(FOLD),
        "--model-type", "resnet",
        "--stem-channels", HPARAMS["stem_channels"],
        "--pretrain-epochs", HPARAMS["pretrain_epochs"],
        "--finetune-epochs", HPARAMS["finetune_epochs"],
        "--batch-size", HPARAMS["batch_size"],
        "--learning-rate", HPARAMS["learning_rate"],
        "--finetune-lr", HPARAMS["finetune_lr"],
        "--weight-decay", HPARAMS["weight_decay"],
        "--nested-validation", "--group-col", "Filename",
        "--inner-val-fraction", HPARAMS["inner_val_fraction"],
        "--patience", HPARAMS["patience"],
        "--min-improvement", HPARAMS["min_improvement"],
        "--aug-mode", "none", "--aug-multiplier", "0.0",
        "--seed", "42",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED] {protein_id}\n{result.stderr[-1500:]}", flush=True)
        return "failed"
    return "ok"

def main():
    proteins = sorted(pd.read_csv(SMALL_PROTEIN_LIST)["protein_id"].astype(str).tolist())
    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for i, p in enumerate(proteins):
        status = run_job(p)
        counts[status] += 1
        print(f"[{i+1}/{len(proteins)}] {p}: {status}  running_counts={counts}", flush=True)
    print(f"[DONE] {counts}")

if __name__ == "__main__":
    main()
