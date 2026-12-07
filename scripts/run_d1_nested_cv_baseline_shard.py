#!/usr/bin/env python3
"""Baseline-arm-only nested-CV per-protein (one-hot ResNet, no ESM embeddings),
all 667 eligible D1 proteins x 5 folds, sharded across a SLURM array.

Scaled-up version of run_small150_nested_cv.py -- checks whether the
small-protein finding (fixed-epoch overfits; nested CV collapses to ~chance)
holds across the full protein-size distribution, or whether nested CV does
better on proteins with more data per protein.

Resumable: skips any (protein, fold) whose final_results.json already exists.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "runs_nested_cv" / "proteingym_d1_full_comparison"
CALIBRATION_RESERVE = REPO_ROOT / "datasets" / "proteingym_clinical_calibration_reserve.csv"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"

HPARAMS = dict(
    learning_rate="3e-05", finetune_lr="3e-05", weight_decay="1e-05",
    batch_size="64", stem_channels="64", pretrain_epochs="150",
    finetune_epochs="60", patience="5", min_improvement="0.001",
    inner_val_fraction="0.2",
)


def build_job_list() -> list[tuple[str, int]]:
    all_proteins = sorted(p.stem for p in ORIG_DIR.glob("*.csv"))
    reserved = set(pd.read_csv(CALIBRATION_RESERVE)["protein_id"].astype(str)) if CALIBRATION_RESERVE.exists() else set()
    proteins = [p for p in all_proteins if p not in reserved]
    return [(p, f) for p in proteins for f in range(5)]


def run_job(protein_id: str, fold: int) -> str:
    out_dir = OUTPUT_ROOT / "baseline" / protein_id / f"val_{fold}"
    if (out_dir / "final_results.json").exists():
        return "skipped"
    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{protein_id}.csv"),
        "--output-dir", str(out_dir),
        "--phenotype-col", "Phenotype",
        "--val-fold", str(fold),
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
        print(f"[FAILED] {protein_id} fold={fold}\n{result.stderr[-1500:]}", flush=True)
        return "failed"
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    jobs = build_job_list()
    shard_jobs = jobs[args.shard_index::args.num_shards]
    print(f"[INFO] Total jobs: {len(jobs)}  This shard: {len(shard_jobs)}", flush=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for i, (protein_id, fold) in enumerate(shard_jobs):
        status = run_job(protein_id, fold)
        counts[status] += 1
        if (i + 1) % 20 == 0:
            print(f"[INFO] {i + 1}/{len(shard_jobs)} done: {counts}", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {counts}")


if __name__ == "__main__":
    main()
