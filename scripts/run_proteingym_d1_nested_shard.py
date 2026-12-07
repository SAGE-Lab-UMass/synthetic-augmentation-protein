#!/usr/bin/env python3
"""Run one shard of the D1 comparison under NESTED CROSS-VALIDATION, replacing
the fixed-epoch approach after diagnostics showed a single epoch count
calibrated on a ~2,617-row pooled substrate badly overfits the much smaller
individual proteins (median 32 rows) it was applied to (mean decay 0.27 AUC
from peak to final epoch).

Nested CV sidesteps the size-transfer problem entirely: each protein's stopping
decision comes from an inner-validation split carved out of its OWN outer-
training data, at whatever size that protein actually has -- no external
calibration substrate, no cross-task size assumption. group_col=Filename
because D1 trains one model per protein; there is no natural multi-row
grouping within a single protein's own variants, so each row acts as its own
group for the inner split (verified via smoke test at both the smallest
D1 protein, n=10, and a median-sized one, n=32).

Same 6 arms, same calibration-reserve exclusion, as the original run.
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

# LR/weight-decay/batch-size/capacity kept from the original config_005 search
# -- only epoch-count selection is being replaced (fixed-epoch -> nested CV).
HPARAMS = dict(
    learning_rate="3e-05",
    finetune_lr="3e-05",
    weight_decay="1e-05",
    batch_size="64",
    stem_channels="64",
    pretrain_epochs="150",   # generous upper bound; early stopping decides actual length
    finetune_epochs="60",
    patience="5",
    min_improvement="0.001",
    inner_val_fraction="0.2",
)

ARMS = {
    "baseline": None,
    "equal_step_baseline": REPO_ROOT / "datasets" / "proteingym_clinical_all_equal_step",
    "single_mut": REPO_ROOT / "datasets" / "proteingym_clinical_all_augmented",
    "mut1_llr_top50": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr_top50",
    "mut1_llr0": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr0",
    "mut1_llr_random50": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr_random50",
}


def build_job_list() -> list[tuple[str, str, int]]:
    all_proteins = sorted(p.stem for p in ORIG_DIR.glob("*.csv"))
    reserved = set(pd.read_csv(CALIBRATION_RESERVE)["protein_id"].astype(str)) if CALIBRATION_RESERVE.exists() else set()
    proteins = [p for p in all_proteins if p not in reserved]

    jobs = []
    for protein_id in proteins:
        for arm in ARMS:
            for fold in range(5):
                jobs.append((protein_id, arm, fold))
    return jobs


def run_job(protein_id: str, arm: str, fold: int) -> str:
    out_dir = OUTPUT_ROOT / arm / protein_id / f"val_{fold}"
    if (out_dir / "final_results.json").exists():
        return "skipped"

    aug_dir = ARMS[arm]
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
        "--nested-validation",
        "--group-col", "Filename",
        "--inner-val-fraction", HPARAMS["inner_val_fraction"],
        "--patience", HPARAMS["patience"],
        "--min-improvement", HPARAMS["min_improvement"],
        "--seed", "42",
    ]
    if aug_dir is None:
        cmd += ["--aug-mode", "none", "--aug-multiplier", "0.0"]
    else:
        cmd += [
            "--aug-mode", "offline",
            "--aug-multiplier", "1.0",
            "--aug-data-path", str(aug_dir / f"{protein_id}_augmented.csv"),
        ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED] {protein_id} {arm} fold={fold}\n{result.stderr[-1500:]}", flush=True)
        return "failed"
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    jobs = build_job_list()
    shard_jobs = jobs[args.shard_index::args.num_shards]
    print(f"[INFO] Total jobs: {len(jobs)}  This shard: {len(shard_jobs)}")

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for i, (protein_id, arm, fold) in enumerate(shard_jobs):
        status = run_job(protein_id, arm, fold)
        counts[status] += 1
        if (i + 1) % 100 == 0:
            print(f"[INFO] {i + 1}/{len(shard_jobs)} done: {counts}", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {counts}")


if __name__ == "__main__":
    main()
