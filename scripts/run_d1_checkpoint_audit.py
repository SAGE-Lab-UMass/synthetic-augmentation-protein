#!/usr/bin/env python3
"""Fine-tuning checkpoint-selection audit -- D1, intermediate scale (100
proteins x 5 folds = 500 units, 1,000 training runs), following up on the
too-small/noisy 7-protein pilot (Step 12) and the informative full-BigTB
result (Step 14: X ~ 0, Y > 0 -- reporting optimism without a
generalization benefit).

Same design as scripts/run_bigtb_checkpoint_audit.py, applied to D1:
  1. Pretrain once per (protein, outer fold) -- normal nested-validation,
     adaptive early stopping.
  2. Fine-tune once from that fixed pretrained checkpoint, 40-epoch
     horizon, --checkpoint-audit-fixed-epoch 15 (config_005's own selected
     finetune-epoch winner). Scores both the fixed-epoch and
     faithfully-replayed-early-stopping checkpoints on the same untouched
     outer-test fold.

Hyperparameters: the full config_005 winning set (lr=3e-5/3e-5, wd=1e-5,
batch=64, stem=64), used together since these were jointly selected.

Protein subset: 100 D1 proteins, selected from structural metadata only
(labeled sample size and class balance -- NO performance data), a
stratified sample across the same size x balance bins as the 7-protein
pilot so the range is preserved at 100-protein scale (n=11 to n=271,
pos_rate=0.04 to 0.98). Excludes the 50-protein calibration reserve AND
the original 7-protein pilot (no double-counting). List frozen in
datasets/checkpoint_audit_d1_100_subset.csv.

X = early_stop_test_auc - fixed_epoch_test_auc.
Y = early_stop_val_auc - early_stop_test_auc.
Report as paired differences across units/proteins with uncertainty.

Output: runs_checkpoint_audit_d1_100/{pretrain,audit}/<protein>/val_<fold>/
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "runs_checkpoint_audit_d1_100"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
SUBSET_CSV = REPO_ROOT / "datasets" / "checkpoint_audit_d1_100_subset.csv"

PROTEINS = sorted(pd.read_csv(SUBSET_CSV)["protein_id"].tolist())

HPARAMS = dict(
    learning_rate="3e-5", finetune_lr="3e-5", weight_decay="1e-5",
    batch_size="64", stem_channels="64",
    pretrain_epochs="40",
    fixed_epoch_target="15",
    horizon_epochs="40",
    patience="5", min_improvement="0.001", inner_val_fraction="0.1",
)


def build_job_list() -> list[tuple[str, int]]:
    return [(protein, fold) for protein in PROTEINS for fold in range(5)]


def run_pretrain(protein: str, fold: int) -> tuple[str, Path]:
    out_dir = OUTPUT_ROOT / "pretrain" / protein / f"val_{fold}"
    ckpt = out_dir / "best_pretrain_model.pt"
    if ckpt.exists():
        return "skipped", ckpt

    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{protein}.csv"),
        "--output-dir", str(out_dir),
        "--phenotype-col", "Phenotype",
        "--val-fold", str(fold),
        "--model-type", "resnet",
        "--stem-channels", HPARAMS["stem_channels"],
        "--pretrain-epochs", HPARAMS["pretrain_epochs"],
        "--finetune-epochs", "0",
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
        "--aug-mode", "none", "--aug-multiplier", "0.0",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED-PRETRAIN] {protein} fold={fold}\n{result.stderr[-1500:]}", flush=True)
        return "failed", ckpt
    return "ok", ckpt


def run_audit(protein: str, fold: int, pretrain_ckpt: Path) -> str:
    out_dir = OUTPUT_ROOT / "audit" / protein / f"val_{fold}"
    if (out_dir / "checkpoint_audit_results.json").exists():
        return "skipped"
    if not pretrain_ckpt.exists():
        print(f"[FAILED-AUDIT] {protein} fold={fold}: pretrain checkpoint missing", flush=True)
        return "failed"

    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{protein}.csv"),
        "--output-dir", str(out_dir),
        "--phenotype-col", "Phenotype",
        "--val-fold", str(fold),
        "--model-type", "resnet",
        "--stem-channels", HPARAMS["stem_channels"],
        "--pretrain-epochs", "0",
        "--finetune-epochs", HPARAMS["horizon_epochs"],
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
        "--load-pretrained-checkpoint", str(pretrain_ckpt),
        "--checkpoint-audit-fixed-epoch", HPARAMS["fixed_epoch_target"],
        "--aug-mode", "none", "--aug-multiplier", "0.0",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED-AUDIT] {protein} fold={fold}\n{result.stderr[-1500:]}", flush=True)
        return "failed"
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    jobs = build_job_list()
    shard_jobs = jobs[args.shard_index::args.num_shards]
    print(f"[INFO] Total (protein,fold) units: {len(jobs)}  This shard: {len(shard_jobs)}", flush=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for i, (protein, fold) in enumerate(shard_jobs):
        pretrain_status, ckpt = run_pretrain(protein, fold)
        if pretrain_status == "failed":
            counts["failed"] += 1
            print(f"[INFO] ({i + 1}/{len(shard_jobs)}) {protein} fold={fold}: pretrain failed", flush=True)
            continue
        audit_status = run_audit(protein, fold, ckpt)
        counts[audit_status] += 1
        print(f"[INFO] ({i + 1}/{len(shard_jobs)}) {protein} fold={fold}: "
              f"pretrain={pretrain_status} audit={audit_status}", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {counts}")


if __name__ == "__main__":
    main()
