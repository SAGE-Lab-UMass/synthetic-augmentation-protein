#!/usr/bin/env python3
"""Fine-tuning checkpoint-selection audit -- full BigTB run (all 8 drugs,
all 5 outer folds -- not a subsample, since BigTB is where config_005 was
actually calibrated in the first place).

Same design as scripts/run_checkpoint_audit_pilot.py (the verified D1
pilot), applied to BigTB instead:
  1. Pretrain once per (drug, outer fold) -- normal nested-validation,
     adaptive early stopping.
  2. Fine-tune once from that fixed pretrained checkpoint, 40-epoch
     horizon, --checkpoint-audit-fixed-epoch 15 (config_005's own selected
     finetune-epoch winner -- verified against
     datasets/bigtb_hparam_calibration/search_results.csv: run_id=5,
     pretrain_epochs=40, finetune_epochs=15, val_auc=0.8259, searched on
     BigTB's own calibration substrate). Scores both the fixed-epoch and
     faithfully-replayed-early-stopping checkpoints on the same untouched
     outer-test fold.

Hyperparameters: the full config_005 winning set (lr=3e-5/3e-5, wd=1e-5,
batch=64, stem=64), used together since these were jointly selected.

X = early_stop_test_auc - fixed_epoch_test_auc (effect of fine-tuning
checkpoint-selection policy on independent test performance).
Y = early_stop_val_auc - early_stop_test_auc (validation-test gap for the
selected checkpoint; one paired observation per unit, report as paired
differences across units with uncertainty, not required to be "consistent").

This is a real (not pilot) run at BigTB's natural full scale (8 drugs x 5
folds = 40 units, all of BigTB, not a subsample) -- but BigTB alone
(n=8 independent drugs) is still a small sample for X/Y's own uncertainty;
treat accordingly.

Output: runs_checkpoint_audit_bigtb/{pretrain,audit}/<drug>/val_<fold>/
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "runs_checkpoint_audit_bigtb"
ORIG_DIR = REPO_ROOT / "datasets" / "original_filtered"

DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]

HPARAMS = dict(
    learning_rate="3e-5", finetune_lr="3e-5", weight_decay="1e-5",
    batch_size="64", stem_channels="64",
    pretrain_epochs="40",           # config_005's own selected pretrain duration
    fixed_epoch_target="15",        # config_005's own selected finetune duration
    horizon_epochs="40",            # prespecified fixed horizon (contains target=15)
    patience="5", min_improvement="0.001", inner_val_fraction="0.1",
)


def build_job_list() -> list[tuple[str, int]]:
    return [(drug, fold) for drug in DRUGS for fold in range(5)]


def run_pretrain(drug: str, fold: int) -> tuple[str, Path]:
    out_dir = OUTPUT_ROOT / "pretrain" / drug / f"val_{fold}"
    ckpt = out_dir / "best_pretrain_model.pt"
    if ckpt.exists():
        return "skipped", ckpt

    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{drug}.csv"),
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
        print(f"[FAILED-PRETRAIN] {drug} fold={fold}\n{result.stderr[-1500:]}", flush=True)
        return "failed", ckpt
    return "ok", ckpt


def run_audit(drug: str, fold: int, pretrain_ckpt: Path) -> str:
    out_dir = OUTPUT_ROOT / "audit" / drug / f"val_{fold}"
    if (out_dir / "checkpoint_audit_results.json").exists():
        return "skipped"
    if not pretrain_ckpt.exists():
        print(f"[FAILED-AUDIT] {drug} fold={fold}: pretrain checkpoint missing", flush=True)
        return "failed"

    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{drug}.csv"),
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
        print(f"[FAILED-AUDIT] {drug} fold={fold}\n{result.stderr[-1500:]}", flush=True)
        return "failed"
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()

    jobs = build_job_list()
    shard_jobs = jobs[args.shard_index::args.num_shards]
    print(f"[INFO] Total (drug,fold) units: {len(jobs)}  This shard: {len(shard_jobs)}", flush=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for i, (drug, fold) in enumerate(shard_jobs):
        pretrain_status, ckpt = run_pretrain(drug, fold)
        if pretrain_status == "failed":
            counts["failed"] += 1
            print(f"[INFO] ({i + 1}/{len(shard_jobs)}) {drug} fold={fold}: pretrain failed", flush=True)
            continue
        audit_status = run_audit(drug, fold, ckpt)
        counts[audit_status] += 1
        print(f"[INFO] ({i + 1}/{len(shard_jobs)}) {drug} fold={fold}: "
              f"pretrain={pretrain_status} audit={audit_status}", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {counts}")


if __name__ == "__main__":
    main()
