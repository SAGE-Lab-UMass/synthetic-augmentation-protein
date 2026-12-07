#!/usr/bin/env python3
"""Fine-tuning checkpoint-selection audit -- implementation pilot.

Isolates the effect of fine-tuning checkpoint selection (X) from the
validation-test gap of the selected checkpoint (Y), holding the pretrained
starting checkpoint FIXED within each outer fold (shared between the two
finetuning arms for that fold, never shared across folds -- each fold
respects its own outer-test exclusion).

Per (protein, outer fold):
  1. Pretrain once (normal nested-validation, adaptive early stopping --
     this reads the same inner-val labels finetuning will use, which
     complicates cleanly attributing Y to fine-tuning selection alone but
     does not touch the outer-test fold and does not invalidate it).
  2. Fine-tune once from that fixed pretrained checkpoint, for a
     prespecified 40-epoch horizon, using --checkpoint-audit-fixed-epoch 15
     (15 = config_005's own selected finetune-epoch winner, run on the
     disjoint calibration reserve -- a genuine selected duration, not an
     arbitrary cap; verified against datasets/bigtb_hparam_calibration/
     search_results.csv). Saves and scores both the fixed-epoch and the
     faithfully-replayed-early-stopping checkpoints on the same untouched
     outer-test fold.

Hyperparameters: the full config_005 winning set (lr=3e-5/3e-5, wd=1e-5,
batch=64, stem=64), kept together since these were jointly selected.

Protein subset: 7 D1 proteins, selected from structural metadata only
(labeled sample size and class balance; NO performance data), deliberately
spanning size and class-balance extremes to exercise stopping-rule edge
cases (tiny folds, likely single-class inner-val). Excludes the 50-protein
calibration reserve. This is an IMPLEMENTATION PILOT -- verification that
the audit mechanism works, not evidence sufficient to explain the
historical performance drop.

Output: runs_checkpoint_audit_pilot/{pretrain,audit}/<protein>/val_<fold>/
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "runs_checkpoint_audit_pilot"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"

# Selected from datasets/proteingym_clinical_all_original structural metadata
# only (row count, positive rate), excluding the 50-protein calibration
# reserve, seed=42 for the random draw within each structural cell. See
# conversation record for the exact selection script.
PILOT_PROTEINS = [
    "NP_000131.2",   # n=12,  pos_rate=0.583 -- tiny + balanced
    "NP_079033.4",   # n=270, pos_rate=0.033 -- very large + extreme low positive rate
    "NP_000393.4",   # n=188, pos_rate=0.973 -- very large + extreme high positive rate
    "NP_004966.1",   # n=156, pos_rate=0.410 -- very large + balanced
    "NP_000087.2",   # n=20,  pos_rate=0.250 -- small + moderate-low
    "NP_006112.3",   # n=29,  pos_rate=0.552 -- medium + balanced
    "NP_075598.2",   # n=52,  pos_rate=0.788 -- large + moderate-high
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
    return [(protein, fold) for protein in PILOT_PROTEINS for fold in range(5)]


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
