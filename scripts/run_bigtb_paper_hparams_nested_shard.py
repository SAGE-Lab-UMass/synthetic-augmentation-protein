#!/usr/bin/env python3
"""BigTB baseline-arm nested cross-validation using the original paper's OWN
optimization hyperparameters ("paper params": learning_rate, finetune_lr,
weight_decay) instead of the investigation's separately-calibrated values
("calibrated params", formerly referred to as config_005/path-C), to
isolate whether fixing validation leakage ALONE (holding the paper's own
hyperparameters fixed) preserves or collapses the paper's reported baseline
performance.

Directly mirrors scripts/run_bigtb_nested_shard.py (the script that produced
the existing calibrated-params nested-CV baseline, ~0.693 mean AUC) with
exactly three values changed to the paper's own reported settings:
  learning_rate:  3e-05 -> 1e-4   (paper's pretrain LR)
  finetune_lr:    3e-05 -> 1e-5   (paper's finetune LR)
  weight_decay:   1e-05 -> 1e-4   (paper's weight decay)

batch_size (64) and stem_channels (64) are already identical between paper
params and calibrated params, so they are unchanged. Nested CV's own
stopping mechanism -- patience, min_improvement, inner_val_fraction, and
the epoch caps that bound how long early stopping is allowed to run -- are
also left untouched, exactly as in run_bigtb_nested_shard.py: this run
changes ONLY the paper's own hyperparameters, not the leakage-fix mechanism
itself.

Baseline arm only (no augmentation) -- this checks the one comparison
requested: does the paper's reported baseline survive nested CV when its
own hyperparameters are kept, or does it also collapse the way the
calibrated-params nested-CV baseline did?

Output: runs_nested_cv/bigtb_paper_hparams_baseline/ -- a new, separate
directory from bigtb_full_comparison, so this cannot be confused with the
calibrated-params results.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "runs_nested_cv" / "bigtb_paper_hparams_baseline"
ORIG_DIR = REPO_ROOT / "datasets" / "original_filtered"

DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]

# Only learning_rate / finetune_lr / weight_decay change vs.
# run_bigtb_nested_shard.py's config_005 values. Everything else (batch
# size, capacity, patience, min_improvement, inner_val_fraction, epoch
# caps) is copied unchanged from that script.
HPARAMS = dict(
    learning_rate="1e-4", finetune_lr="1e-5", weight_decay="1e-4",
    batch_size="64", stem_channels="64", pretrain_epochs="25",
    finetune_epochs="15", patience="5", min_improvement="0.001",
    inner_val_fraction="0.1",
)


def build_job_list() -> list[tuple[str, int]]:
    return [(drug, fold) for drug in DRUGS for fold in range(5)]


def run_job(drug: str, fold: int) -> str:
    out_dir = OUTPUT_ROOT / "baseline" / drug / f"val_{fold}"
    if (out_dir / "final_results.json").exists():
        return "skipped"

    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{drug}.csv"),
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
        "--aug-mode", "none",
        "--aug-multiplier", "0.0",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED] {drug} fold={fold}\n{result.stderr[-1500:]}", flush=True)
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
    for i, (drug, fold) in enumerate(shard_jobs):
        status = run_job(drug, fold)
        counts[status] += 1
        print(f"[INFO] ({i + 1}/{len(shard_jobs)}) {drug} fold={fold}: {status}", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {counts}")


if __name__ == "__main__":
    main()
