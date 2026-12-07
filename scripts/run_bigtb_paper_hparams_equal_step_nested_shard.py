#!/usr/bin/env python3
"""BigTB nested cross-validation, paper params, equal_step_baseline arm --
the literal duplication control (no new synthetic content, just copies of
existing rows) central to the whole leakage investigation.

Follow-up to scripts/run_bigtb_paper_hparams_nested_shard.py (baseline) and
scripts/run_bigtb_paper_hparams_paper_arms_nested_shard.py (the paper's own
3 reported arms) -- see PAPER_HPARAMS_VERIFICATION_LOG.md. Same paper
params (learning_rate=1e-4, finetune_lr=1e-5, weight_decay=1e-4) and same
unchanged nested-CV stopping mechanism as those scripts.

This checks whether the positive mean delta seen on single_mut/mut1_0p01/
mut1_top50 under paper params + nested CV is about augmentation CONTENT, or
just about extra training volume/step count (which equal_step_baseline
isolates, since it adds no new information).

Dataset: datasets/augmented_1_equal_step/ (already exists on disk, built
for the calibrated-params comparison; no new data generation needed).

Output: runs_nested_cv/bigtb_paper_hparams_baseline/equal_step_baseline/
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
AUG_DIR = REPO_ROOT / "datasets" / "augmented_1_equal_step"
ARM = "equal_step_baseline"

DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]

HPARAMS = dict(
    learning_rate="1e-4", finetune_lr="1e-5", weight_decay="1e-4",
    batch_size="64", stem_channels="64", pretrain_epochs="25",
    finetune_epochs="15", patience="5", min_improvement="0.001",
    inner_val_fraction="0.1",
)


def build_job_list() -> list[tuple[str, int]]:
    return [(drug, fold) for drug in DRUGS for fold in range(5)]


def run_job(drug: str, fold: int) -> str:
    out_dir = OUTPUT_ROOT / ARM / drug / f"val_{fold}"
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
        "--aug-mode", "offline",
        "--aug-multiplier", "1.0",
        "--aug-data-path", str(AUG_DIR / f"{drug}_augmented.csv"),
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
