#!/usr/bin/env python3
"""BigTB nested cross-validation, paper params, on the THREE arms the original
paper actually reported in its own Table 3 (single_mut, mut1_0p01,
mut1_top50) -- NOT equal_step_baseline or the investigation-added
random/LLR-variant control arms.

Follow-up to scripts/run_bigtb_paper_hparams_nested_shard.py (which did the
baseline arm only, see PAPER_HPARAMS_VERIFICATION_LOG.md Step 1). Same
"paper params" (learning_rate=1e-4, finetune_lr=1e-5, weight_decay=1e-4)
and the same unchanged nested-CV stopping mechanism (patience=5,
min_improvement=0.001, inner_val_fraction=0.2, epoch caps 150/60) as that
script and as scripts/run_bigtb_nested_shard.py's calibrated-params runs --
only the arm set differs (3 augmentation arms instead of baseline-only).

The augmented datasets for these 3 arms already exist on disk (generated
for the calibrated-params comparison; no new data generation needed):
  datasets/augmented_1              (single_mut)
  datasets/augmented_1_0p01         (mut1_0p01, "_filtered" suffix)
  datasets/augmented_1_top50        (mut1_top50, "_filtered" suffix)

Output: runs_nested_cv/bigtb_paper_hparams_baseline/<arm>/ -- same root as
the baseline-arm run, one subdirectory per arm.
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

HPARAMS = dict(
    learning_rate="1e-4", finetune_lr="1e-5", weight_decay="1e-4",
    batch_size="64", stem_channels="64", pretrain_epochs="25",
    finetune_epochs="15", patience="5", min_improvement="0.001",
    inner_val_fraction="0.1",
)

# Only the paper's own 3 reported arms -- matches ARMS entries in
# scripts/run_bigtb_nested_shard.py exactly (same directories, same
# "_filtered" suffix convention for the two filtered arms).
ARMS: dict[str, Path] = {
    "single_mut": REPO_ROOT / "datasets" / "augmented_1",
    "mut1_0p01": REPO_ROOT / "datasets" / "augmented_1_0p01",
    "mut1_top50": REPO_ROOT / "datasets" / "augmented_1_top50",
}
FILTERED_SUFFIX_ARMS = {"mut1_0p01", "mut1_top50"}


def build_job_list() -> list[tuple[str, str, int]]:
    return [(drug, arm, fold) for drug in DRUGS for arm in ARMS for fold in range(5)]


def run_job(drug: str, arm: str, fold: int) -> str:
    out_dir = OUTPUT_ROOT / arm / drug / f"val_{fold}"
    if (out_dir / "final_results.json").exists():
        return "skipped"

    aug_dir = ARMS[arm]
    suffix = "filtered" if arm in FILTERED_SUFFIX_ARMS else "augmented"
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
        "--aug-data-path", str(aug_dir / f"{drug}_{suffix}.csv"),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED] {drug} {arm} fold={fold}\n{result.stderr[-1500:]}", flush=True)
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
    for i, (drug, arm, fold) in enumerate(shard_jobs):
        status = run_job(drug, arm, fold)
        counts[status] += 1
        print(f"[INFO] ({i + 1}/{len(shard_jobs)}) {drug} {arm} fold={fold}: {status}", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {counts}")


if __name__ == "__main__":
    main()
