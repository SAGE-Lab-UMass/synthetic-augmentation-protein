#!/usr/bin/env python3
"""BigTB per-drug nested cross-validation, mirroring
run_proteingym_d1_nested_shard.py's design (same train.py, same
--nested-validation --group-col Filename mechanism, same replacement of a
fixed epoch count with each fold's own inner-validation early stopping).

BigTB has never been run under nested CV -- the paper's reported comparison
(runs_fixed_epoch/bigtb_full_comparison, all 9 arms) used --fixed-epochs
throughout, the exact design proven on D1 to fabricate an augmentation-arm
advantage purely from overfitting. This checks whether BigTB's reported
gains -- much larger per-drug sample sizes than D1's per-protein sets (47-
1409 rows vs 14-165) -- survive proper early-stopping control.

Same 9 arms as datasets used by scripts/slurm_bigtb_full_comparison.sh and
scripts/slurm_bigtb_llr_arms.sh. Resumable: skips any (drug, arm, fold) whose
final_results.json already exists.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "runs_nested_cv" / "bigtb_full_comparison"
ORIG_DIR = REPO_ROOT / "datasets" / "original_filtered"

DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]

# Same capacity/optimization hyperparameters as the fixed-epoch BigTB comparison
# (path-C calibration) -- only epoch-count selection changes, exactly as for D1.
HPARAMS = dict(
    learning_rate="3e-05", finetune_lr="3e-05", weight_decay="1e-05",
    batch_size="64", stem_channels="64", pretrain_epochs="150",
    finetune_epochs="60", patience="5", min_improvement="0.001",
    inner_val_fraction="0.2",
)

ARMS: dict[str, Path | None] = {
    "baseline": None,
    "equal_step_baseline": REPO_ROOT / "datasets" / "augmented_1_equal_step",
    "single_mut": REPO_ROOT / "datasets" / "augmented_1",
    "mut1_0p01": REPO_ROOT / "datasets" / "augmented_1_0p01",
    "mut1_top50": REPO_ROOT / "datasets" / "augmented_1_top50",
    "mut1_random50": REPO_ROOT / "datasets" / "augmented_1_random50",
    "mut1_llr_top50": REPO_ROOT / "datasets" / "augmented_1_llr_top50",
    "mut1_llr0": REPO_ROOT / "datasets" / "augmented_1_llr0",
    "mut1_llr_random50": REPO_ROOT / "datasets" / "augmented_1_llr_random50",
}

# mut1_0p01 / mut1_top50 are "_filtered" pools (offline-top-retention style
# naming); everything else follows "_augmented" naming -- matches
# slurm_bigtb_full_comparison.sh's aug_data_path values exactly.
FILTERED_SUFFIX_ARMS = {"mut1_0p01", "mut1_top50"}


def build_job_list() -> list[tuple[str, str, int]]:
    return [(drug, arm, fold) for drug in DRUGS for arm in ARMS for fold in range(5)]


def run_job(drug: str, arm: str, fold: int) -> str:
    out_dir = OUTPUT_ROOT / arm / drug / f"val_{fold}"
    if (out_dir / "final_results.json").exists():
        return "skipped"

    aug_dir = ARMS[arm]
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
    ]
    if aug_dir is None:
        cmd += ["--aug-mode", "none", "--aug-multiplier", "0.0"]
    else:
        suffix = "filtered" if arm in FILTERED_SUFFIX_ARMS else "augmented"
        cmd += [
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
