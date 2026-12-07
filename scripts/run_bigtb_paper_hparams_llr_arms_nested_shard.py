#!/usr/bin/env python3
"""BigTB nested cross-validation, paper params, on the 4 remaining
investigation-added arms not covered by earlier steps: mut1_random50
(unfiltered random-50% control), mut1_llr_top50, mut1_llr0,
mut1_llr_random50 (LLR-based filtering variants).

Follow-up to (see PAPER_HPARAMS_VERIFICATION_LOG.md):
  Step 1 -- baseline
  Step 2 -- single_mut, mut1_0p01, mut1_top50 (the paper's own 3 arms)
  Step 4 -- equal_step_baseline

This completes all 9 arms under paper params + nested CV, matching the
full 9-arm set already run under calibrated params
(scripts/run_bigtb_nested_shard.py).

Same paper params (learning_rate=1e-4, finetune_lr=1e-5, weight_decay=1e-4)
and same unchanged nested-CV stopping mechanism as every prior step in this
series. All 4 datasets already exist on disk (built for the
calibrated-params comparison; no new data generation needed), all using
the "_augmented" filename suffix (none of these 4 arms are in the
"_filtered" suffix group, unlike mut1_0p01/mut1_top50).

Output: runs_nested_cv/bigtb_paper_hparams_baseline/<arm>/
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

ARMS: dict[str, Path] = {
    "mut1_random50": REPO_ROOT / "datasets" / "augmented_1_random50",
    "mut1_llr_top50": REPO_ROOT / "datasets" / "augmented_1_llr_top50",
    "mut1_llr0": REPO_ROOT / "datasets" / "augmented_1_llr0",
    "mut1_llr_random50": REPO_ROOT / "datasets" / "augmented_1_llr_random50",
}
# None of these 4 arms use the "_filtered" suffix convention.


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
        "--aug-mode", "offline",
        "--aug-multiplier", "1.0",
        "--aug-data-path", str(aug_dir / f"{drug}_augmented.csv"),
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
