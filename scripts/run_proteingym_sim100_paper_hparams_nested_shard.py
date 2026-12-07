#!/usr/bin/env python3
"""ProteinGym similarity100 panel (the paper's own Table 3 positive result),
nested CV, paper params -- covers the arms not already complete: baseline
(never run), mut1_0p01 (partially run, resumes automatically since output
already on disk is skipped), and equal_step_baseline (never run, new
duplication-pool dataset built for this specific 100-protein panel).

single_mut and mut1_top50 are already 500/500 complete under this exact
config (see nested_validation/runs/proteingym_similarity100_within5_{arm}/)
-- not rerun here, read directly from their existing output.

Config confirmed against an actual completed run's config.json
(nested_validation/runs/proteingym_similarity100_within5_single_mut/
NP_003033.3/val_2/config.json): pretrain_epochs=25, finetune_epochs=15,
learning_rate=1e-4, finetune_lr=1e-5, weight_decay=1e-4, batch_size=64,
stem_channels=64, patience=5, min_improvement=0.001,
inner_val_fraction=0.1 -- identical to the corrected BigTB config (see
PAPER_HPARAMS_VERIFICATION_LOG.md Step 8).

Resumable: skips any (arm, protein, fold) whose final_results.json already
exists -- this correctly resumes mut1_0p01's partial 63/500 without
retraining what's already done, and safely no-ops if rerun. Output paths
match the EXISTING convention exactly
(nested_validation/runs/proteingym_similarity100_within5_<arm>/<protein>/
val_<fold>/) so mut1_0p01's already-completed 63 runs are correctly seen
and skipped, not silently duplicated under a different path.

Output: nested_validation/runs/proteingym_similarity100_within5_<arm>/<protein>/val_<fold>/
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUTPUT_ROOT = REPO_ROOT / "nested_validation" / "runs"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_original"

PROTEINS = sorted(p.stem for p in ORIG_DIR.glob("*.csv"))

HPARAMS = dict(
    learning_rate="1e-4", finetune_lr="1e-5", weight_decay="1e-4",
    batch_size="64", stem_channels="64", pretrain_epochs="25",
    finetune_epochs="15", patience="5", min_improvement="0.001",
    inner_val_fraction="0.1",
)

ARMS: dict[str, Path | None] = {
    "baseline": None,
    "mut1_0p01": REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_augmented_0p01",
    "equal_step_baseline": REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_equal_step",
}


def build_job_list() -> list[tuple[str, str, int]]:
    return [(protein, arm, fold) for protein in PROTEINS for arm in ARMS for fold in range(5)]


def run_job(protein: str, arm: str, fold: int) -> str:
    out_dir = OUTPUT_ROOT / f"proteingym_similarity100_within5_{arm}" / protein / f"val_{fold}"
    if (out_dir / "final_results.json").exists():
        return "skipped"

    aug_dir = ARMS[arm]
    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(ORIG_DIR / f"{protein}.csv"),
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
            "--aug-data-path", str(aug_dir / f"{protein}_augmented.csv"),
        ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[FAILED] {protein} {arm} fold={fold}\n{result.stderr[-1500:]}", flush=True)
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
    for i, (protein, arm, fold) in enumerate(shard_jobs):
        status = run_job(protein, arm, fold)
        counts[status] += 1
        print(f"[INFO] ({i + 1}/{len(shard_jobs)}) {protein} {arm} fold={fold}: {status}", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {counts}")


if __name__ == "__main__":
    main()
