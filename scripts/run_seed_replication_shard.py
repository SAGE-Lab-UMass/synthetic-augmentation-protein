"""Seed replication on BigTB and ProteinGym sim100.

Everything reported on the two large benchmarks so far comes from a single seed. More
evaluation units do not remove training randomness, and on the small GB1/GFP assays
seed variation turned out to swamp every effect, so the same check is owed here before
any claim about those benchmarks is trusted.

Arms, chosen to answer the specific open question rather than to re-sweep everything:

    baseline              no augmentation
    equal_step_baseline   duplication control -- volume, no new content
    mut1_top50            rank-filtered by ESM normalised score
    mut1_random50         volume-matched random retention, control for mut1_top50
    mut1_llr_top50        rank-filtered by ESM log-likelihood ratio
    mut1_llr_random50     volume-matched random retention, control for mut1_llr_top50

The two rank/random pairs are the comparison that matters: on BigTB at seed 42 the
rank-filtered arms sat above the duplication control, which is the only place in the
study where a content effect could not be ruled out. If that is real it should survive
re-seeding; if it is seed noise it should not.

Seed 42 is NOT rerun by default -- it already exists under the original run roots, and
the analysis reads it from there. Exception (2026-12-04): seed-42 sim30-rep mut1_top50
was re-run with --seeds 42 --arms mut1_top50 --max-units 30 into
runs_seed_replication/sim100/seed42/, only to get checkpoints for AUPRC; the original
runs and their recorded AUC are left untouched.

Hyperparameters, dataset paths, group column and split policy are copied verbatim from
the original shard scripts so the new seeds differ from seed 42 in nothing but the seed.
Resumable: any (unit, arm, fold, seed) whose final_results.json exists is skipped.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
OUT_ROOT = REPO_ROOT / "runs_seed_replication"

HPARAMS = dict(
    learning_rate="1e-4", finetune_lr="1e-5", weight_decay="1e-4",
    batch_size="64", stem_channels="64", pretrain_epochs="25",
    finetune_epochs="15", patience="5", min_improvement="0.001",
    inner_val_fraction="0.1",
)

DRUGS = ["rifampicin", "isoniazid", "ethambutol", "pyrazinamide",
         "levofloxacin", "moxifloxacin", "streptomycin", "ethionamide"]

BENCH = {
    "bigtb": dict(
        orig_dir=REPO_ROOT / "datasets" / "original_filtered",
        # BigTB ships the ESM-score-filtered pools with a "_filtered" suffix and the
        # rest with "_augmented"; the original shard scripts split across two files
        # for exactly this reason, so the suffix is per arm rather than per benchmark.
        arms={
            "baseline": (None, ""),
            "equal_step_baseline": (REPO_ROOT / "datasets" / "augmented_1_equal_step", "_augmented"),
            "mut1_top50": (REPO_ROOT / "datasets" / "augmented_1_top50", "_filtered"),
            "mut1_random50": (REPO_ROOT / "datasets" / "augmented_1_random50", "_augmented"),
            "mut1_llr_top50": (REPO_ROOT / "datasets" / "augmented_1_llr_top50", "_augmented"),
            "mut1_llr_random50": (REPO_ROOT / "datasets" / "augmented_1_llr_random50", "_augmented"),
        },
    ),
    "sim100": dict(
        orig_dir=REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_original",
        arms={
            "baseline": (None, ""),
            "equal_step_baseline": (REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_equal_step", "_augmented"),
            "mut1_top50": (REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_augmented_top50", "_augmented"),
            "mut1_random50": (REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_random50", "_augmented"),
            "mut1_llr_top50": (REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_llr_top50", "_augmented"),
            "mut1_llr_random50": (REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_llr_random50", "_augmented"),
        },
    ),
}


def units(benchmark: str, max_units: int | None = None) -> list[str]:
    if benchmark == "bigtb":
        u = DRUGS
    else:
        u = sorted(p.stem for p in BENCH["sim100"]["orig_dir"].glob("*.csv"))
    if max_units is not None and max_units < len(u):
        # Deterministic subsample so every shard agrees on the same unit set and the
        # choice does not depend on which shard runs first. Fixed seed, not the model
        # seed: the unit set must be identical across seeds 43 and 44 to stay paired.
        import random
        u = sorted(random.Random(20261114).sample(u, max_units))
    return u


def job_list(benchmark: str, seeds: list[int],
             max_units: int | None = None,
             arms: list[str] | None = None) -> list[tuple[str, str, int, int]]:
    cfg = BENCH[benchmark]
    use = [a for a in cfg["arms"] if arms is None or a in arms]
    if arms is not None and set(arms) - set(use):
        raise SystemExit(f"unknown arm(s): {sorted(set(arms) - set(use))}")
    return [(u, arm, fold, seed)
            for seed in seeds
            for u in units(benchmark, max_units)
            for arm in use
            for fold in range(5)]


def run_one(benchmark: str, unit: str, arm: str, fold: int, seed: int) -> str:
    cfg = BENCH[benchmark]
    out_dir = OUT_ROOT / benchmark / f"seed{seed}" / arm / unit / f"val_{fold}"
    if (out_dir / "final_results.json").exists():
        return "skipped"

    cmd = [
        sys.executable, str(TRAIN),
        "--data-path", str(cfg["orig_dir"] / f"{unit}.csv"),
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
        "--seed", str(seed),
    ]
    aug_dir, suffix = cfg["arms"][arm]
    if aug_dir is None:
        cmd += ["--aug-mode", "none", "--aug-multiplier", "0.0"]
    else:
        cmd += ["--aug-mode", "offline", "--aug-multiplier", "1.0",
                "--aug-data-path", str(aug_dir / f"{unit}{suffix}.csv")]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[FAILED] {benchmark} {unit} {arm} fold={fold} seed={seed}\n"
              f"{res.stderr[-1500:]}", flush=True)
        return "failed"
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", required=True, choices=list(BENCH))
    ap.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    ap.add_argument("--shard-index", type=int, required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--max-units", type=int, default=None,
                    help="Deterministically subsample this many units (proteins/drugs). "
                         "Cuts GPU cost when a seed-aware interval is wanted but all "
                         "units are not needed. Same subset for every seed and shard.")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="Only these arms (default: all six). Used 2026-12-04 to re-run "
                         "seed-42 sim30-rep mut1_top50, whose 2026-08-21 originals in "
                         "nested_validation/runs kept no checkpoints.")
    a = ap.parse_args()

    jobs = job_list(a.benchmark, a.seeds, a.max_units, a.arms)
    mine = jobs[a.shard_index::a.num_shards]
    print(f"{a.benchmark}: {len(jobs)} total jobs, shard {a.shard_index}/{a.num_shards} "
          f"-> {len(mine)} jobs", flush=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    for i, (unit, arm, fold, seed) in enumerate(mine, 1):
        status = run_one(a.benchmark, unit, arm, fold, seed)
        counts[status] += 1
        if i % 10 == 0 or status == "failed":
            print(f"  [{i}/{len(mine)}] {counts}", flush=True)
    print(f"done: {counts}", flush=True)
    if counts["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
