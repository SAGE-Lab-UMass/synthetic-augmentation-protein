#!/usr/bin/env python3
"""Random-search nuisance hyperparameters on the calibration substrate (path C).

Searches LR, weight decay, batch size, architecture capacity (stem channels),
and epoch count -- optimization/capacity choices, not augmentation-policy
parameters (mutate-frac, retention threshold stay fixed a priori, unrelated to
this search). Every candidate trains with --fixed-epochs (path B) on the
calibration split built by build_bigtb_hparam_calibration_split.py, with
aug-mode none (plain baseline classification task -- the calibration substrate
has no augmented rows). The winning config (by calibration-val AUC) gets frozen
and applied unchanged to BigTB's actual 5-fold reported runs; this script never
touches BigTB data or BigTB's reported folds.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "1_ESM_PIPELINE" / "5_training" / "train.py"
DEFAULT_DATA_PATH = REPO_ROOT / "datasets" / "bigtb_hparam_calibration" / "calibration.csv"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "datasets" / "bigtb_hparam_calibration" / "search_runs"
DEFAULT_RESULTS_CSV = REPO_ROOT / "datasets" / "bigtb_hparam_calibration" / "search_results.csv"

SEARCH_SPACE = {
    "learning_rate": [3e-5, 1e-4, 3e-4, 1e-3],
    "finetune_lr": [1e-6, 3e-6, 1e-5, 3e-5],
    "weight_decay": [1e-5, 1e-4, 1e-3, 1e-2],
    "batch_size": [32, 64, 128],
    "stem_channels": [32, 64, 96],
    "pretrain_epochs": [15, 25, 40],
    "finetune_epochs": [8, 15, 25],
}


def sample_config(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}


def run_one(config: dict, run_id: int, data_path: Path, output_root: Path, seed: int) -> dict:
    output_dir = output_root / f"config_{run_id:03d}"
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--data-path", str(data_path),
        "--output-dir", str(output_dir),
        "--phenotype-col", "Phenotype",
        "--val-fold", "1",
        "--model-type", "resnet",
        "--stem-channels", str(config["stem_channels"]),
        "--pretrain-epochs", str(config["pretrain_epochs"]),
        "--finetune-epochs", str(config["finetune_epochs"]),
        "--batch-size", str(config["batch_size"]),
        "--learning-rate", str(config["learning_rate"]),
        "--finetune-lr", str(config["finetune_lr"]),
        "--weight-decay", str(config["weight_decay"]),
        "--fixed-epochs",
        "--aug-mode", "none",
        "--aug-multiplier", "0.0",
        "--seed", str(seed),
    ]
    print(f"[config_{run_id:03d}] {config}", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[config_{run_id:03d}] FAILED\n{result.stderr[-2000:]}", flush=True)
        return {**config, "run_id": run_id, "val_auc": None, "status": "failed"}

    final_results_path = output_dir / "final_results.json"
    if not final_results_path.exists():
        return {**config, "run_id": run_id, "val_auc": None, "status": "missing_results"}
    final_results = json.loads(final_results_path.read_text())
    return {
        **config,
        "run_id": run_id,
        "val_auc": final_results.get("val_auc"),
        "metric_role": final_results.get("metric_role"),
        "status": "ok",
    }


def run(num_configs: int, data_path: Path, output_root: Path, results_csv: Path, seed: int) -> None:
    import pandas as pd

    rng = random.Random(seed)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for run_id in range(num_configs):
        config = sample_config(rng)
        rows.append(run_one(config, run_id, data_path, output_root, seed))
        pd.DataFrame(rows).to_csv(results_csv, index=False)

    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"].sort_values("val_auc", ascending=False)
    print("\n[INFO] Search complete.")
    print(f"[INFO] Results: {results_csv}")
    if len(ok):
        best = ok.iloc[0]
        print(f"[INFO] Best config (run_id={int(best['run_id'])}, val_auc={best['val_auc']:.4f}):")
        for k in SEARCH_SPACE:
            print(f"    {k}: {best[k]}")
    else:
        print("[WARN] No successful runs.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-configs", type=int, default=25)
    p.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.num_configs, args.data_path, args.output_root, args.results_csv, args.seed)
