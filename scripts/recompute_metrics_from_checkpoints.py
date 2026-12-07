#!/usr/bin/env python3
"""Recompute AUPRC / balanced accuracy from saved nested-CV checkpoints.

No run saved per-example predictions -- each run directory holds only
best_model.pt, config.json, the training histories, and a final_results.json
carrying outer_test_auc alone. AUPRC and balanced accuracy need
per-example scores, so this script does one inference pass per run: it rebuilds that
run's exact outer-test split from its own nested_split_manifest.csv, loads its
saved weights, scores the split, and writes the predictions next to the run.

VALIDATION (the point of the script): the recomputed AUC is compared against
the AUC the run itself recorded in final_results.json. A mismatch means the
eval path was not reproduced and the new metrics must not be trusted, so each
row carries auc_recomputed, auc_recorded and auc_abs_diff, and the summary
prints how many runs disagree by more than --auc-tol.

Reproduces train.py's eval path exactly:
  * max_lengths from compute_max_lengths(orig_train_df) -- the TRAIN split
    only (train.py line 642), not the whole dataset
  * outer-test rows = manifest rows with split == "outer_test", matched on the
    run's own group_col
  * checkpoint choice = best_model.pt when finetune_epochs > 0 and it exists,
    else best_pretrain_model.pt (train.py lines 985-989)
  * build_eval_loader + evaluate_model's sigmoid, unshuffled

Inference only: no training, no gradients, nothing written inside datasets/.

Usage (see scripts/slurm_recompute_metrics.sh for the SLURM wrapper):
    python3 scripts/recompute_metrics_from_checkpoints.py \
        --run-roots runs_nested_cv/bigtb_full_comparison \
                    runs_seed_replication/bigtb \
                    runs_seed_replication/sim100 \
        --out paper_results/metrics_auprc.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = REPO_ROOT / "1_ESM_PIPELINE" / "5_training"
sys.path.insert(0, str(TRAIN_DIR))

from data_module import build_eval_loader, compute_max_lengths  # noqa: E402
from models import create_model  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)


def find_runs(
    roots: list[Path],
    arms: set[str] | None = None,
    units: set[str] | None = None,
) -> list[Path]:
    """Every directory holding both a config.json and a final_results.json.

    arms/units filter on the run path. The seed-42 clinical runs live one per
    arm-named directory (proteingym_similarity100_within5_<arm>/<unit>/val_N)
    while the seed-43/44 runs nest as <seed>/<arm>/<unit>/val_N, so an arm is
    matched if any path part equals it or ends with "_<arm>".
    """
    runs: list[Path] = []
    for root in roots:
        if not root.exists():
            print(f"[WARN] missing run root, skipped: {root}")
            continue
        for cfg in sorted(root.rglob("config.json")):
            run_dir = cfg.parent
            if not (run_dir / "final_results.json").exists():
                continue
            # Only parts BELOW the root: a root can itself be named after an
            # arm (runs_nested_cv/bigtb_paper_hparams_baseline), which would
            # otherwise match every arm under it.
            parts = run_dir.relative_to(root).parts
            if units is not None and not (set(parts) & units):
                continue
            if arms is not None and not any(
                p == a or p.endswith(f"_{a}") for p in parts for a in arms
            ):
                continue
            runs.append(run_dir)
    return runs


def read_unit_list(path: Path) -> set[str]:
    """Unit ids from a pinned list, ignoring '#' comment lines (sim30_rep_units.tsv)."""
    out = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.add(line.split("\t")[0])
    return out


def describe(run_dir: Path) -> dict:
    """Label a run by its path: arm / unit / fold / seed, for the summary."""
    rel = run_dir.relative_to(REPO_ROOT) if run_dir.is_absolute() else run_dir
    parts = list(rel.parts)
    seed = next((p.replace("seed", "") for p in parts if p.startswith("seed")), "42")
    return {
        "run_dir": str(rel),
        # seed-42 clinical runs live under proteingym_similarity100_within5_<arm>,
        # which has no bare "sim100" part; match either spelling.
        "benchmark": ("sim100" if any("sim100" in p or "similarity100" in p for p in parts)
                      else "bigtb"),
        "seed": seed,
        "arm": parts[-3] if len(parts) >= 3 else "",
        "unit": parts[-2] if len(parts) >= 2 else "",
        "fold": parts[-1],
    }


def metrics_for_run(run_dir: Path, device: torch.device, batch_size: int | None) -> dict:
    row = describe(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    recorded = json.loads((run_dir / "final_results.json").read_text())
    row["auc_recorded"] = recorded.get("outer_test_auc", recorded.get("val_auc"))

    manifest_path = run_dir / "nested_split_manifest.csv"
    if not manifest_path.exists():
        row["status"] = "no_manifest"
        return row

    group_col = cfg.get("group_col", "Filename")
    seq_cols = cfg["sequence_columns"]
    pheno = cfg.get("phenotype_column", "Phenotype")

    manifest = pd.read_csv(manifest_path)
    orig_df = pd.read_csv(cfg["data_path"])

    train_ids = manifest.loc[manifest["split"] == "train", group_col]
    test_ids = manifest.loc[manifest["split"] == "outer_test", group_col]
    orig_train_df = orig_df[orig_df[group_col].isin(set(train_ids))].copy()
    outer_test_df = orig_df[orig_df[group_col].isin(set(test_ids))].copy()
    row["n_outer_test"] = len(outer_test_df)
    if outer_test_df.empty or orig_train_df.empty:
        row["status"] = "empty_split"
        return row

    # train.py computes max_lengths on the TRAIN split only.
    max_lengths = compute_max_lengths(orig_train_df, seq_cols)

    if cfg.get("finetune_epochs", 0) > 0 and (run_dir / "best_model.pt").exists():
        ckpt = run_dir / "best_model.pt"
    elif (run_dir / "best_pretrain_model.pt").exists():
        ckpt = run_dir / "best_pretrain_model.pt"
    else:
        row["status"] = "no_checkpoint"
        return row
    row["checkpoint"] = ckpt.name

    model = create_model(
        cfg.get("model_type", "resnet"),
        seq_len=cfg.get("total_seq_len"),
        stem_channels=cfg.get("stem_channels", 64),
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    loader = build_eval_loader(
        outer_test_df,
        seq_cols,
        pheno,
        max_lengths,
        batch_size or cfg.get("batch_size", 64),
        0,
        "AUPRC recompute",
    )

    targets, probs = [], []
    with torch.no_grad():
        for sequences, y in loader:
            if y.dim() == 1:
                y = y.unsqueeze(1)
            p = torch.sigmoid(model(sequences.to(device)))
            targets.append(y.cpu().numpy())
            probs.append(p.cpu().numpy())

    y_true = (np.concatenate(targets).flatten() >= 0.5).astype(int)
    y_prob = np.concatenate(probs).flatten()

    pred_path = run_dir / "outer_test_predictions.csv"
    pd.DataFrame({"y_true": y_true, "y_prob": y_prob}).to_csv(pred_path, index=False)

    row["n_pos"] = int(y_true.sum())
    row["n_neg"] = int((1 - y_true).sum())
    one_class = row["n_pos"] == 0 or row["n_neg"] == 0
    row["auc_recomputed"] = float("nan") if one_class else float(roc_auc_score(y_true, y_prob))
    row["auprc"] = float("nan") if one_class else float(average_precision_score(y_true, y_prob))
    row["positive_rate"] = float(y_true.mean())
    row["balanced_acc_0p5"] = (
        float("nan") if one_class else float(balanced_accuracy_score(y_true, y_prob >= 0.5))
    )
    row["status"] = "one_class" if one_class else "ok"

    rec = row["auc_recorded"]
    row["auc_abs_diff"] = (
        abs(row["auc_recomputed"] - rec)
        if rec is not None and not one_class and not np.isnan(row["auc_recomputed"])
        else float("nan")
    )
    # AUC is a rank statistic: one swapped pair of near-tied predictions moves
    # it by exactly 1/(n_pos*n_neg). Expressing the gap in those units tells a
    # float-arithmetic tie-break (<= a pair or two) apart from a real eval-path
    # bug (many pairs). Measured on a login-node CPU smoke test, a baseline
    # ethambutol fold differed by 3.017e-04 = exactly 1/(39*85) = one pair,
    # because the recorded AUC was produced on an A100 and float order differs.
    pairs = row["n_pos"] * row["n_neg"]
    row["auc_diff_in_pairs"] = row["auc_abs_diff"] * pairs if pairs else float("nan")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-swapped-pairs", type=float, default=2.0,
                    help="A run fails the check when the recomputed-vs-recorded AUC gap "
                         "exceeds this many swapped prediction pairs. Up to a pair or two "
                         "is float-arithmetic tie-breaking; more means the eval path "
                         "was not reproduced.")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="Smoke test: first N runs only.")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="Only these arms, e.g. baseline equal_step_baseline mut1_top50.")
    ap.add_argument("--units-file", default=None,
                    help="Only units listed in this file, e.g. paper_results/sim30_rep_units.tsv.")
    args = ap.parse_args()

    roots = [Path(r) if Path(r).is_absolute() else REPO_ROOT / r for r in args.run_roots]
    units = None
    if args.units_file:
        up = Path(args.units_file)
        units = read_unit_list(up if up.is_absolute() else REPO_ROOT / up)
        print(f"[INFO] restricting to {len(units)} units from {args.units_file}")
    runs = find_runs(roots, set(args.arms) if args.arms else None, units)
    if args.limit:
        runs = runs[: args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] {len(runs)} runs, device={device}", flush=True)

    rows = []
    for i, run_dir in enumerate(runs, 1):
        try:
            rows.append(metrics_for_run(run_dir, device, args.batch_size))
        except Exception as exc:  # keep going; the summary reports failures
            rows.append({**describe(run_dir), "status": f"error: {type(exc).__name__}: {exc}"})
        if i % 100 == 0 or i == len(runs):
            print(f"[INFO] {i}/{len(runs)}", flush=True)

    out_path = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    print(f"\n[INFO] wrote {out_path}")
    print(df["status"].value_counts().to_string())
    if "auc_diff_in_pairs" in df:
        bad = df[df["auc_diff_in_pairs"] > args.max_swapped_pairs]
        print(f"[CHECK] max |recomputed - recorded| AUC = {df['auc_abs_diff'].max():.3e}")
        print(f"[CHECK] worst gap in swapped pairs = {df['auc_diff_in_pairs'].max():.2f}")
        print(f"[CHECK] exact matches: {int((df['auc_abs_diff'] == 0).sum())}/{len(df)}")
        print(f"[CHECK] runs over {args.max_swapped_pairs:g} swapped pairs: {len(bad)}")
        if len(bad):
            print("[CHECK] FAILED -- eval path not reproduced; do not use these metrics.")
            print(bad[["run_dir", "auc_recorded", "auc_recomputed", "auc_diff_in_pairs"]]
                  .head(20).to_string(index=False))
        else:
            print("[CHECK] PASSED -- every run reproduces its recorded AUC to within "
                  "float tie-breaking.")


if __name__ == "__main__":
    main()
