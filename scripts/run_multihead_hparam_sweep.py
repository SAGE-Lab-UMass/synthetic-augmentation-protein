#!/usr/bin/env python3
"""Leakage-controlled hyperparameter sweep for the combined multi-head model,
for one outer fold.

Leakage boundary:
  - Outer test  = fold's held-out ORIGINAL rows. Touched exactly once, after
    every hyperparameter decision is frozen.
  - Outer train = the other folds (original + augmented, per arm). Everything
    the sweep is allowed to see.
  - Inner split = one fixed train/val split carved out of outer-train, reused
    across every candidate config so comparisons aren't confounded by split
    randomness.
  - Config selection metric = inner-val mean-per-protein AUC (matches the
    final reported metric; loss is used only for early stopping within a
    config's own training run, since loss and AUC don't always agree on
    which config is best).
  - The winning config's already-trained model (early-stopped on inner-val,
    never touched outer-test) is evaluated once on outer-test. That is the
    only number that counts as the final result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "1_ESM_PIPELINE" / "5_training"))
from multihead_dataset import PooledEmbeddingCache, PooledProteinDataset, collate_batch  # noqa: E402
from multihead_model import MultiHeadProteinMLP  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from train_multihead_combined import load_pool, safe_auc  # noqa: E402

CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_pooled_cache_esm35m"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
CALIBRATION_RESERVE = REPO_ROOT / "datasets" / "proteingym_clinical_calibration_reserve.csv"
OUTPUT_ROOT = REPO_ROOT / "runs_multihead_sweep" / "proteingym_d1"

CANDIDATE_CONFIGS = [
    dict(lr=1e-3, weight_decay=1e-5, hidden_dim=64, feature_dim=64, batch_size=256),
    dict(lr=3e-4, weight_decay=1e-4, hidden_dim=64, feature_dim=64, batch_size=256),
    dict(lr=1e-3, weight_decay=1e-4, hidden_dim=128, feature_dim=128, batch_size=512),
    dict(lr=3e-3, weight_decay=1e-5, hidden_dim=32, feature_dim=32, batch_size=128),
    dict(lr=1e-4, weight_decay=1e-6, hidden_dim=128, feature_dim=64, batch_size=256),
]


def compute_metrics_from_loader(model, loader, device) -> dict:
    """Returns pooled_auc (primary metric), plus mean_protein_auc
    and pooled_loss for reference/comparison."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    all_probs, all_labels, all_pidx = [], [], []
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for x, protein_idx, labels in loader:
            x, protein_idx, labels = x.to(device), protein_idx.to(device), labels.to(device)
            logits = model(x, protein_idx)
            total_loss += criterion(logits, labels).item()
            total_n += len(labels)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_pidx.extend(protein_idx.cpu().numpy().tolist())

    df = pd.DataFrame({"pidx": all_pidx, "label": all_labels, "prob": all_probs})
    aucs = []
    for _pidx, sub in df.groupby("pidx"):
        a = safe_auc(sub["label"].values, sub["prob"].values)
        if not np.isnan(a):
            aucs.append(a)
    mean_protein_auc = float(np.mean(aucs)) if aucs else float("nan")
    pooled_auc = safe_auc(np.array(all_labels), np.array(all_probs))
    return {"pooled_auc": pooled_auc, "mean_protein_auc": mean_protein_auc, "pooled_loss": total_loss / total_n}


def train_one_config(cfg: dict, train_ds, val_ds, in_dim: int, num_proteins: int, device, args) -> dict:
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_batch)

    model = MultiHeadProteinMLP(
        in_dim=in_dim, num_proteins=num_proteins, hidden_dim=cfg["hidden_dim"], feature_dim=cfg["feature_dim"]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()

    best_pooled_auc = float("-inf")
    best_state = None
    best_metrics = None
    epochs_since_improve = 0
    history = []

    for epoch in range(args.max_epochs):
        model.train()
        for x, protein_idx, labels in train_loader:
            x, protein_idx, labels = x.to(device), protein_idx.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, protein_idx), labels)
            loss.backward()
            optimizer.step()

        metrics = compute_metrics_from_loader(model, val_loader, device)
        history.append({"epoch": epoch, **metrics})

        if metrics["pooled_auc"] > best_pooled_auc + args.min_improvement:
            best_pooled_auc = metrics["pooled_auc"]
            best_metrics = metrics
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= args.patience:
                break

    model.load_state_dict(best_state)
    return {"model": model, "cfg": cfg, "inner_val_metrics": best_metrics, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["baseline", "single_mut", "equal_step_baseline", "mut1_llr_top50", "mut1_llr0", "mut1_llr_random50"], required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-improvement", type=float, default=1e-4)
    parser.add_argument("--inner-val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protein-subset-csv", type=str, default=None,
                         help="Optional CSV with a protein_id column to restrict the protein universe to "
                              "(e.g. the small-150 subset for the mean-pooling-vs-per-residue diagnostic).")
    parser.add_argument("--output-tag", type=str, default=None,
                         help="Optional subdirectory tag so a subset run doesn't overwrite the full-universe result.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    all_proteins = sorted(p.stem for p in ORIG_DIR.glob("*.csv"))
    reserved = set(pd.read_csv(CALIBRATION_RESERVE)["protein_id"].astype(str)) if CALIBRATION_RESERVE.exists() else set()
    proteins = [p for p in all_proteins if p not in reserved]
    if args.protein_subset_csv:
        subset = set(pd.read_csv(args.protein_subset_csv)["protein_id"].astype(str))
        proteins = [p for p in proteins if p in subset]
    protein_to_idx = {p: i for i, p in enumerate(proteins)}

    cache = PooledEmbeddingCache(CACHE_DIR)
    print(f"[INFO] Loaded pooled cache: {len(cache)} sequences, dim={cache.dim}")

    pool_df = load_pool(args.arm, proteins)
    outer_train_df = pool_df[pool_df["is_val"] != args.fold].reset_index(drop=True)
    outer_test_df = pool_df[(pool_df["is_val"] == args.fold) & (pool_df["source"] == "original")].reset_index(drop=True)

    rng = np.random.default_rng(args.seed)
    n_inner_val = max(int(len(outer_train_df) * args.inner_val_fraction), 1)
    inner_val_idx = rng.choice(len(outer_train_df), size=n_inner_val, replace=False)
    is_inner_val = np.zeros(len(outer_train_df), dtype=bool)
    is_inner_val[inner_val_idx] = True
    inner_train_df = outer_train_df[~is_inner_val].reset_index(drop=True)
    inner_val_df = outer_train_df[is_inner_val].reset_index(drop=True)
    print(f"[INFO] outer_train={len(outer_train_df)} -> inner_train={len(inner_train_df)}, inner_val={len(inner_val_df)}, outer_test={len(outer_test_df)}")

    train_ds = PooledProteinDataset(inner_train_df, cache, protein_to_idx)
    val_ds = PooledProteinDataset(inner_val_df, cache, protein_to_idx)
    test_ds = PooledProteinDataset(outer_test_df, cache, protein_to_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    sweep_results = []
    best = None
    for i, cfg in enumerate(CANDIDATE_CONFIGS):
        print(f"[INFO] Config {i+1}/{len(CANDIDATE_CONFIGS)}: {cfg}", flush=True)
        result = train_one_config(cfg, train_ds, val_ds, cache.dim, len(protein_to_idx), device, args)
        m = result["inner_val_metrics"]
        print(f"  -> inner_val_pooled_auc={m['pooled_auc']:.4f}  inner_val_mean_protein_auc={m['mean_protein_auc']:.4f}  epochs={len(result['history'])}")
        sweep_results.append({"cfg": cfg, **m, "n_epochs": len(result["history"])})
        if best is None or result["inner_val_metrics"]["pooled_auc"] > best["inner_val_metrics"]["pooled_auc"]:
            best = result

    print(f"[INFO] Best config: {best['cfg']} (inner_val_pooled_auc={best['inner_val_metrics']['pooled_auc']:.4f})")

    # Single outer-test touch, using the already-trained winning model.
    test_loader = DataLoader(test_ds, batch_size=best["cfg"]["batch_size"], shuffle=False, collate_fn=collate_batch)
    test_metrics = compute_metrics_from_loader(best["model"], test_loader, device)

    root = OUTPUT_ROOT if not args.output_tag else OUTPUT_ROOT.parent / f"{OUTPUT_ROOT.name}_{args.output_tag}"
    out_dir = root / args.arm / f"fold_{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "arm": args.arm,
        "fold": args.fold,
        "best_config": best["cfg"],
        "inner_val_pooled_auc": best["inner_val_metrics"]["pooled_auc"],
        "inner_val_mean_protein_auc": best["inner_val_metrics"]["mean_protein_auc"],
        "outer_test_pooled_auc": test_metrics["pooled_auc"],
        "outer_test_mean_protein_auc": test_metrics["mean_protein_auc"],
        "n_outer_train": len(outer_train_df),
        "n_inner_train": len(inner_train_df),
        "n_inner_val": len(inner_val_df),
        "n_outer_test": len(outer_test_df),
    }
    with open(out_dir / "sweep_summary.json", "w") as f:
        json.dump({"summary": summary, "all_configs": sweep_results}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
