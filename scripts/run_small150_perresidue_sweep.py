#!/usr/bin/env python3
"""Per-residue counterpart of run_multihead_hparam_sweep.py, restricted to
D1's 150 shortest proteins (build_small_protein_token_embedding_cache.py).

Same leakage boundary as the pooled version (outer-test touched once, inner
split used for both early stopping and config selection), but here the
selection/reporting metric is MEAN-PER-PROTEIN AUC, not pooled AUC -- because
the whole point of this diagnostic is to test whether per-residue embeddings
(vs. the whole-sequence mean-pooling used elsewhere) recover above-chance
per-protein discrimination on the same proteins/folds/arm where the pooled-
MLP model was stuck at chance (see multihead_all_arms_pooled_auc_result).

Run run_multihead_hparam_sweep.py with --protein-subset-csv pointing at the
same small-150 protein list to get the pooled-MLP comparison point on
identical data.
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
from multihead_dataset import TokenMemmapCache, PerResidueProteinDataset, collate_batch_perresidue  # noqa: E402
from multihead_model import MultiHeadProteinCNN  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from train_multihead_combined import load_pool, safe_auc  # noqa: E402

CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_small150_token_cache_esm35m"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
SMALL_PROTEIN_LIST = REPO_ROOT / "datasets" / "proteingym_d1_small150_protein_ids.csv"
OUTPUT_ROOT = REPO_ROOT / "runs_multihead_sweep" / "proteingym_d1_small150_perresidue"

CANDIDATE_CONFIGS = [
    dict(lr=1e-3, weight_decay=1e-5, stem_channels=64, feature_dim=64, batch_size=64),
    dict(lr=3e-4, weight_decay=1e-4, stem_channels=64, feature_dim=64, batch_size=64),
    dict(lr=1e-3, weight_decay=1e-4, stem_channels=128, feature_dim=128, batch_size=32),
    dict(lr=3e-3, weight_decay=1e-5, stem_channels=32, feature_dim=32, batch_size=128),
    dict(lr=1e-4, weight_decay=1e-6, stem_channels=128, feature_dim=64, batch_size=64),
]


def compute_metrics_from_loader(model, loader, device) -> dict:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    all_probs, all_labels, all_pidx = [], [], []
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for x, lengths, protein_idx, labels in loader:
            x, lengths, protein_idx, labels = x.to(device), lengths.to(device), protein_idx.to(device), labels.to(device)
            logits = model(x, lengths, protein_idx)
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
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_batch_perresidue)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_batch_perresidue)

    model = MultiHeadProteinCNN(
        in_dim=in_dim, num_proteins=num_proteins, stem_out=cfg["stem_channels"], feature_dim=cfg["feature_dim"]
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()

    best_metric = float("-inf")
    best_state = None
    best_metrics = None
    epochs_since_improve = 0
    history = []

    for epoch in range(args.max_epochs):
        model.train()
        for x, lengths, protein_idx, labels in train_loader:
            x, lengths, protein_idx, labels = x.to(device), lengths.to(device), protein_idx.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, lengths, protein_idx), labels)
            loss.backward()
            optimizer.step()

        metrics = compute_metrics_from_loader(model, val_loader, device)
        history.append({"epoch": epoch, **metrics})

        # Selection metric is mean-per-protein AUC (not pooled) -- this
        # diagnostic exists specifically to test recovery of that metric.
        score = metrics["mean_protein_auc"]
        if not np.isnan(score) and score > best_metric + args.min_improvement:
            best_metric = score
            best_metrics = metrics
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= args.patience:
                break

    if best_state is None:
        best_state = model.state_dict()
        best_metrics = metrics
    model.load_state_dict(best_state)
    return {"model": model, "cfg": cfg, "inner_val_metrics": best_metrics, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["baseline", "single_mut"], required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-improvement", type=float, default=1e-4)
    parser.add_argument("--inner-val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    proteins = sorted(pd.read_csv(SMALL_PROTEIN_LIST)["protein_id"].astype(str).tolist())
    protein_to_idx = {p: i for i, p in enumerate(proteins)}

    cache = TokenMemmapCache(CACHE_DIR)
    print(f"[INFO] Loaded per-residue cache: {len(cache)} sequences, dim={cache.dim}")
    print(f"[INFO] Small-150 protein universe: {len(proteins)}")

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

    train_ds = PerResidueProteinDataset(inner_train_df, cache, protein_to_idx)
    val_ds = PerResidueProteinDataset(inner_val_df, cache, protein_to_idx)
    test_ds = PerResidueProteinDataset(outer_test_df, cache, protein_to_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    sweep_results = []
    best = None
    for i, cfg in enumerate(CANDIDATE_CONFIGS):
        print(f"[INFO] Config {i+1}/{len(CANDIDATE_CONFIGS)}: {cfg}", flush=True)
        result = train_one_config(cfg, train_ds, val_ds, cache.dim, len(protein_to_idx), device, args)
        m = result["inner_val_metrics"]
        print(f"  -> inner_val_mean_protein_auc={m['mean_protein_auc']:.4f}  inner_val_pooled_auc={m['pooled_auc']:.4f}  epochs={len(result['history'])}")
        sweep_results.append({"cfg": cfg, **m, "n_epochs": len(result["history"])})
        if best is None or (not np.isnan(m["mean_protein_auc"]) and m["mean_protein_auc"] > best["inner_val_metrics"]["mean_protein_auc"]):
            best = result

    print(f"[INFO] Best config: {best['cfg']} (inner_val_mean_protein_auc={best['inner_val_metrics']['mean_protein_auc']:.4f})")

    test_loader = DataLoader(test_ds, batch_size=best["cfg"]["batch_size"], shuffle=False, collate_fn=collate_batch_perresidue)
    test_metrics = compute_metrics_from_loader(best["model"], test_loader, device)

    out_dir = OUTPUT_ROOT / args.arm / f"fold_{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "arm": args.arm,
        "fold": args.fold,
        "best_config": best["cfg"],
        "inner_val_mean_protein_auc": best["inner_val_metrics"]["mean_protein_auc"],
        "inner_val_pooled_auc": best["inner_val_metrics"]["pooled_auc"],
        "outer_test_mean_protein_auc": test_metrics["mean_protein_auc"],
        "outer_test_pooled_auc": test_metrics["pooled_auc"],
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
