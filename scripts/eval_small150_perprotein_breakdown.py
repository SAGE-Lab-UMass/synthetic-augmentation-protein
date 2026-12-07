#!/usr/bin/env python3
"""Retrain the already-selected winning config (from the small-150 fold-0
sweeps) for both multi-head architectures, and dump per-protein outer-test
AUC + test-set size -- needed to compare against the per-protein fixed-epoch
model on a subset filtered to proteins with enough test rows to trust AUC.

Not a new sweep: hyperparameters are frozen at what run_multihead_hparam_sweep.py
/ run_small150_perresidue_sweep.py already selected on inner-val, so this does
not touch outer-test more than once per architecture.
"""

from __future__ import annotations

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
from multihead_dataset import (  # noqa: E402
    PooledEmbeddingCache, PooledProteinDataset, collate_batch,
    TokenMemmapCache, PerResidueProteinDataset, collate_batch_perresidue,
)
from multihead_model import MultiHeadProteinMLP, MultiHeadProteinCNN  # noqa: E402

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from train_multihead_combined import load_pool, safe_auc  # noqa: E402

POOLED_CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_pooled_cache_esm35m"
PERRES_CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_small150_token_cache_esm35m"
SMALL_PROTEIN_LIST = REPO_ROOT / "datasets" / "proteingym_d1_small150_protein_ids.csv"
ARM = "baseline"
FOLD = 0
SEED = 42
MAX_EPOCHS = 100
PATIENCE = 10
MIN_IMPROVEMENT = 1e-4
INNER_VAL_FRACTION = 0.15

POOLED_CFG = dict(lr=1e-4, weight_decay=1e-6, hidden_dim=128, feature_dim=64, batch_size=256)
PERRES_CFG = dict(lr=3e-3, weight_decay=1e-5, stem_channels=32, feature_dim=32, batch_size=128)


def make_split(proteins):
    protein_to_idx = {p: i for i, p in enumerate(proteins)}
    pool_df = load_pool(ARM, proteins)
    outer_train_df = pool_df[pool_df["is_val"] != FOLD].reset_index(drop=True)
    outer_test_df = pool_df[(pool_df["is_val"] == FOLD) & (pool_df["source"] == "original")].reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    n_inner_val = max(int(len(outer_train_df) * INNER_VAL_FRACTION), 1)
    inner_val_idx = rng.choice(len(outer_train_df), size=n_inner_val, replace=False)
    is_inner_val = np.zeros(len(outer_train_df), dtype=bool)
    is_inner_val[inner_val_idx] = True
    inner_train_df = outer_train_df[~is_inner_val].reset_index(drop=True)
    inner_val_df = outer_train_df[is_inner_val].reset_index(drop=True)
    return protein_to_idx, inner_train_df, inner_val_df, outer_test_df


def per_protein_breakdown(probs, labels, pidx, idx_to_protein):
    df = pd.DataFrame({"pidx": pidx, "label": labels, "prob": probs})
    rows = []
    for p, sub in df.groupby("pidx"):
        auc = safe_auc(sub["label"].values, sub["prob"].values)
        rows.append({"protein_id": idx_to_protein[p], "n_test": len(sub), "auc": auc})
    return pd.DataFrame(rows)


def run_pooled():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    proteins = sorted(pd.read_csv(SMALL_PROTEIN_LIST)["protein_id"].astype(str).tolist())
    protein_to_idx, inner_train_df, inner_val_df, outer_test_df = make_split(proteins)
    idx_to_protein = {v: k for k, v in protein_to_idx.items()}

    cache = PooledEmbeddingCache(POOLED_CACHE_DIR)
    train_ds = PooledProteinDataset(inner_train_df, cache, protein_to_idx)
    val_ds = PooledProteinDataset(inner_val_df, cache, protein_to_idx)
    test_ds = PooledProteinDataset(outer_test_df, cache, protein_to_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = POOLED_CFG
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_batch)

    model = MultiHeadProteinMLP(in_dim=cache.dim, num_proteins=len(protein_to_idx),
                                 hidden_dim=cfg["hidden_dim"], feature_dim=cfg["feature_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()

    def eval_loader(loader):
        model.eval()
        all_probs, all_labels, all_pidx = [], [], []
        with torch.no_grad():
            for x, pidx, labels in loader:
                x, pidx = x.to(device), pidx.to(device)
                probs = torch.sigmoid(model(x, pidx)).cpu().numpy()
                all_probs.extend(probs.tolist())
                all_labels.extend(labels.numpy().tolist())
                all_pidx.extend(pidx.cpu().numpy().tolist())
        return np.array(all_probs), np.array(all_labels), np.array(all_pidx)

    best_score, best_state, epochs_since = float("-inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for x, pidx, labels in train_loader:
            x, pidx, labels = x.to(device), pidx.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, pidx), labels)
            loss.backward()
            optimizer.step()
        probs, labels, pidx = eval_loader(val_loader)
        score = safe_auc(labels, probs)
        if score > best_score + MIN_IMPROVEMENT:
            best_score, best_state, epochs_since = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            epochs_since += 1
            if epochs_since >= PATIENCE:
                break

    model.load_state_dict(best_state)
    probs, labels, pidx = eval_loader(test_loader)
    return per_protein_breakdown(probs, labels, pidx, idx_to_protein)


def run_perresidue():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    proteins = sorted(pd.read_csv(SMALL_PROTEIN_LIST)["protein_id"].astype(str).tolist())
    protein_to_idx, inner_train_df, inner_val_df, outer_test_df = make_split(proteins)
    idx_to_protein = {v: k for k, v in protein_to_idx.items()}

    cache = TokenMemmapCache(PERRES_CACHE_DIR)
    train_ds = PerResidueProteinDataset(inner_train_df, cache, protein_to_idx)
    val_ds = PerResidueProteinDataset(inner_val_df, cache, protein_to_idx)
    test_ds = PerResidueProteinDataset(outer_test_df, cache, protein_to_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PERRES_CFG
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_batch_perresidue)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_batch_perresidue)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_batch_perresidue)

    model = MultiHeadProteinCNN(in_dim=cache.dim, num_proteins=len(protein_to_idx),
                                 stem_out=cfg["stem_channels"], feature_dim=cfg["feature_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()

    def eval_loader(loader):
        model.eval()
        all_probs, all_labels, all_pidx = [], [], []
        with torch.no_grad():
            for x, lengths, pidx, labels in loader:
                x, lengths, pidx = x.to(device), lengths.to(device), pidx.to(device)
                probs = torch.sigmoid(model(x, lengths, pidx)).cpu().numpy()
                all_probs.extend(probs.tolist())
                all_labels.extend(labels.numpy().tolist())
                all_pidx.extend(pidx.cpu().numpy().tolist())
        return np.array(all_probs), np.array(all_labels), np.array(all_pidx)

    best_score, best_state, epochs_since = float("-inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for x, lengths, pidx, labels in train_loader:
            x, lengths, pidx, labels = x.to(device), lengths.to(device), pidx.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x, lengths, pidx), labels)
            loss.backward()
            optimizer.step()
        probs, labels, pidx = eval_loader(val_loader)
        score_df = per_protein_breakdown(probs, labels, pidx, idx_to_protein)
        score = score_df["auc"].dropna().mean()
        if score > best_score + MIN_IMPROVEMENT:
            best_score, best_state, epochs_since = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            epochs_since += 1
            if epochs_since >= PATIENCE:
                break

    model.load_state_dict(best_state)
    probs, labels, pidx = eval_loader(test_loader)
    return per_protein_breakdown(probs, labels, pidx, idx_to_protein)


def main():
    print("[INFO] Running pooled-MLP...", flush=True)
    pooled_df = run_pooled()
    pooled_df.to_csv(REPO_ROOT / "scripts" / "small150_pooled_perprotein_breakdown.csv", index=False)
    print(f"[INFO] pooled-MLP mean-per-protein AUC (all 150): {pooled_df['auc'].dropna().mean():.4f}")

    print("[INFO] Running per-residue CNN...", flush=True)
    perres_df = run_perresidue()
    perres_df.to_csv(REPO_ROOT / "scripts" / "small150_perres_perprotein_breakdown.csv", index=False)
    print(f"[INFO] per-residue CNN mean-per-protein AUC (all 150): {perres_df['auc'].dropna().mean():.4f}")


if __name__ == "__main__":
    main()
