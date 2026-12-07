#!/usr/bin/env python3
"""Train the combined multi-head model (shared MLP trunk + per-protein linear
heads) on pooled D1 ProteinGym clinical data.

Outer fold structure reuses the existing per-row `is_val` (0-4) column already
present in every original/augmented CSV -- the same fold assignment used by
the earlier per-protein fixed-epoch and nested-CV runs, so results here are
directly comparable to those.

Unlike the per-protein runs, the pooled model does NOT need nested CV for its
stopping decision: pooling removes the small-sample problem nested CV was
built to solve (that was specific to training one model per protein on as few
as 10 rows). Instead, a single global inner train/val split (carved out of
the outer-training pool) is enough to make early stopping statistically
sound, since the pool has tens of thousands of rows regardless of arm.

Evaluation matches the ProteinGym clinical_supervised leaderboard convention:
mean of per-protein AUC on the held-out original (non-augmented) test rows,
not the pooled/micro-average AUC.

Arms: "baseline" (original rows only) and "single_mut" (original + augmented
single-mutation rows) -- the only two arms whose sequences are already in the
pooled embedding cache (build_proteingym_d1_pooled_embedding_cache.py cached
every seq_1 appearing in proteingym_clinical_all_augmented, which is a
superset of proteingym_clinical_all_original). Other arms need their own
augmented pools cached before they can be added here.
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

CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_pooled_cache_esm35m"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
CALIBRATION_RESERVE = REPO_ROOT / "datasets" / "proteingym_clinical_calibration_reserve.csv"
OUTPUT_ROOT = REPO_ROOT / "runs_multihead" / "proteingym_d1"

# All 5 non-baseline arms' augmented sequences are subsets of single_mut's
# pool (verified 2026-08-29), so all of them are already covered by the
# pooled embedding cache built from proteingym_clinical_all_augmented -- no
# extra caching needed.
AUG_DIRS = {
    "single_mut": REPO_ROOT / "datasets" / "proteingym_clinical_all_augmented",
    "equal_step_baseline": REPO_ROOT / "datasets" / "proteingym_clinical_all_equal_step",
    "mut1_llr_top50": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr_top50",
    "mut1_llr0": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr0",
    "mut1_llr_random50": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr_random50",
}


def load_pool(arm: str, proteins: list[str]) -> pd.DataFrame:
    orig_frames = []
    for pid in proteins:
        df = pd.read_csv(ORIG_DIR / f"{pid}.csv", usecols=["Filename", "Phenotype", "seq_1", "protein_id", "is_val"])
        orig_frames.append(df)
    orig_df = pd.concat(orig_frames, ignore_index=True)
    orig_df["source"] = "original"

    if arm == "baseline":
        return orig_df

    if arm in AUG_DIRS:
        aug_dir = AUG_DIRS[arm]
        aug_frames = []
        for pid in proteins:
            path = aug_dir / f"{pid}_augmented.csv"
            df = pd.read_csv(path, usecols=["Filename", "Phenotype", "seq_1", "aug_mutations", "is_val"])
            df = df[df["aug_mutations"] == 1].drop(columns=["aug_mutations"])
            df["protein_id"] = pid
            aug_frames.append(df)
        aug_df = pd.concat(aug_frames, ignore_index=True)
        aug_df["source"] = "augmented"
        return pd.concat([orig_df, aug_df], ignore_index=True)

    raise ValueError(f"Unknown arm: {arm}")


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def run_fold(arm: str, fold: int, proteins: list[str], protein_to_idx: dict[str, int], cache: PooledEmbeddingCache, args) -> dict:
    pool_df = load_pool(arm, proteins)

    train_df = pool_df[pool_df["is_val"] != fold].reset_index(drop=True)
    test_df = pool_df[(pool_df["is_val"] == fold) & (pool_df["source"] == "original")].reset_index(drop=True)

    rng = np.random.default_rng(args.seed)
    n_inner_val = max(int(len(train_df) * args.inner_val_fraction), 1)
    inner_val_idx = rng.choice(len(train_df), size=n_inner_val, replace=False)
    is_inner_val = np.zeros(len(train_df), dtype=bool)
    is_inner_val[inner_val_idx] = True
    inner_train_df = train_df[~is_inner_val].reset_index(drop=True)
    inner_val_df = train_df[is_inner_val].reset_index(drop=True)

    train_ds = PooledProteinDataset(inner_train_df, cache, protein_to_idx)
    val_ds = PooledProteinDataset(inner_val_df, cache, protein_to_idx)
    test_ds = PooledProteinDataset(test_df, cache, protein_to_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiHeadProteinMLP(
        in_dim=cache.dim,
        num_proteins=len(protein_to_idx),
        hidden_dim=args.hidden_dim,
        feature_dim=args.feature_dim,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_since_improve = 0
    history = []

    for epoch in range(args.max_epochs):
        model.train()
        for x, protein_idx, labels in train_loader:
            x, protein_idx, labels = x.to(device), protein_idx.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(x, protein_idx)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, protein_idx, labels in val_loader:
                x, protein_idx, labels = x.to(device), protein_idx.to(device), labels.to(device)
                logits = model(x, protein_idx)
                val_losses.append(criterion(logits, labels).item() * len(labels))
        val_loss = sum(val_losses) / len(val_ds)
        history.append({"epoch": epoch, "val_loss": val_loss})

        if val_loss < best_val_loss - args.min_improvement:
            best_val_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= args.patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    all_logits, all_labels, all_protein_ids = [], [], []
    with torch.no_grad():
        for (x, protein_idx, labels), protein_ids in zip(test_loader, _chunks(test_df["protein_id"].tolist(), args.batch_size)):
            x, protein_idx = x.to(device), protein_idx.to(device)
            logits = model(x, protein_idx).cpu().numpy()
            all_logits.extend(logits.tolist())
            all_labels.extend(labels.numpy().tolist())
            all_protein_ids.extend(protein_ids)

    pred_df = pd.DataFrame({"protein_id": all_protein_ids, "label": all_labels, "logit": all_logits})
    pred_df["prob"] = 1 / (1 + np.exp(-pred_df["logit"]))

    per_protein_auc = {}
    for pid, sub in pred_df.groupby("protein_id"):
        per_protein_auc[pid] = safe_auc(sub["label"].values, sub["prob"].values)
    valid_aucs = [v for v in per_protein_auc.values() if not np.isnan(v)]
    mean_protein_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    pooled_auc = safe_auc(pred_df["label"].values, pred_df["prob"].values)

    out_dir = OUTPUT_ROOT / arm / f"fold_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    result = {
        "arm": arm,
        "fold": fold,
        "n_train": len(inner_train_df),
        "n_inner_val": len(inner_val_df),
        "n_test": len(test_df),
        "n_proteins_evaluated": len(per_protein_auc),
        "n_proteins_valid_auc": len(valid_aucs),
        "mean_protein_auc": mean_protein_auc,
        "pooled_auc": pooled_auc,
        "best_val_loss": best_val_loss,
        "n_epochs_trained": len(history),
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump({"summary": result, "per_protein_auc": per_protein_auc, "history": history}, f, indent=2)
    return result


def _chunks(lst: list, n: int):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["baseline", "single_mut", "equal_step_baseline", "mut1_llr_top50", "mut1_llr0", "mut1_llr_random50"], required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-improvement", type=float, default=1e-4)
    parser.add_argument("--inner-val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    all_proteins = sorted(p.stem for p in ORIG_DIR.glob("*.csv"))
    reserved = set(pd.read_csv(CALIBRATION_RESERVE)["protein_id"].astype(str)) if CALIBRATION_RESERVE.exists() else set()
    proteins = [p for p in all_proteins if p not in reserved]
    protein_to_idx = {p: i for i, p in enumerate(proteins)}

    cache = PooledEmbeddingCache(CACHE_DIR)
    print(f"[INFO] Loaded pooled cache: {len(cache)} sequences, dim={cache.dim}")
    print(f"[INFO] Proteins in universe: {len(proteins)}")

    result = run_fold(args.arm, args.fold, proteins, protein_to_idx, cache, args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
