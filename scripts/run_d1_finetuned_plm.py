#!/usr/bin/env python3
"""Fine-tuned PLM baseline: fine-tune the PLM itself end-to-end on the labeled
D1 classification task, no augmentation at all -- checked against the
homolog-augmentation track (Track 2) and confirmed NOT to exist there (Track
2 either keeps ESM frozen + linear probe, or LoRA-adapts ESM on an UNLABELED
MLM objective, never backprops the classification loss into ESM's weights).

Architecture mirrors multihead_model.MultiHeadProteinMLP (shared trunk + a
lightweight per-protein head via embedding lookup) exactly, EXCEPT the input
to the trunk is no longer a precomputed, frozen pooled embedding -- it's a
live mean-pooled ESM2-35M representation computed with gradients enabled, so
the backbone itself updates on the classification loss. Baseline arm only
(no augmentation), one shared model across all D1 proteins (per-protein full
fine-tunes would mean 717 separate transformer trainings -- intractable).

Nested-style: inner-val carved from outer-train decides early stopping;
outer-test (this fold's held-out original rows) is touched once at the end.
No hyperparameter sweep (unlike run_multihead_hparam_sweep.py) -- fine-tuning
a transformer 5x per fold is too expensive for this baseline check; one
fixed, conservative fine-tuning LR is used instead.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
CALIBRATION_RESERVE = REPO_ROOT / "datasets" / "proteingym_clinical_calibration_reserve.csv"
OUTPUT_ROOT = REPO_ROOT / "runs_finetuned_plm" / "proteingym_d1"
WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


class SeqDataset(Dataset):
    def __init__(self, df: pd.DataFrame, protein_to_idx: dict[str, int]) -> None:
        self.seqs = df["seq_1"].astype(str).tolist()
        self.labels = df["Phenotype"].astype(np.float32).tolist()
        self.protein_idx = [protein_to_idx[p] for p in df["protein_id"].astype(str)]

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.labels[idx], self.protein_idx[idx]


def make_collate(alphabet, batch_converter, device, max_len: int = 1022):
    pad_idx = alphabet.padding_idx

    def collate(batch):
        seqs, labels, pidx = zip(*batch)
        # ESM2 has no hard length cap (rotary embeddings) but very long sequences
        # blow up memory/time quadratically under gradient tracking -- crop to a
        # fixed window like the D1 zero-shot script did for ESM-1v, centered on
        # the sequence (no single mutation site to center on here; whole-sequence
        # mean pooling, not position-specific scoring).
        cropped = []
        for s in seqs:
            if len(s) <= max_len:
                cropped.append(s)
            else:
                start = (len(s) - max_len) // 2
                cropped.append(s[start:start + max_len])
        _, _, tokens = batch_converter([("s", s) for s in cropped])
        tokens = tokens.to(device)
        mask = (tokens != pad_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
        labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
        pidx_t = torch.tensor(pidx, dtype=torch.long, device=device)
        return tokens, mask, pidx_t, labels_t

    return collate


class FinetunedPLMMultiHead(nn.Module):
    def __init__(self, backbone, repr_layer: int, esm_dim: int, num_proteins: int,
                 hidden_dim: int = 64, feature_dim: int = 64) -> None:
        super().__init__()
        self.backbone = backbone
        self.repr_layer = repr_layer
        self.fc1 = nn.Linear(esm_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_shared = nn.Linear(hidden_dim, feature_dim)
        self.head_weight = nn.Embedding(num_proteins, feature_dim)
        self.head_bias = nn.Embedding(num_proteins, 1)
        nn.init.zeros_(self.head_weight.weight)
        nn.init.zeros_(self.head_bias.weight)

    def pooled_embedding(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(tokens, repr_layers=[self.repr_layer], return_contacts=False)
        reps = out["representations"][self.repr_layer]  # (B, L, D)
        mask_f = mask.unsqueeze(-1).float()
        summed = (reps * mask_f).sum(dim=1)
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        return summed / counts

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, protein_idx: torch.Tensor) -> torch.Tensor:
        x = self.pooled_embedding(tokens, mask)
        h = torch.relu(self.fc1(x))
        h = torch.relu(self.fc2(h))
        feat = torch.relu(self.fc_shared(h))
        w = self.head_weight(protein_idx)
        b = self.head_bias(protein_idx).squeeze(-1)
        return (feat * w).sum(dim=1) + b


def compute_metrics(model, loader, device) -> dict:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    all_probs, all_labels, all_pidx = [], [], []
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for tokens, mask, pidx, labels in loader:
            logits = model(tokens, mask, pidx)
            total_loss += criterion(logits, labels).item()
            total_n += len(labels)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_pidx.extend(pidx.cpu().numpy().tolist())
    df = pd.DataFrame({"pidx": all_pidx, "label": all_labels, "prob": all_probs})
    aucs = [safe_auc(sub["label"].values, sub["prob"].values) for _, sub in df.groupby("pidx")]
    aucs = [a for a in aucs if not np.isnan(a)]
    return {
        "pooled_auc": safe_auc(np.array(all_labels), np.array(all_probs)),
        "mean_protein_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "pooled_loss": total_loss / max(total_n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-improvement", type=float, default=1e-3)
    parser.add_argument("--inner-val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protein-subset-csv", type=str, default=None)
    parser.add_argument("--output-tag", type=str, default=None)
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

    frames = [pd.read_csv(ORIG_DIR / f"{p}.csv", usecols=["Filename", "Phenotype", "seq_1", "protein_id", "is_val"]) for p in proteins]
    pool_df = pd.concat(frames, ignore_index=True)

    outer_train_df = pool_df[pool_df["is_val"] != args.fold].reset_index(drop=True)
    outer_test_df = pool_df[pool_df["is_val"] == args.fold].reset_index(drop=True)

    rng = np.random.default_rng(args.seed)
    n_inner_val = max(int(len(outer_train_df) * args.inner_val_fraction), 1)
    inner_val_idx = rng.choice(len(outer_train_df), size=n_inner_val, replace=False)
    is_inner_val = np.zeros(len(outer_train_df), dtype=bool)
    is_inner_val[inner_val_idx] = True
    inner_train_df = outer_train_df[~is_inner_val].reset_index(drop=True)
    inner_val_df = outer_train_df[is_inner_val].reset_index(drop=True)
    print(f"[INFO] outer_train={len(outer_train_df)} -> inner_train={len(inner_train_df)}, "
          f"inner_val={len(inner_val_df)}, outer_test={len(outer_test_df)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}", flush=True)

    import esm
    backbone, alphabet = esm.pretrained.load_model_and_alphabet_local(WEIGHTS)
    backbone = backbone.to(device)
    batch_converter = alphabet.get_batch_converter()
    repr_layer = backbone.num_layers
    esm_dim = backbone.embed_dim
    collate = make_collate(alphabet, batch_converter, device)

    train_ds = SeqDataset(inner_train_df, protein_to_idx)
    val_ds = SeqDataset(inner_val_df, protein_to_idx)
    test_ds = SeqDataset(outer_test_df, protein_to_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = FinetunedPLMMultiHead(backbone, repr_layer, esm_dim, len(protein_to_idx)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_auc, best_state, best_metrics, since_improve = float("-inf"), None, None, 0
    history = []
    t0 = time.time()
    for epoch in range(args.max_epochs):
        model.train()
        for tokens, mask, pidx, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(tokens, mask, pidx), labels)
            loss.backward()
            optimizer.step()

        metrics = compute_metrics(model, val_loader, device)
        elapsed = time.time() - t0
        print(f"[INFO] epoch={epoch} inner_val_pooled_auc={metrics['pooled_auc']:.4f} "
              f"inner_val_mean_protein_auc={metrics['mean_protein_auc']:.4f} elapsed={elapsed:.0f}s", flush=True)
        history.append({"epoch": epoch, **metrics, "elapsed_s": elapsed})

        if metrics["pooled_auc"] > best_auc + args.min_improvement:
            best_auc = metrics["pooled_auc"]
            best_metrics = metrics
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            since_improve = 0
        else:
            since_improve += 1
            if since_improve >= args.patience:
                print(f"[INFO] Early stopping at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    test_metrics = compute_metrics(model, test_loader, device)

    root = OUTPUT_ROOT if not args.output_tag else OUTPUT_ROOT.parent / f"{OUTPUT_ROOT.name}_{args.output_tag}"
    out_dir = root / f"fold_{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "fold": args.fold,
        "lr": args.lr,
        "inner_val_pooled_auc": best_metrics["pooled_auc"],
        "inner_val_mean_protein_auc": best_metrics["mean_protein_auc"],
        "outer_test_pooled_auc": test_metrics["pooled_auc"],
        "outer_test_mean_protein_auc": test_metrics["mean_protein_auc"],
        "n_outer_train": len(outer_train_df),
        "n_inner_train": len(inner_train_df),
        "n_inner_val": len(inner_val_df),
        "n_outer_test": len(outer_test_df),
        "n_epochs_run": len(history),
        "total_time_s": time.time() - t0,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"summary": summary, "history": history}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
