#!/usr/bin/env python3
"""Fine-tuned PLM baseline for BigTB: fine-tune ESM2-35M end-to-end on the
labeled resistance-classification task, no augmentation. One classifier per
drug (mirrors the existing per-drug design), multi-locus drugs get one
mean-pooled embedding per gene column, concatenated before the head.

Nested-style: inner-val from outer-train decides early stopping; this fold's
held-out isolates are touched once at the end. One fixed fine-tuning LR (no
sweep) -- same rationale as run_d1_finetuned_plm.py.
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
ORIG_DIR = REPO_ROOT / "datasets" / "original_filtered"
OUTPUT_ROOT = REPO_ROOT / "runs_finetuned_plm" / "bigtb"
WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"
DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]
MAX_LEN = 1022


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def crop(seq: str) -> str:
    if len(seq) <= MAX_LEN:
        return seq
    start = (len(seq) - MAX_LEN) // 2
    return seq[start:start + MAX_LEN]


class IsolateDataset(Dataset):
    def __init__(self, df: pd.DataFrame, seq_cols: list[str]) -> None:
        self.rows = df[seq_cols].applymap(lambda s: crop(str(s)) if isinstance(s, str) else "").values.tolist()
        self.labels = df["Phenotype"].astype(np.float32).tolist()
        self.seq_cols = seq_cols

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        return self.rows[idx], self.labels[idx]


def make_collate(alphabet, batch_converter, device, n_loci: int):
    pad_idx = alphabet.padding_idx

    def collate(batch):
        rows, labels = zip(*batch)
        per_locus_tokens, per_locus_masks = [], []
        for locus_i in range(n_loci):
            seqs = [r[locus_i] for r in rows]
            _, _, tokens = batch_converter([("s", s) for s in seqs])
            tokens = tokens.to(device)
            mask = (tokens != pad_idx) & (tokens != alphabet.cls_idx) & (tokens != alphabet.eos_idx)
            per_locus_tokens.append(tokens)
            per_locus_masks.append(mask)
        labels_t = torch.tensor(labels, dtype=torch.float32, device=device)
        return per_locus_tokens, per_locus_masks, labels_t

    return collate


class FinetunedPLMDrugHead(nn.Module):
    def __init__(self, backbone, repr_layer: int, esm_dim: int, n_loci: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.backbone = backbone
        self.repr_layer = repr_layer
        self.fc1 = nn.Linear(esm_dim * n_loci, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def pooled(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(tokens, repr_layers=[self.repr_layer], return_contacts=False)
        reps = out["representations"][self.repr_layer]
        mask_f = mask.unsqueeze(-1).float()
        return (reps * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

    def forward(self, per_locus_tokens, per_locus_masks) -> torch.Tensor:
        feats = [self.pooled(t, m) for t, m in zip(per_locus_tokens, per_locus_masks)]
        x = torch.cat(feats, dim=1)
        h = torch.relu(self.fc1(x))
        return self.fc2(h).squeeze(-1)


def compute_metrics(model, loader) -> dict:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    all_probs, all_labels = [], []
    total_loss, total_n = 0.0, 0
    with torch.no_grad():
        for per_locus_tokens, per_locus_masks, labels in loader:
            logits = model(per_locus_tokens, per_locus_masks)
            total_loss += criterion(logits, labels).item()
            total_n += len(labels)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    return {
        "val_auc": safe_auc(np.array(all_labels), np.array(all_probs)),
        "loss": total_loss / max(total_n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug", choices=DRUGS, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-improvement", type=float, default=1e-3)
    parser.add_argument("--inner-val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(ORIG_DIR / f"{args.drug}.csv")
    seq_cols = sorted(c for c in df.columns if c.startswith("seq_"))

    outer_train_df = df[df["is_val"] != args.fold].reset_index(drop=True)
    outer_test_df = df[df["is_val"] == args.fold].reset_index(drop=True)

    rng = np.random.default_rng(args.seed)
    n_inner_val = max(int(len(outer_train_df) * args.inner_val_fraction), 1)
    inner_val_idx = rng.choice(len(outer_train_df), size=n_inner_val, replace=False)
    is_inner_val = np.zeros(len(outer_train_df), dtype=bool)
    is_inner_val[inner_val_idx] = True
    inner_train_df = outer_train_df[~is_inner_val].reset_index(drop=True)
    inner_val_df = outer_train_df[is_inner_val].reset_index(drop=True)
    print(f"[INFO] {args.drug} fold={args.fold} loci={seq_cols} outer_train={len(outer_train_df)} -> "
          f"inner_train={len(inner_train_df)}, inner_val={len(inner_val_df)}, outer_test={len(outer_test_df)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import esm
    backbone, alphabet = esm.pretrained.load_model_and_alphabet_local(WEIGHTS)
    backbone = backbone.to(device)
    batch_converter = alphabet.get_batch_converter()
    repr_layer, esm_dim = backbone.num_layers, backbone.embed_dim
    collate = make_collate(alphabet, batch_converter, device, len(seq_cols))

    train_loader = DataLoader(IsolateDataset(inner_train_df, seq_cols), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(IsolateDataset(inner_val_df, seq_cols), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(IsolateDataset(outer_test_df, seq_cols), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = FinetunedPLMDrugHead(backbone, repr_layer, esm_dim, len(seq_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_auc, best_state, best_metrics, since_improve = float("-inf"), None, None, 0
    history = []
    t0 = time.time()
    for epoch in range(args.max_epochs):
        model.train()
        for per_locus_tokens, per_locus_masks, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(per_locus_tokens, per_locus_masks), labels)
            loss.backward()
            optimizer.step()

        metrics = compute_metrics(model, val_loader)
        elapsed = time.time() - t0
        print(f"[INFO] epoch={epoch} inner_val_auc={metrics['val_auc']:.4f} elapsed={elapsed:.0f}s", flush=True)
        history.append({"epoch": epoch, **metrics, "elapsed_s": elapsed})

        if metrics["val_auc"] > best_auc + args.min_improvement:
            best_auc, best_metrics = metrics["val_auc"], metrics
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            since_improve = 0
        else:
            since_improve += 1
            if since_improve >= args.patience:
                print(f"[INFO] Early stopping at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    test_metrics = compute_metrics(model, test_loader)

    out_dir = OUTPUT_ROOT / args.drug / f"val_{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "drug": args.drug, "fold": args.fold, "lr": args.lr,
        "inner_val_auc": best_metrics["val_auc"],
        "val_auc": test_metrics["val_auc"],
        "n_outer_train": len(outer_train_df), "n_inner_train": len(inner_train_df),
        "n_inner_val": len(inner_val_df), "n_outer_test": len(outer_test_df),
        "n_epochs_run": len(history), "total_time_s": time.time() - t0,
    }
    with open(out_dir / "final_results.json", "w") as f:
        json.dump({"summary": summary, "history": history}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
