"""Linear probe on ESM2-35M embeddings for BigTB, as a counterpart to the ProteinGym probe.

Computes mean-pooled ESM2-35M embeddings for the 2,761 unique original sequences across the
8 drugs, then fits a logistic regression per drug using the existing is_val folds.

Reported metric is per-drug AUC, matching the benchmark's unit of analysis. The audited CNN
scores 0.693 under nested CV; zero-shot LLR is WEAKER than trained models on this benchmark,
unlike ProteinGym.
"""
import glob
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIG = os.path.join(REPO, "datasets", "original_filtered")
WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"


def embed_all(seqs, device, batch_tokens=8192):
    import esm
    model, alphabet = esm.pretrained.load_model_and_alphabet(WEIGHTS)
    model = model.to(device).eval()
    bc = alphabet.get_batch_converter()
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))   # longest first
    out = [None] * len(seqs)
    batch, ntok = [], 0
    def flush(batch):
        if not batch:
            return
        _, _, toks = bc([(str(i), seqs[i]) for i in batch])
        toks = toks.to(device)
        with torch.no_grad():
            rep = model(toks, repr_layers=[12])["representations"][12]
        for row, i in enumerate(batch):
            L = len(seqs[i])
            out[i] = rep[row, 1:L + 1].mean(0).float().cpu().numpy()   # drop BOS, mean-pool
    for i in order:
        L = len(seqs[i]) + 2
        if batch and ntok + L > batch_tokens:
            flush(batch); batch, ntok = [], 0
        batch.append(i); ntok += L
    flush(batch)
    return np.stack(out)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    files = sorted(glob.glob(f"{ORIG}/*.csv"))
    uniq = {}
    for f in files:
        d = pd.read_csv(f)
        col = [c for c in d.columns if c.startswith("seq_")][0]
        for s in d[col].astype(str):
            uniq.setdefault(s, len(uniq))
    seqs = [None] * len(uniq)
    for s, i in uniq.items():
        seqs[i] = s
    print(f"unique sequences: {len(seqs)}")

    E = embed_all(seqs, device)
    print(f"embeddings: {E.shape}")

    rows = []
    for f in files:
        drug = os.path.basename(f).replace(".csv", "")
        d = pd.read_csv(f)
        col = [c for c in d.columns if c.startswith("seq_")][0]
        X = np.stack([E[uniq[s]] for s in d[col].astype(str)])
        y = d.Phenotype.to_numpy()
        folds = d.is_val.to_numpy()
        scores = np.full(len(y), np.nan)
        for fo in np.unique(folds):
            tr, te = folds != fo, folds == fo
            if len(np.unique(y[tr])) < 2 or tr.sum() < 10:
                continue
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(X[tr]), y[tr])
            scores[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        ok = ~np.isnan(scores)
        auc = (roc_auc_score(y[ok], scores[ok])
               if ok.sum() >= 10 and len(np.unique(y[ok])) > 1 else float("nan"))
        rows.append({"drug": drug, "n": len(d), "n_uniq_seq": d[col].nunique(),
                     "pos_rate": float(y.mean()), "auc": auc})
        print(f"  {drug:<16} n={len(d):>5} uniq={d[col].nunique():>5} AUC={auc:.4f}")

    r = pd.DataFrame(rows)
    print(f"\nmean per-drug AUC (ESM2-35M + logreg): {r.auc.mean():.4f}")
    print("reference: audited one-hot CNN under nested CV = 0.693")
    out = os.path.join(REPO, "runs_nested_cv", "bigtb_esm_probe.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r.to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
