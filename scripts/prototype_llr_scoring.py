#!/usr/bin/env python3
"""Prototype: LLR (masked-marginal) scoring vs PPPL, on a small BigTB sample.

For each augmented row, diffs it against its parent (original) sequence to find
the mutated position(s), masks ONLY that position in the PARENT sequence, and
reads log P(mutant aa) - log P(wildtype aa) from a single forward pass -- the
masked-marginal method from Meier et al. 2021, already cited in the paper.

Compares LLR against the already-computed PPPL norm_score for the same rows
(correlation, not exact agreement expected -- different metrics) and reports
wall-clock time to confirm the expected speedup.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"
DRUG = "levofloxacin"
NUM_ROWS = 50


def find_mutations(parent_seq: str, mut_seq: str) -> list[tuple[int, str, str]]:
    """Return [(position, wt_aa, mut_aa), ...] for all differing positions."""
    if len(parent_seq) != len(mut_seq):
        return []
    return [
        (i, wt, mt)
        for i, (wt, mt) in enumerate(zip(parent_seq, mut_seq))
        if wt != mt
    ]


def main() -> None:
    import esm

    orig_df = pd.read_csv(REPO_ROOT / "datasets" / "original_filtered" / f"{DRUG}.csv")
    aug_df = pd.read_csv(REPO_ROOT / "datasets" / "augmented_1" / f"{DRUG}_augmented.csv")
    seq_cols = [c for c in orig_df.columns if c.startswith("seq_")]

    aug_sample = aug_df[aug_df["aug_mutations"] > 0].head(NUM_ROWS).reset_index(drop=True)
    parent_by_filename = orig_df.set_index("Filename")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(LOCAL_WEIGHTS)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    results = []
    t0 = time.time()
    with torch.no_grad():
        for _, row in aug_sample.iterrows():
            parent_row = parent_by_filename.loc[row["Filename"]]
            row_llrs = []
            for col in seq_cols:
                parent_seq = parent_row[col]
                mut_seq = row[col]
                if not isinstance(parent_seq, str) or not isinstance(mut_seq, str):
                    continue
                mutations = find_mutations(parent_seq, mut_seq)
                for pos, wt_aa, mut_aa in mutations:
                    _, _, tokens = batch_converter([("seq", parent_seq)])
                    tokens = tokens.to(device)
                    masked = tokens.clone()
                    masked[0, pos + 1] = alphabet.mask_idx  # +1 for BOS token
                    logits = model(masked, repr_layers=[], return_contacts=False)["logits"]
                    log_probs = torch.log_softmax(logits[0, pos + 1], dim=-1)
                    wt_idx = alphabet.get_idx(wt_aa)
                    mut_idx = alphabet.get_idx(mut_aa)
                    llr = (log_probs[mut_idx] - log_probs[wt_idx]).item()
                    row_llrs.append(llr)
            results.append({
                "Filename": row["Filename"],
                "norm_score_pppl": row["norm_score"],
                "n_mutations": len(row_llrs),
                "llr_sum": sum(row_llrs) if row_llrs else None,
                "llr_mean": (sum(row_llrs) / len(row_llrs)) if row_llrs else None,
            })
    elapsed = time.time() - t0

    out_df = pd.DataFrame(results)
    out_csv = REPO_ROOT / "datasets" / "llr_prototype_levofloxacin.csv"
    out_df.to_csv(out_csv, index=False)

    valid = out_df.dropna(subset=["llr_mean"])
    corr = valid["norm_score_pppl"].corr(valid["llr_mean"], method="spearman") if len(valid) > 2 else float("nan")

    print(f"[INFO] Scored {len(aug_sample)} rows in {elapsed:.1f}s ({elapsed/len(aug_sample):.3f} s/row)")
    print(f"[INFO] Spearman corr(PPPL norm_score, LLR mean): {corr:.4f}")
    print(f"[INFO] Wrote {out_csv}")
    print(valid[["Filename", "norm_score_pppl", "llr_mean"]].head(10).to_string())


if __name__ == "__main__":
    main()
