#!/usr/bin/env python3
"""Production LLR (masked-marginal) scoring for BigTB augmented pools.

Replaces score_pppl_chunks.py's whole-sequence PPPL with the Meier et al. 2021
masked-marginal method: for each mutated position, mask ONLY that position in
the parent sequence and read log P(mutant aa) - log P(wildtype aa) from a
single forward pass. ~100-400x cheaper per row than PPPL (one forward pass per
mutation instead of one per residue position), validated against PPPL on a
levofloxacin sample (Spearman rho=-0.80, correct-direction agreement).

For multi-mutation rows (multi-locus drugs, one mutation per locus under
--single-mutation-only), llr_sum is the sum of per-locus LLRs and llr_mean is
their average -- mirroring how PPPL_mean averaged per-locus PPPL before.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"
DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]


def find_mutations(parent_seq: str, mut_seq: str) -> list[tuple[int, str, str]]:
    if len(parent_seq) != len(mut_seq):
        return []
    return [(i, wt, mt) for i, (wt, mt) in enumerate(zip(parent_seq, mut_seq)) if wt != mt]


def score_drug(drug: str, model, alphabet, batch_converter, device, out_dir: Path) -> None:
    orig_df = pd.read_csv(REPO_ROOT / "datasets" / "original_filtered" / f"{drug}.csv")
    aug_df = pd.read_csv(REPO_ROOT / "datasets" / "augmented_1" / f"{drug}_augmented.csv")
    seq_cols = [c for c in orig_df.columns if c.startswith("seq_")]
    parent_by_filename = orig_df.set_index("Filename")

    llr_sums, llr_means, n_muts = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for row_idx, row in aug_df.iterrows():
            if row["aug_mutations"] == 0:
                llr_sums.append(None)
                llr_means.append(None)
                n_muts.append(0)
                continue
            parent_row = parent_by_filename.loc[row["Filename"]]
            row_llrs = []
            for col in seq_cols:
                parent_seq = parent_row[col]
                mut_seq = row[col]
                if not isinstance(parent_seq, str) or not isinstance(mut_seq, str):
                    continue
                for pos, wt_aa, mut_aa in find_mutations(parent_seq, mut_seq):
                    _, _, tokens = batch_converter([("seq", parent_seq)])
                    tokens = tokens.to(device)
                    masked = tokens.clone()
                    masked[0, pos + 1] = alphabet.mask_idx
                    logits = model(masked, repr_layers=[], return_contacts=False)["logits"]
                    log_probs = torch.log_softmax(logits[0, pos + 1], dim=-1)
                    wt_idx = alphabet.get_idx(wt_aa)
                    mut_idx = alphabet.get_idx(mut_aa)
                    row_llrs.append((log_probs[mut_idx] - log_probs[wt_idx]).item())
            llr_sums.append(sum(row_llrs) if row_llrs else None)
            llr_means.append((sum(row_llrs) / len(row_llrs)) if row_llrs else None)
            n_muts.append(len(row_llrs))
            if (row_idx + 1) % 500 == 0:
                elapsed = time.time() - t0
                print(f"[{drug}] {row_idx + 1}/{len(aug_df)} rows, {elapsed:.1f}s elapsed", flush=True)

    aug_df["llr_sum"] = llr_sums
    aug_df["llr_mean"] = llr_means
    aug_df["llr_n_mutations"] = n_muts

    out_path = out_dir / f"{drug}_augmented.csv"
    aug_df.to_csv(out_path, index=False)
    elapsed = time.time() - t0
    n_scored = sum(1 for v in llr_means if v is not None)
    print(f"[{drug}] DONE: {n_scored} rows scored in {elapsed:.1f}s ({elapsed / max(n_scored, 1):.3f} s/row) -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "datasets" / "augmented_1_llr")
    parser.add_argument("--drugs", nargs="*", default=DRUGS)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    import esm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(LOCAL_WEIGHTS)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    for drug in args.drugs:
        score_drug(drug, model, alphabet, batch_converter, device, args.out_dir)


if __name__ == "__main__":
    main()
