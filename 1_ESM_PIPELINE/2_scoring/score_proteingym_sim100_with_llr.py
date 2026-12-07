#!/usr/bin/env python3
"""LLR (masked-marginal) scoring for the ProteinGym similarity100 panel's
own single_mut candidate pool -- NOT the full D1 clinical set's LLR pool
(datasets/proteingym_clinical_all_llr), which uses a different, much larger
candidate-generation methodology (~10 candidates/row vs. this panel's 1
candidate/row) and would not be a like-for-like base pool for this panel's
existing PPPL-filtered arms (mut1_0p01, mut1_top50).

Adapted from score_proteingym_clinical_with_llr.py with only the
input/output directories changed to this panel's own
(datasets/proteingym_mtb_similarity100_within5_original /
_augmented) -- same masked-marginal method (Meier et al. 2021), same
ESM2-35M weights, unchanged scoring logic.

Scores this panel's existing single_mut pool (100 proteins x ~1 candidate
per original row), so the resulting mut1_llr_* arms are filtered from the
SAME base candidates as single_mut/mut1_0p01/mut1_top50, just ranked by
LLR instead of PPPL.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"
INPUT_ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_original"
DEFAULT_INPUT_AUG_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_augmented"


def find_mutations(parent_seq: str, mut_seq: str) -> list[tuple[int, str, str]]:
    if len(parent_seq) != len(mut_seq):
        return []
    return [(i, wt, mt) for i, (wt, mt) in enumerate(zip(parent_seq, mut_seq)) if wt != mt]


def score_protein(protein_id: str, model, alphabet, batch_converter, device, aug_dir: Path, out_dir: Path) -> int:
    orig_df = pd.read_csv(INPUT_ORIG_DIR / f"{protein_id}.csv")
    aug_df = pd.read_csv(aug_dir / f"{protein_id}_augmented.csv")
    parent_by_filename = orig_df.set_index("Filename")

    llr_means = []
    with torch.no_grad():
        for _, row in aug_df.iterrows():
            if row["aug_mutations"] == 0:
                llr_means.append(None)
                continue
            parent_seq = parent_by_filename.loc[row["Filename"], "seq_1"]
            mut_seq = row["seq_1"]
            mutations = find_mutations(parent_seq, mut_seq)
            if not mutations:
                llr_means.append(None)
                continue
            row_llrs = []
            for pos, wt_aa, mut_aa in mutations:
                _, _, tokens = batch_converter([("seq", parent_seq)])
                tokens = tokens.to(device)
                masked = tokens.clone()
                masked[0, pos + 1] = alphabet.mask_idx
                logits = model(masked, repr_layers=[], return_contacts=False)["logits"]
                log_probs = torch.log_softmax(logits[0, pos + 1], dim=-1)
                wt_idx = alphabet.get_idx(wt_aa)
                mut_idx = alphabet.get_idx(mut_aa)
                row_llrs.append((log_probs[mut_idx] - log_probs[wt_idx]).item())
            llr_means.append(sum(row_llrs) / len(row_llrs))

    aug_df["llr_mean"] = llr_means
    out_path = out_dir / f"{protein_id}_augmented.csv"
    aug_df.to_csv(out_path, index=False)
    return len(aug_df)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aug-dir", type=Path, default=DEFAULT_INPUT_AUG_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "datasets" / "proteingym_mtb_similarity100_within5_llr")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    protein_ids = sorted(p.stem for p in INPUT_ORIG_DIR.glob("*.csv"))
    end = args.end if args.end is not None else len(protein_ids)
    shard = protein_ids[args.start:end]
    print(f"[INFO] Shard: proteins {args.start}:{end} ({len(shard)} proteins)")

    import esm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(LOCAL_WEIGHTS)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    t0 = time.time()
    for i, protein_id in enumerate(shard):
        out_path = args.out_dir / f"{protein_id}_augmented.csv"
        if out_path.exists():
            continue
        n_rows = score_protein(protein_id, model, alphabet, batch_converter, device, args.aug_dir, args.out_dir)
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            print(f"[INFO] {i + 1}/{len(shard)} proteins done, {elapsed:.1f}s elapsed", flush=True)

    print(f"[INFO] Shard done. Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
