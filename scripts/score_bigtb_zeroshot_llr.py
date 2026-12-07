#!/usr/bin/env python3
"""Zero-shot ESM masked-marginal LLR scoring of BigTB's ORIGINAL isolates
(datasets/original_filtered/*.csv), no training at all.

Unlike D1 (single labeled point-mutant per row, WT reconstructable from the
variant name), BigTB rows are whole bacterial isolates that can carry zero,
one, or several mutations across one or more gene loci relative to the
reference strain, and there is no variant-naming convention to parse. The
reference/wild-type sequence for each gene is instead estimated as the
per-position consensus (mode amino acid) across all isolates for that drug --
robust because resistance-conferring substitutions are concentrated at a
handful of hotspot positions and are a minority of isolates at any single
position, even when a majority of isolates are phenotypically resistant.

For each isolate, LLR is computed as the mean masked-marginal LLR across all
positions where it differs from the per-gene consensus, aggregated across all
gene columns for multi-locus drugs (ethionamide, isoniazid, levofloxacin/
moxifloxacin [shared gyrA/gyrB], streptomycin). One forward pass per unique
(drug, gene, position), reused across every isolate/substitution sharing it.

All BigTB gene sequences here are well under ESM-1v's 1024-token limit, so no
windowing is needed (unlike D1).
"""
from __future__ import annotations
import argparse
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = REPO_ROOT / "datasets" / "original_filtered"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "bigtb_zeroshot_llr"
DEFAULT_WEIGHTS = "/datasets/bio/esm/models/esm1v_t33_650M_UR90S_1.pt"
DRUGS = [
    "ethambutol", "ethionamide", "isoniazid", "levofloxacin",
    "moxifloxacin", "pyrazinamide", "rifampicin", "streptomycin",
]


MAX_CONTEXT = 1022  # ESM-1v hard cap is 1024 tokens incl. BOS/EOS


def window_around(seq: str, pos0: int) -> tuple[str, int]:
    """Return (subseq, new_pos0) with subseq length <= MAX_CONTEXT, pos0 (0-indexed) re-indexed."""
    if len(seq) <= MAX_CONTEXT:
        return seq, pos0
    half = MAX_CONTEXT // 2
    start = max(0, min(len(seq) - MAX_CONTEXT, pos0 - half))
    end = start + MAX_CONTEXT
    return seq[start:end], pos0 - start


def build_consensus(seqs: list[str]) -> str:
    # A minority of isolates carry indels (e.g. ethA frameshifts in ethionamide
    # resistance) -- build consensus from the modal length only; isolates at a
    # different length are skipped for that gene at scoring time (see
    # score_drug), since a positional diff isn't meaningful without alignment.
    modal_length = Counter(len(s) for s in seqs).most_common(1)[0][0]
    same_length = [s for s in seqs if len(s) == modal_length]
    consensus = []
    for i in range(modal_length):
        counts = Counter(s[i] for s in same_length)
        consensus.append(counts.most_common(1)[0][0])
    return "".join(consensus)


def score_drug(drug: str, model, alphabet, batch_converter, device) -> pd.DataFrame:
    df = pd.read_csv(INPUT_DIR / f"{drug}.csv")
    seq_cols = [c for c in df.columns if c.startswith("seq_")]

    consensus_by_gene = {col: build_consensus(df[col].tolist()) for col in seq_cols}

    log_probs_cache: dict[tuple[str, int], torch.Tensor] = {}

    def get_log_probs(gene: str, pos0: int) -> torch.Tensor:
        key = (gene, pos0)
        if key not in log_probs_cache:
            ref_seq = consensus_by_gene[gene]
            sub_seq, sub_pos0 = window_around(ref_seq, pos0)
            _, _, tokens = batch_converter([("ref", sub_seq)])
            tokens = tokens.to(device)
            masked = tokens.clone()
            masked[0, sub_pos0 + 1] = alphabet.mask_idx  # +1 for BOS
            with torch.no_grad():
                logits = model(masked, repr_layers=[], return_contacts=False)["logits"]
            log_probs_cache[key] = torch.log_softmax(logits[0, sub_pos0 + 1], dim=-1)
        return log_probs_cache[key]

    llr_sums, llr_means, n_muts = [], [], []
    for _, row in df.iterrows():
        row_llrs = []
        for gene in seq_cols:
            ref_seq = consensus_by_gene[gene]
            iso_seq = row[gene]
            if not isinstance(iso_seq, str) or len(iso_seq) != len(ref_seq):
                continue
            for pos0, (ref_aa, iso_aa) in enumerate(zip(ref_seq, iso_seq)):
                if ref_aa == iso_aa:
                    continue
                lp = get_log_probs(gene, pos0)
                ref_idx = alphabet.get_idx(ref_aa)
                iso_idx = alphabet.get_idx(iso_aa)
                row_llrs.append((lp[iso_idx] - lp[ref_idx]).item())
        llr_sums.append(sum(row_llrs) if row_llrs else 0.0)
        llr_means.append((sum(row_llrs) / len(row_llrs)) if row_llrs else 0.0)
        n_muts.append(len(row_llrs))

    out = df[["Filename", "Phenotype", "is_val"]].copy()
    out["llr_sum"] = llr_sums
    out["llr_mean"] = llr_means
    out["n_mutations"] = n_muts
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--drugs", nargs="*", default=DRUGS)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    import esm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}  Weights: {args.weights}", flush=True)
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(args.weights)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    t0 = time.time()
    for drug in args.drugs:
        out_path = args.out_dir / f"{drug}.csv"
        if out_path.exists():
            print(f"[SKIP] {drug} already scored")
            continue
        out_df = score_drug(drug, model, alphabet, batch_converter, device)
        out_df.to_csv(out_path, index=False)
        print(f"[INFO] {drug}: {len(out_df)} isolates, {out_df['n_mutations'].gt(0).sum()} with >=1 mutation, "
              f"{time.time() - t0:.1f}s elapsed", flush=True)

    print(f"[INFO] Done. Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
