#!/usr/bin/env python3
"""Zero-shot ESM masked-marginal LLR scoring of D1's ORIGINAL clinical variants
(datasets/proteingym_clinical_all_original/*.csv), no training at all.

Each protein's variants are single missense mutants named "<wt><pos><mut>"
(1-indexed) in the Filename column. WT sequence is reconstructed per protein
by reverting one row's mutation. LLR = log P(mut) - log P(wt) at that position
under the model, computed once per unique (protein, position) and reused
across all substitutions tested at that position.

Sharded across a SLURM array via --shard-index/--num-shards.
"""
from __future__ import annotations
import argparse
import re
import time
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_zeroshot_llr"
DEFAULT_WEIGHTS = "/datasets/bio/esm/models/esm1v_t33_650M_UR90S_1.pt"

NAME_RE = re.compile(r"^[A-Za-z0-9_.]+\|([A-Z])(\d+)([A-Z])$")


def window_around(seq: str, pos: int, max_context: int) -> tuple[str, int]:
    """Return (subseq, new_pos) with subseq length <= max_context, pos re-indexed (1-indexed)."""
    if len(seq) <= max_context:
        return seq, pos
    half = max_context // 2
    start = max(0, min(len(seq) - max_context, (pos - 1) - half))
    end = start + max_context
    return seq[start:end], pos - start


def parse_variant(filename: str) -> tuple[str, int, str]:
    m = NAME_RE.match(filename)
    if not m:
        raise ValueError(f"unparseable variant name: {filename}")
    wt, pos, mt = m.group(1), int(m.group(2)), m.group(3)
    return wt, pos, mt


def reconstruct_wt_seq(df: pd.DataFrame) -> str:
    wt, pos, mt = parse_variant(df.iloc[0]["Filename"])
    seq = list(df.iloc[0]["seq_1"])
    assert seq[pos - 1] == mt, f"expected mut {mt} at pos {pos}, got {seq[pos - 1]}"
    seq[pos - 1] = wt
    return "".join(seq)


def score_protein(protein_id: str, model, alphabet, batch_converter, device, max_context: int) -> pd.DataFrame:
    df = pd.read_csv(INPUT_DIR / f"{protein_id}.csv")
    wt_seq = reconstruct_wt_seq(df)

    parsed = [parse_variant(f) for f in df["Filename"]]
    positions = sorted({pos for _, pos, _ in parsed})

    log_probs_by_pos = {}
    with torch.no_grad():
        for pos in positions:
            sub_seq, sub_pos = window_around(wt_seq, pos, max_context)
            _, _, tokens = batch_converter([("wt", sub_seq)])
            tokens = tokens.to(device)
            masked = tokens.clone()
            masked[0, sub_pos] = alphabet.mask_idx  # token idx = BOS offset (+1) + 0-indexed pos (pos-1) = pos
            logits = model(masked, repr_layers=[], return_contacts=False)["logits"]
            log_probs_by_pos[pos] = torch.log_softmax(logits[0, sub_pos], dim=-1)

    llr_scores = []
    for (wt, pos, mt) in parsed:
        lp = log_probs_by_pos[pos]
        wt_idx = alphabet.get_idx(wt)
        mt_idx = alphabet.get_idx(mt)
        llr_scores.append((lp[mt_idx] - lp[wt_idx]).item())

    df["llr_zeroshot"] = llr_scores
    return df[["Filename", "Phenotype", "is_val", "llr_zeroshot"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-context", type=int, default=1022,
                         help="crop window for models with absolute position limits (ESM-1v: 1022). Use a large value (e.g. 100000) for ESM2, which has no hard cap.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_proteins = sorted(p.stem for p in INPUT_DIR.glob("*.csv"))
    shard = all_proteins[args.shard_index::args.num_shards]
    print(f"[INFO] Total proteins: {len(all_proteins)}  This shard: {len(shard)}", flush=True)

    import esm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}  Weights: {args.weights}", flush=True)
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(args.weights)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()

    t0 = time.time()
    done = 0
    for i, protein_id in enumerate(shard):
        out_path = args.out_dir / f"{protein_id}.csv"
        if out_path.exists():
            continue
        out_df = score_protein(protein_id, model, alphabet, batch_converter, device, args.max_context)
        out_df.to_csv(out_path, index=False)
        done += 1
        if (i + 1) % 20 == 0:
            print(f"[INFO] {i + 1}/{len(shard)} done ({done} newly scored), {time.time() - t0:.1f}s", flush=True)

    print(f"[INFO] Shard {args.shard_index} done: {done} newly scored, {time.time() - t0:.1f}s total")


if __name__ == "__main__":
    main()
