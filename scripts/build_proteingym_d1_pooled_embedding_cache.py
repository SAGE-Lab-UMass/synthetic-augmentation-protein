#!/usr/bin/env python3
"""Build a sharded, mean-pooled per-protein ESM-2 35M embedding cache for D1's
combined-model multi-head classifier.

Replaces build_proteingym_d1_token_embedding_cache.py's per-residue cache
(623GB across 10 shards -- too large for /project) with mean-pooled vectors:
one (dim,) vector per sequence instead of (seq_len, dim). Each shard's output
is a couple hundred MB, so we skip protein_augment's chunked resumable cache
entirely and just write one (ids.npy, emb.npy) pair per shard directly --
simpler, and immune to the "any existing chunk = done" resume bug found in
_build_or_load_token_cache.

Supports --start/--end for sharding. Resumable at the whole-shard level: if a
shard's output files already exist, it's skipped.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"
CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_pooled_cache_esm35m"
AUG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_augmented"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"


def seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8")).hexdigest()


def collect_sequences(start: int, end: int) -> dict[str, str]:
    protein_ids = sorted(p.stem for p in ORIG_DIR.glob("*.csv"))[start:end]
    seq_by_hash: dict[str, str] = {}
    for protein_id in protein_ids:
        aug_path = AUG_DIR / f"{protein_id}_augmented.csv"
        if not aug_path.exists():
            continue
        df = pd.read_csv(aug_path, usecols=["seq_1"])
        for seq in df["seq_1"].dropna().astype(str):
            if seq and seq.lower() != "nan":
                seq_by_hash[seq_hash(seq)] = seq
    return seq_by_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--shard-tag", type=str, default="shard")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    total_proteins = len(list(ORIG_DIR.glob("*.csv")))
    end = args.end if args.end is not None else total_proteins

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ids_path = CACHE_DIR / f"{args.shard_tag}_{args.start}_{end}_ids.npy"
    emb_path = CACHE_DIR / f"{args.shard_tag}_{args.start}_{end}_emb.npy"
    if ids_path.exists() and emb_path.exists():
        print(f"[INFO] Shard {args.start}:{end} already cached, skipping.")
        return

    seq_by_hash = collect_sequences(args.start, end)
    items = sorted(seq_by_hash.items())
    print(f"[INFO] Proteins {args.start}:{end}  Unique sequences: {len(items)}")
    if not items:
        raise RuntimeError("No sequences available to build pooled cache.")

    # Resumable checkpoint: periodically flushed so a SLURM timeout doesn't
    # discard all progress the way an all-or-nothing write would.
    ckpt_ids_path = CACHE_DIR / f"{args.shard_tag}_{args.start}_{end}_ckpt_ids.npy"
    ckpt_emb_path = CACHE_DIR / f"{args.shard_tag}_{args.start}_{end}_ckpt_emb.npy"
    all_ids: list[str] = []
    all_pooled: list[np.ndarray] = []
    done_hashes: set[str] = set()
    if ckpt_ids_path.exists() and ckpt_emb_path.exists():
        prev_ids = np.load(ckpt_ids_path, allow_pickle=True).astype(str)
        prev_emb = np.load(ckpt_emb_path)
        all_ids = prev_ids.tolist()
        all_pooled = [prev_emb[i] for i in range(prev_emb.shape[0])]
        done_hashes = set(all_ids)
        print(f"[INFO] Resuming from checkpoint: {len(done_hashes)} sequences already pooled")

    remaining = [(h, seq) for h, seq in items if h not in done_hashes]

    def _flush_checkpoint() -> None:
        if not all_ids:
            return
        emb_arr = np.stack(all_pooled, axis=0)
        ids_arr = np.asarray(all_ids, dtype=object)
        tmp_ids = ckpt_ids_path.with_suffix(".tmp.npy")
        tmp_emb = ckpt_emb_path.with_suffix(".tmp.npy")
        np.save(tmp_ids, ids_arr)
        np.save(tmp_emb, emb_arr)
        tmp_ids.rename(ckpt_ids_path)
        tmp_emb.rename(ckpt_emb_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    import esm

    model, alphabet = esm.pretrained.load_model_and_alphabet_local(LOCAL_WEIGHTS)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers

    bs = max(args.batch_size, 1)
    flush_every = 2000  # sequences

    with torch.no_grad():
        for start in range(0, len(remaining), bs):
            batch = remaining[start : start + bs]
            toks_in = [(h, seq) for h, seq in batch]
            _, _, toks = batch_converter(toks_in)
            toks = toks.to(device)
            model_out = model(toks, repr_layers=[repr_layer], return_contacts=False)
            reps = model_out["representations"][repr_layer][:, 1:-1, :]  # (b, L, dim)
            for i, (h, seq) in enumerate(batch):
                true_len = len(seq)
                pooled = reps[i, :true_len, :].mean(dim=0).detach().cpu().numpy().astype(np.float16)
                all_ids.append(h)
                all_pooled.append(pooled)
            if (start // bs) % 200 == 0:
                print(f"[INFO] {len(all_ids)}/{len(items)} sequences pooled", flush=True)
            if len(all_ids) % flush_every < bs:
                _flush_checkpoint()

    _flush_checkpoint()

    emb = np.stack(all_pooled, axis=0)
    ids = np.asarray(all_ids, dtype=object)
    tmp_ids = ids_path.with_suffix(".tmp.npy")
    tmp_emb = emb_path.with_suffix(".tmp.npy")
    np.save(tmp_ids, ids)
    np.save(tmp_emb, emb)
    tmp_ids.rename(ids_path)
    tmp_emb.rename(emb_path)
    ckpt_ids_path.unlink(missing_ok=True)
    ckpt_emb_path.unlink(missing_ok=True)
    print(f"[INFO] Shard cache ready: {len(ids)} sequences, dim={emb.shape[1]}")


if __name__ == "__main__":
    main()
