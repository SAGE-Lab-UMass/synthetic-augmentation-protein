#!/usr/bin/env python3
"""Build a sharded, disk-backed per-residue ESM-2 35M embedding cache for D1's
combined-model multi-head classifier -- the shared trunk needs per-residue
embeddings the same way BigTB's path-E token-CNN did.

Same reasoning as build_bigtb_token_embedding_cache.py: one clean forward pass
per sequence (not the masked-PPPL loop), local fair-esm weights, chunked
float16 memmap cache via protein_augment's existing _build_or_load_token_cache.

Supports --start/--end for sharding; resumable via the underlying cache's
existing-chunk skip.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTEIN_AUGMENT_ROOT = Path(
    "/project/pi_annagreen_umass_edu/mahbuba/all_projects/homolog_augmentation/protein_augment"
)
sys.path.insert(0, str(PROTEIN_AUGMENT_ROOT))

from evo_aug.augment_eval import _build_or_load_token_cache  # noqa: E402

LOCAL_WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"
CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_token_cache_esm35m"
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
    args = parser.parse_args()

    total_proteins = len(list(ORIG_DIR.glob("*.csv")))
    end = args.end if args.end is not None else total_proteins
    seq_by_hash = collect_sequences(args.start, end)
    print(f"[INFO] Proteins {args.start}:{end}  Unique sequences: {len(seq_by_hash)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    import esm

    model, alphabet = esm.pretrained.load_model_and_alphabet_local(LOCAL_WEIGHTS)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers

    shard_cache_dir = CACHE_DIR / f"{args.shard_tag}_{args.start}_{end}"
    cache = _build_or_load_token_cache(
        cache_dir=shard_cache_dir,
        seq_by_hash=seq_by_hash,
        torch_mod=torch,
        model=model,
        batch_converter=batch_converter,
        device=device,
        repr_layer=repr_layer,
        batch_size=4,
        chunk_size=1000,
        tag=f"pgym_d1_{args.shard_tag}",
    )
    print(f"[INFO] Shard cache ready: {len(cache)} sequences, dim={cache.dim}")


if __name__ == "__main__":
    main()
