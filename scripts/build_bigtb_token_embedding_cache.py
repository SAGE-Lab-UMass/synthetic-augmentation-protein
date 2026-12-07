#!/usr/bin/env python3
"""Build a disk-backed per-residue ESM-2 35M embedding cache for BigTB (path E).

Unlike PPPL scoring (one masked forward pass per residue position), this needs
exactly one clean forward pass per sequence -- computing embeddings, not
plausibility scores. Reuses protein_augment's token-cache machinery so the
downstream token-CNN (ProteinCNN1x1) can be trained the same way it already is
for the homolog-adaptation work, just pointed at BigTB's own sequences.

Deliberately uses the same 35M model as PPPL filtering (loaded from local
fair-esm weights, not HuggingFace) rather than the 8M-dim cache that already
exists under Big-TB-benchmark/protein-tasks/data/latest/embeddings/, to avoid
mixing model sizes between the filtering step and the architecture step, and
because that cache doesn't cover the augmented pool anyway.

Usage (inside the esmfold environment, on a GPU node):
    python scripts/build_bigtb_token_embedding_cache.py
"""

from __future__ import annotations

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
CACHE_DIR = REPO_ROOT / "datasets" / "bigtb_token_cache_esm35m"
DRUGS = [
    "ethambutol",
    "ethionamide",
    "isoniazid",
    "levofloxacin",
    "moxifloxacin",
    "pyrazinamide",
    "rifampicin",
    "streptomycin",
]


def seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8")).hexdigest()


def collect_sequences() -> dict[str, str]:
    seq_by_hash: dict[str, str] = {}
    for drug in DRUGS:
        for path in [
            REPO_ROOT / "datasets" / "original_filtered" / f"{drug}.csv",
            REPO_ROOT / "datasets" / "augmented_1" / f"{drug}_augmented.csv",
        ]:
            if not path.exists():
                print(f"[WARN] missing {path}, skipping")
                continue
            df = pd.read_csv(path)
            seq_cols = [c for c in df.columns if c.startswith("seq_")]
            for col in seq_cols:
                for seq in df[col].dropna().astype(str):
                    if not seq or seq.lower() == "nan":
                        continue
                    seq_by_hash[seq_hash(seq)] = seq
    return seq_by_hash


def main() -> None:
    seq_by_hash = collect_sequences()
    print(f"[INFO] Unique sequences to embed: {len(seq_by_hash)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    import esm  # local import: only needed once we're ready to load the model

    model, alphabet = esm.pretrained.load_model_and_alphabet_local(LOCAL_WEIGHTS)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers  # final layer, 12 for esm2_t12_35M

    cache = _build_or_load_token_cache(
        cache_dir=CACHE_DIR,
        seq_by_hash=seq_by_hash,
        torch_mod=torch,
        model=model,
        batch_converter=batch_converter,
        device=device,
        repr_layer=repr_layer,
        batch_size=16,
        chunk_size=1000,
        tag="bigtb_esm35m",
    )
    print(f"[INFO] Cache ready: {len(cache)} sequences, dim={cache.dim}")
    print(f"[INFO] Cache dir: {CACHE_DIR}")


if __name__ == "__main__":
    main()
