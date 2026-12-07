#!/usr/bin/env python3
"""Build a per-residue ESM-2 35M embedding cache restricted to D1's 150
shortest proteins (by original sequence length), to test whether mean-pooling
over the whole sequence is what destroyed per-protein discrimination in the
combined multi-head model (mean-per-protein AUC was chance-level for every
arm under mean-pooled embeddings).

Restricting to the shortest proteins keeps per-residue caching's disk cost
bounded (~21GB for 150 proteins vs. 623GB for all 717) while giving mean-
pooling the best possible chance of preserving mutation-position signal (a
single mutation is diluted by ~1/length -- shorter sequences dilute less).
If per-residue recovers above-chance mean-per-protein AUC on this same
subset where the pooled-MLP model stayed at chance, that confirms mean-
pooling (not the architecture generally) is the cause.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_WEIGHTS = "/datasets/bio/esm/models/esm2_t12_35M_UR50D.pt"
CACHE_DIR = REPO_ROOT / "datasets" / "proteingym_d1_small150_token_cache_esm35m"
AUG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_augmented"
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
SMALL_PROTEIN_LIST = REPO_ROOT / "datasets" / "proteingym_d1_small150_protein_ids.csv"


def seq_hash(seq: str) -> str:
    return hashlib.sha1(seq.encode("utf-8")).hexdigest()


def select_small_proteins(n: int = 150) -> list[str]:
    lens = []
    for p in sorted(ORIG_DIR.glob("*.csv")):
        df = pd.read_csv(p, usecols=["seq_1"], nrows=1)
        lens.append((p.stem, len(df["seq_1"].iloc[0])))
    lens_df = pd.DataFrame(lens, columns=["protein_id", "length"]).sort_values("length").reset_index(drop=True)
    small = lens_df.head(n)
    small.to_csv(SMALL_PROTEIN_LIST, index=False)
    return small["protein_id"].tolist()


def collect_sequences(proteins: list[str]) -> dict[str, str]:
    seq_by_hash: dict[str, str] = {}
    for protein_id in proteins:
        aug_path = AUG_DIR / f"{protein_id}_augmented.csv"
        if not aug_path.exists():
            continue
        df = pd.read_csv(aug_path, usecols=["seq_1"])
        for seq in df["seq_1"].dropna().astype(str):
            if seq and seq.lower() != "nan":
                seq_by_hash[seq_hash(seq)] = seq
    return seq_by_hash


def main() -> None:
    proteins = select_small_proteins(150)
    print(f"[INFO] Selected {len(proteins)} smallest proteins, max length={None}")

    seq_by_hash = collect_sequences(proteins)
    print(f"[INFO] Unique sequences: {len(seq_by_hash)}")

    import sys

    PROTEIN_AUGMENT_ROOT = Path(
        "/project/pi_annagreen_umass_edu/mahbuba/all_projects/homolog_augmentation/protein_augment"
    )
    sys.path.insert(0, str(PROTEIN_AUGMENT_ROOT))
    from evo_aug.augment_eval import _build_or_load_token_cache

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    import esm

    model, alphabet = esm.pretrained.load_model_and_alphabet_local(LOCAL_WEIGHTS)
    model = model.to(device).eval()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = _build_or_load_token_cache(
        cache_dir=CACHE_DIR,
        seq_by_hash=seq_by_hash,
        torch_mod=torch,
        model=model,
        batch_converter=batch_converter,
        device=device,
        repr_layer=repr_layer,
        batch_size=8,
        chunk_size=1000,
        tag="pgym_d1_small150",
    )
    print(f"[INFO] Cache ready: {len(cache)} sequences, dim={cache.dim}")


if __name__ == "__main__":
    main()
