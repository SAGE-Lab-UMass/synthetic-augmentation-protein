#!/usr/bin/env python3
"""Batch single-mutation augmentation for D1's 717-protein clinical_all pool.

Loops generate_augmented_data() in-process (avoiding subprocess overhead for
717 proteins) over every protein in proteingym_clinical_all_original, matching
BigTB's exact augmentation settings (single-mutation-only, 10 candidates per
original, seed=42) for direct methodological consistency.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "1_ESM_PIPELINE" / "1_generation"))
from generate_augmented_data import generate_augmented_data  # noqa: E402

INPUT_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
OUTPUT_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_augmented"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    protein_ids = sorted(p.stem for p in INPUT_DIR.glob("*.csv"))
    print(f"[INFO] Proteins to augment: {len(protein_ids)}")

    t0 = time.time()
    for i, protein_id in enumerate(protein_ids):
        generate_augmented_data(
            drug=protein_id,
            input_dir=str(INPUT_DIR),
            output_dir=str(OUTPUT_DIR),
            num_aug_per_config=10,
            single_mutation_only=True,
            aug_types=["M"],
            seed=42,
        )
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"[INFO] {i + 1}/{len(protein_ids)} proteins done, {elapsed:.1f}s elapsed", flush=True)

    print(f"[INFO] Done. Total time: {time.time() - t0:.1f}s")
    print(f"[INFO] Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
