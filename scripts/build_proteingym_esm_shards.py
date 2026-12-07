#!/usr/bin/env python3
"""Prepare and merge sharded ProteinGym ESM scoring runs.

This script accelerates full ProteinGym ESM scoring by splitting the remaining
unscored rows of the master CSV into balanced shards, then merging shard PPPL
outputs back into the master CSV before running the existing filtering steps.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
LOW_FILTER_SCRIPT = REPO_ROOT / "1_ESM_PIPELINE" / "4_filtering" / "generate_low_score_datasets.py"
TOP_FILTER_SCRIPT = REPO_ROOT / "1_ESM_PIPELINE" / "4_filtering" / "generate_top_percent_datasets.py"
DEFAULT_MASTER_CSV = REPO_ROOT / "datasets" / "proteingym_mtb_augmented" / "proteingym_augmented.csv"
DEFAULT_SHARD_ROOT = REPO_ROOT / "datasets" / "proteingym_mtb_augmented_shards"
DEFAULT_LOW_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_augmented_0p01"
DEFAULT_TOP_DIR = REPO_ROOT / "datasets" / "proteingym_mtb_augmented_top50"
MANIFEST_JSON = "manifest.json"
MANIFEST_CSV = "manifest.csv"
ROW_ID_COL = "__row_id"
SHARD_COL = "__shard_id"
EST_COST_COL = "__estimated_cost"


def _find_sequence_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("seq_")]


def _has_sequence_mask(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip()
    return text.ne("") & text.str.lower().ne("nan")


def _row_scored_mask(df: pd.DataFrame, seq_cols: list[str]) -> pd.Series:
    if not seq_cols:
        raise ValueError("No seq_* columns found in master CSV.")
    scored = pd.Series(True, index=df.index)
    for seq_col in seq_cols:
        pppl_col = f"PPPL_{seq_col}"
        non_empty = _has_sequence_mask(df[seq_col])
        if pppl_col not in df.columns:
            scored &= ~non_empty
        else:
            scored &= (~non_empty) | df[pppl_col].notna()
    return scored


def _estimated_cost(df: pd.DataFrame, seq_cols: list[str]) -> pd.Series:
    total = pd.Series(0, index=df.index, dtype=np.int64)
    for seq_col in seq_cols:
        total += df[seq_col].fillna("").astype(str).str.len().astype(np.int64)
    return total


def _assign_shards_by_cost(costs: pd.Series, num_shards: int) -> pd.Series:
    shard_loads = [0] * num_shards
    shard_ids = pd.Series(-1, index=costs.index, dtype=np.int64)
    for row_id, cost in costs.sort_values(ascending=False).items():
        shard_idx = min(range(num_shards), key=lambda idx: shard_loads[idx])
        shard_ids.at[row_id] = shard_idx
        shard_loads[shard_idx] += int(cost)
    return shard_ids


def _atomic_to_csv(df: pd.DataFrame, csv_path: Path) -> None:
    tmp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(csv_path)


def _run(cmd: list[str]) -> None:
    print(f"[INFO] Running: {' '.join(map(str, cmd))}")
    subprocess.run([str(part) for part in cmd], check=True)


def _stage_filtered_csv(filtered_dir: Path, source_name: str) -> Path:
    src = filtered_dir / source_name
    if not src.exists():
        raise FileNotFoundError(f"Expected filtered CSV not found: {src}")
    dst = filtered_dir / "proteingym_augmented.csv"
    shutil.copyfile(src, dst)
    return dst


def prepare_shards(master_csv: Path, shard_root: Path, num_shards: int, overwrite: bool) -> None:
    shard_root = shard_root.resolve()
    manifest_path = shard_root / MANIFEST_JSON
    if manifest_path.exists() and not overwrite:
        manifest = json.loads(manifest_path.read_text())
        expected = [shard_root / f"shard_{idx:02d}" / "proteingym_augmented.csv" for idx in range(manifest["num_shards"])]
        missing = [str(path) for path in expected if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Shard manifest exists but shard CSVs are missing. "
                f"Missing: {missing}. Re-run with --overwrite to rebuild shards."
            )
        print(f"[INFO] Reusing existing shard preparation at {shard_root}")
        return

    if overwrite and shard_root.exists():
        shutil.rmtree(shard_root)
    shard_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(master_csv)
    seq_cols = _find_sequence_columns(df)
    scored_mask = _row_scored_mask(df, seq_cols)
    pending_df = df.loc[~scored_mask].copy()

    if pending_df.empty:
        raise ValueError("No unscored rows remain in the master CSV.")

    pending_df[ROW_ID_COL] = pending_df.index.astype(np.int64)
    pending_df[EST_COST_COL] = _estimated_cost(pending_df, seq_cols)
    pending_df[SHARD_COL] = _assign_shards_by_cost(pending_df[EST_COST_COL], num_shards)

    manifest_rows = []
    for shard_idx in range(num_shards):
        shard_dir = shard_root / f"shard_{shard_idx:02d}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        shard_csv = shard_dir / "proteingym_augmented.csv"
        shard_df = pending_df.loc[pending_df[SHARD_COL] == shard_idx].copy()
        shard_df = shard_df.drop(columns=[SHARD_COL])
        _atomic_to_csv(shard_df, shard_csv)
        manifest_rows.append(
            {
                "shard_id": shard_idx,
                "rows": int(len(shard_df)),
                "estimated_cost": int(shard_df[EST_COST_COL].sum()),
                "max_seq_cost": int(shard_df[EST_COST_COL].max()) if len(shard_df) else 0,
                "csv_path": str(shard_csv),
            }
        )
        print(
            f"[INFO] Prepared shard_{shard_idx:02d}: rows={len(shard_df)}, "
            f"estimated_cost={int(shard_df[EST_COST_COL].sum())}"
        )

    manifest = {
        "master_csv": str(master_csv.resolve()),
        "num_shards": int(num_shards),
        "total_rows": int(len(df)),
        "already_scored_rows": int(scored_mask.sum()),
        "pending_rows": int((~scored_mask).sum()),
        "row_id_column": ROW_ID_COL,
    }
    (shard_root / MANIFEST_JSON).write_text(json.dumps(manifest, indent=2))
    pd.DataFrame(manifest_rows).to_csv(shard_root / MANIFEST_CSV, index=False)
    print(f"[INFO] Wrote shard manifest: {shard_root / MANIFEST_JSON}")


def merge_shards(
    master_csv: Path,
    shard_root: Path,
    low_dir: Path,
    top_dir: Path,
    threshold: float,
    retention_rate: float,
    skip_filter: bool = False,
) -> None:
    manifest_path = shard_root / MANIFEST_JSON
    if not manifest_path.exists():
        raise FileNotFoundError(f"Shard manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    master_df = pd.read_csv(master_csv)
    seq_cols = _find_sequence_columns(master_df)
    pppl_cols = [f"PPPL_{col}" for col in seq_cols]
    for col in pppl_cols:
        if col not in master_df.columns:
            master_df[col] = np.nan

    seen_row_ids: set[int] = set()
    for shard_idx in range(int(manifest["num_shards"])):
        shard_csv = shard_root / f"shard_{shard_idx:02d}" / "proteingym_augmented.csv"
        if not shard_csv.exists():
            raise FileNotFoundError(f"Shard CSV missing: {shard_csv}")
        shard_df = pd.read_csv(shard_csv)
        if ROW_ID_COL not in shard_df.columns:
            raise ValueError(f"Shard CSV missing {ROW_ID_COL}: {shard_csv}")
        if shard_df[ROW_ID_COL].duplicated().any():
            raise ValueError(f"Duplicate {ROW_ID_COL} values detected in {shard_csv}")
        overlap = seen_row_ids.intersection(set(shard_df[ROW_ID_COL].tolist()))
        if overlap:
            raise ValueError(f"Overlapping row ids across shards detected, e.g. {sorted(list(overlap))[:5]}")
        seen_row_ids.update(int(x) for x in shard_df[ROW_ID_COL].tolist())

        for col in pppl_cols:
            if col not in shard_df.columns:
                raise ValueError(f"Shard CSV missing {col}: {shard_csv}")
            valid = shard_df[[ROW_ID_COL, col]].dropna(subset=[col])
            if valid.empty:
                continue
            master_df.loc[valid[ROW_ID_COL].astype(int), col] = valid[col].to_numpy()

    master_df["PPPL_mean"] = master_df[pppl_cols].mean(axis=1)
    wt_df = master_df[master_df["aug_mutations"] == 0]
    if wt_df.empty:
        raise ValueError("No WT rows found in master CSV (aug_mutations == 0).")
    wt_map = dict(zip(wt_df["Filename"], wt_df["PPPL_mean"]))
    master_df["PPPL_ref"] = master_df["Filename"].map(wt_map)
    master_df["score"] = master_df["PPPL_mean"] - master_df["PPPL_ref"]
    master_df["PPPL_ref"] = master_df["PPPL_ref"].replace(0.0, np.nan)
    master_df["norm_score"] = master_df["score"] / master_df["PPPL_ref"]

    _atomic_to_csv(master_df, master_csv)
    print(f"[INFO] Merged shard PPPL columns into {master_csv}")

    if skip_filter:
        print("[INFO] --skip-filter set; not rebuilding filtered pools from this master CSV alone.")
        return

    _run(
        [
            sys.executable,
            str(LOW_FILTER_SCRIPT),
            "--input-dir",
            str(master_csv.parent),
            "--output-dir",
            str(low_dir),
            "--threshold",
            str(threshold),
        ]
    )
    _stage_filtered_csv(low_dir, "proteingym_filtered.csv")

    _run(
        [
            sys.executable,
            str(TOP_FILTER_SCRIPT),
            "--input-dir",
            str(master_csv.parent),
            "--output-dir",
            str(top_dir),
            "--retention-rate",
            str(retention_rate),
        ]
    )
    _stage_filtered_csv(top_dir, "proteingym_filtered.csv")
    print("[INFO] Finished merging shards and rebuilding filtered ProteinGym datasets")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and merge sharded ProteinGym ESM scoring runs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Create balanced shard CSVs from remaining unscored rows.")
    prepare.add_argument("--master-csv", type=Path, default=DEFAULT_MASTER_CSV)
    prepare.add_argument("--shard-root", type=Path, default=DEFAULT_SHARD_ROOT)
    prepare.add_argument("--num-shards", type=int, default=4)
    prepare.add_argument("--overwrite", action="store_true")

    merge = subparsers.add_parser("merge", help="Merge shard PPPL outputs back into the master CSV and rebuild filtered pools.")
    merge.add_argument("--master-csv", type=Path, default=DEFAULT_MASTER_CSV)
    merge.add_argument("--shard-root", type=Path, default=DEFAULT_SHARD_ROOT)
    merge.add_argument("--low-dir", type=Path, default=DEFAULT_LOW_DIR)
    merge.add_argument("--top-dir", type=Path, default=DEFAULT_TOP_DIR)
    merge.add_argument("--threshold", type=float, default=0.01)
    merge.add_argument("--retention-rate", type=float, default=50.0)
    merge.add_argument("--skip-filter", action="store_true", help="Only merge PPPL columns; do not rebuild filtered pools.")

    args = parser.parse_args()
    if args.command == "prepare":
        prepare_shards(args.master_csv, args.shard_root, args.num_shards, args.overwrite)
    elif args.command == "merge":
        merge_shards(
            args.master_csv, args.shard_root, args.low_dir, args.top_dir,
            args.threshold, args.retention_rate, skip_filter=args.skip_filter,
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
