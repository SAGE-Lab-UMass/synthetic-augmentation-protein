#!/usr/bin/env python3
"""Paired per-protein statistics for the D1 ProteinGym clinical comparison
(6 arms x 667 proteins x 5 folds), mirroring the BigTB analysis exactly.

Two levels of pairing:
  - fold-level: up to 3335 paired (protein, fold) observations per comparison
  - protein-balanced: up to 667 paired observations (mean-over-folds per
    protein), avoiding pseudo-replication from treating each fold as an
    independent sample -- the direct analog of BigTB's drug-balanced level,
    just with far more independent units (667 proteins vs 8 drugs).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = REPO_ROOT / "runs_fixed_epoch" / "proteingym_d1_full_comparison"
OUT_DIR = REPO_ROOT / "diagnostic" / "00_statistical_tests" / "results" / "proteingym_d1_full_comparison_fixed_epoch"

COMPARISONS = [
    ("single_mut", "baseline"),
    ("mut1_llr_top50", "baseline"),
    ("mut1_llr0", "baseline"),
    ("mut1_llr_random50", "baseline"),
    ("equal_step_baseline", "baseline"),
    ("mut1_llr_top50", "mut1_llr_random50"),
    ("mut1_llr0", "mut1_llr_random50"),
    ("mut1_llr_top50", "equal_step_baseline"),
    ("mut1_llr0", "equal_step_baseline"),
    ("single_mut", "equal_step_baseline"),
]


def load_results() -> pd.DataFrame:
    rows = []
    for f in RUNS_ROOT.glob("*/*/val_*/final_results.json"):
        arm, protein_id, fold_dir = f.parts[-4], f.parts[-3], f.parts[-2]
        fold = int(fold_dir.replace("val_", ""))
        r = json.loads(f.read_text())
        rows.append({"arm": arm, "protein_id": protein_id, "fold": fold, "val_auc": r["val_auc"]})
    return pd.DataFrame(rows)


def paired_tests(a: pd.Series, b: pd.Series) -> dict:
    delta = (a.values - b.values)
    if len(delta) < 2 or (delta == delta[0]).all():
        wilcoxon_p, ttest_p = float("nan"), float("nan")
    else:
        try:
            wilcoxon_p = stats.wilcoxon(delta).pvalue
        except ValueError:
            wilcoxon_p = float("nan")
        ttest_p = stats.ttest_rel(a, b).pvalue
    return {
        "n": len(delta),
        "mean_delta": delta.mean(),
        "median_delta": pd.Series(delta).median(),
        "improved": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
        "equal": int((delta == 0).sum()),
        "wilcoxon_p": wilcoxon_p,
        "paired_t_p": ttest_p,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_results()
    print(f"[INFO] Loaded {len(df)} result rows across {df['protein_id'].nunique()} proteins")

    fold_level_rows = []
    protein_balanced_rows = []
    per_protein_rows = []

    for arm_a, arm_b in COMPARISONS:
        pivot = df[df["arm"].isin([arm_a, arm_b])].pivot_table(
            index=["protein_id", "fold"], columns="arm", values="val_auc"
        )
        pivot = pivot.dropna()
        fold_stats = paired_tests(pivot[arm_a], pivot[arm_b])
        fold_stats.update({"comparison": f"{arm_a} - {arm_b}", "level": "fold"})
        fold_level_rows.append(fold_stats)

        protein_means = pivot.groupby("protein_id").mean()
        protein_stats = paired_tests(protein_means[arm_a], protein_means[arm_b])
        protein_stats.update({"comparison": f"{arm_a} - {arm_b}", "level": "protein_balanced"})
        protein_balanced_rows.append(protein_stats)

        for protein_id, row in protein_means.iterrows():
            per_protein_rows.append({
                "comparison": f"{arm_a} - {arm_b}",
                "protein_id": protein_id,
                arm_a: row[arm_a],
                arm_b: row[arm_b],
                "delta": row[arm_a] - row[arm_b],
            })

    summary_df = pd.DataFrame(fold_level_rows + protein_balanced_rows)
    summary_df.to_csv(OUT_DIR / "paired_comparison_tests.csv", index=False)

    per_protein_df = pd.DataFrame(per_protein_rows)
    per_protein_df.to_csv(OUT_DIR / "per_protein_effects.csv", index=False)

    print("\n=== Protein-balanced paired tests (mean-over-folds per protein) ===")
    pb = summary_df[summary_df["level"] == "protein_balanced"].set_index("comparison")
    print(pb[["n", "mean_delta", "median_delta", "improved", "worse", "wilcoxon_p", "paired_t_p"]].to_string())

    print(f"\n[INFO] Wrote {OUT_DIR / 'paired_comparison_tests.csv'}")
    print(f"[INFO] Wrote {OUT_DIR / 'per_protein_effects.csv'}")


if __name__ == "__main__":
    main()
