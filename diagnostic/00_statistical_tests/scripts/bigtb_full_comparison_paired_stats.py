#!/usr/bin/env python3
"""Paired per-drug statistics for the fixed-epoch, leakage-controlled BigTB
comparison (6 arms x 8 drugs x 5 folds), including the two new advisor-motivated
controls (equal_step_baseline, mut1_random50).

Two levels of pairing, matching the original submission's diagnostic style:
  - fold-level: 40 paired (drug, fold) observations per comparison
  - drug-balanced: 8 paired observations (mean-over-folds per drug), avoiding
    pseudo-replication from treating each fold as an independent sample
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = REPO_ROOT / "runs_fixed_epoch" / "bigtb_full_comparison"
OUT_DIR = REPO_ROOT / "diagnostic" / "00_statistical_tests" / "results" / "bigtb_full_comparison_fixed_epoch"

COMPARISONS = [
    ("single_mut", "baseline"),
    ("mut1_0p01", "baseline"),
    ("mut1_top50", "baseline"),
    ("mut1_random50", "baseline"),
    ("equal_step_baseline", "baseline"),
    ("mut1_top50", "mut1_random50"),
    ("mut1_0p01", "equal_step_baseline"),
    ("mut1_top50", "equal_step_baseline"),
    ("single_mut", "equal_step_baseline"),
    # LLR-based arms (replacing PPPL norm_score filtering)
    ("mut1_llr_top50", "baseline"),
    ("mut1_llr0", "baseline"),
    ("mut1_llr_random50", "baseline"),
    ("mut1_llr_top50", "equal_step_baseline"),
    ("mut1_llr0", "equal_step_baseline"),
    ("mut1_llr_top50", "mut1_llr_random50"),
    ("mut1_llr0", "mut1_llr_random50"),
]


def load_results() -> pd.DataFrame:
    rows = []
    for f in RUNS_ROOT.glob("*/*/val_*/final_results.json"):
        arm, drug, fold_dir = f.parts[-4], f.parts[-3], f.parts[-2]
        fold = int(fold_dir.replace("val_", ""))
        r = json.loads(f.read_text())
        rows.append({"arm": arm, "drug": drug, "fold": fold, "val_auc": r["val_auc"]})
    return pd.DataFrame(rows)


def paired_tests(a: pd.Series, b: pd.Series) -> dict:
    delta = a.values - b.values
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
    print(f"[INFO] Loaded {len(df)} result rows")

    fold_level_rows = []
    drug_balanced_rows = []
    per_drug_rows = []

    for arm_a, arm_b in COMPARISONS:
        pivot = df[df["arm"].isin([arm_a, arm_b])].pivot_table(
            index=["drug", "fold"], columns="arm", values="val_auc"
        )
        pivot = pivot.dropna()
        fold_stats = paired_tests(pivot[arm_a], pivot[arm_b])
        fold_stats.update({"comparison": f"{arm_a} - {arm_b}", "level": "fold"})
        fold_level_rows.append(fold_stats)

        drug_means = pivot.groupby("drug").mean()
        drug_stats = paired_tests(drug_means[arm_a], drug_means[arm_b])
        drug_stats.update({"comparison": f"{arm_a} - {arm_b}", "level": "drug_balanced"})
        drug_balanced_rows.append(drug_stats)

        for drug, row in drug_means.iterrows():
            per_drug_rows.append({
                "comparison": f"{arm_a} - {arm_b}",
                "drug": drug,
                arm_a: row[arm_a],
                arm_b: row[arm_b],
                "delta": row[arm_a] - row[arm_b],
            })

    summary_df = pd.DataFrame(fold_level_rows + drug_balanced_rows)
    summary_df.to_csv(OUT_DIR / "paired_comparison_tests.csv", index=False)

    per_drug_df = pd.DataFrame(per_drug_rows)
    per_drug_df.to_csv(OUT_DIR / "per_drug_effects.csv", index=False)

    print("\n=== Drug-balanced paired tests (n=8 drugs, mean-over-folds) ===")
    db = summary_df[summary_df["level"] == "drug_balanced"].set_index("comparison")
    print(db[["n", "mean_delta", "median_delta", "improved", "worse", "wilcoxon_p", "paired_t_p"]].to_string())

    print(f"\n[INFO] Wrote {OUT_DIR / 'paired_comparison_tests.csv'}")
    print(f"[INFO] Wrote {OUT_DIR / 'per_drug_effects.csv'}")


if __name__ == "__main__":
    main()
