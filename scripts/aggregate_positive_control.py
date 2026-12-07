"""Collect the GB1/GFP positive-control runs into one table.

Reads runs_nested_cv/positive_control/<arm>/<assay>/val_<fold>/final_results.json and
reports, per assay, each arm's mean outer-test AUC across folds and its paired delta
against the no-augmentation baseline.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1] / "runs_nested_cv" / "positive_control"
ARMS = ["baseline", "equal_step_baseline", "single_mut"]
ASSAYS = ["gb1", "gfp"]
LABEL = {"baseline": "No augmentation",
         "equal_step_baseline": "Duplication control (volume only)",
         "single_mut": "Audited policy (substitution, label copied)"}

rows = []
for assay in ASSAYS:
    for arm in ARMS:
        for fold in range(5):
            f = ROOT / arm / assay / f"val_{fold}" / "final_results.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            if r.get("metric_role") != "untouched_outer_test":
                raise SystemExit(f"{f}: metric_role is {r.get('metric_role')!r}, "
                                 "not an untouched outer test -- refusing to report it")
            rows.append({"assay": assay, "arm": arm, "fold": fold,
                         "auc": r["outer_test_auc"]})

if not rows:
    raise SystemExit(f"no results found under {ROOT}")

df = pd.DataFrame(rows)
missing = 5 * len(ARMS) * len(ASSAYS) - len(df)
if missing:
    print(f"WARNING: {missing} of {5*len(ARMS)*len(ASSAYS)} runs missing\n")

for assay in ASSAYS:
    d = df[df.assay == assay]
    if d.empty:
        continue
    base = d[d.arm == "baseline"].set_index("fold").auc
    print(f"\n{'='*78}\n{assay.upper()}   (n folds = {d.fold.nunique()})\n{'='*78}")
    print(f"{'Arm':<46}{'mean AUC':>10}{'  delta':>9}{'  p':>8}")
    for arm in ARMS:
        a = d[d.arm == arm].set_index("fold").auc
        if a.empty:
            continue
        line = f"{LABEL[arm]:<46}{a.mean():>10.4f}"
        if arm != "baseline":
            common = base.index.intersection(a.index)
            delta = (a[common] - base[common])
            p = stats.wilcoxon(a[common], base[common]).pvalue if len(common) >= 5 else float("nan")
            line += f"{delta.mean():>+9.4f}{p:>8.3f}"
        print(line)
    print(f"\n  per-fold AUC:")
    print("   " + d.pivot_table(index="arm", columns="fold", values="auc")
                   .reindex(ARMS).round(4).to_string().replace("\n", "\n   "))

out = ROOT / "summary.csv"
df.to_csv(out, index=False)
print(f"\nwrote {out}")
