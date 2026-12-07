#!/usr/bin/env python
"""Summarise AUROC / AUPRC / balanced accuracy from the checkpoint recompute (job 2690757).

Reads paper_results/metrics_auprc_{bigtb,clinical}.csv written by
recompute_metrics_from_checkpoints.py and reports, per benchmark:
  * arm means (fold-averaged within unit x seed, then averaged over units and seeds)
  * paired contrasts using the SAME contrast()/bootstrap code as
    analyse_seed_replication.py, so intervals are computed exactly like the AUC table.

Known gap, reported rather than hidden: the seed-42 clinical mut1_top50 runs
(nested_validation/runs, dated 2026-08-21) kept no checkpoint, so that cell has no
recomputed metric. Every contrast is therefore computed on the (unit, seed) cells
both arms share, and the seeds used are printed beside it. AUROC is reported on the
same cells so it can be compared like-for-like with AUPRC.

Outputs: paper_results/auprc_arm_means.csv, paper_results/auprc_contrasts.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_seed_replication import contrast  # noqa: E402

PREFIX = "proteingym_similarity100_within5_"
METRICS = {"auc_recomputed": "AUROC", "auprc": "AUPRC", "balanced_acc_0p5": "BalAcc@0.5"}
CONTRASTS = [("mut1_top50", "equal_step_baseline"),
             ("mut1_top50", "baseline"),
             ("mut1_top50", "mut1_random50"),
             ("mut1_llr_top50", "equal_step_baseline"),
             ("mut1_llr_top50", "mut1_llr_random50"),
             ("equal_step_baseline", "baseline")]


RERUN = ROOT / "paper_results/metrics_auprc_clinical_seed42_top50_rerun.csv"


def load(name):
    d = pd.read_csv(ROOT / f"paper_results/metrics_auprc_{name}.csv")
    if name == "clinical" and RERUN.exists():
        # Seed-42 mut1_top50 re-run (job 2692405, 2026-12-04) fills the cell whose
        # 2026-08-21 originals kept no checkpoints. Its rows replace the
        # no_checkpoint placeholders; every other cell is unchanged.
        r = pd.read_csv(RERUN)
        d["arm_s"] = d.arm.str.replace(PREFIX, "", regex=False)
        d = d[~((d.seed == 42) & (d.arm_s == "mut1_top50"))].drop(columns="arm_s")
        d = pd.concat([d, r], ignore_index=True)
        print(f"[INFO] clinical: seed-42 mut1_top50 taken from {RERUN.name} ({len(r)} rows)")
    d["arm"] = d.arm.str.replace(PREFIX, "", regex=False)
    d["benchmark"] = "bigtb" if name == "bigtb" else "sim30-rep"
    return d[d.status == "ok"].copy()


def main():
    means, rows = [], []
    for name in ["bigtb", "clinical"]:
        d = load(name)
        bench = d.benchmark.iat[0]
        for col, label in METRICS.items():
            us = (d.groupby(["arm", "unit", "seed"])[col].mean()
                    .rename("auc").reset_index())
            for arm, g in us.groupby("arm"):
                means.append({"benchmark": bench, "metric": label, "arm": arm,
                              "mean": g.auc.mean(),
                              "seeds": ",".join(map(str, sorted(g.seed.unique()))),
                              "n_units": g.unit.nunique()})
            for a, r in CONTRASTS:
                c = contrast(us, a, r, None)
                if c is None:
                    continue
                c.update(benchmark=bench, metric=label,
                         seeds_used=",".join(map(str, sorted(c["per_seed"]))))
                c["per_seed"] = " / ".join(f"{k}:{v:+.4f}" for k, v in sorted(c["per_seed"].items()))
                rows.append(c)
    m = pd.DataFrame(means)
    c = pd.DataFrame(rows)
    m.to_csv(ROOT / "paper_results/auprc_arm_means.csv", index=False)
    c.to_csv(ROOT / "paper_results/auprc_contrasts.csv", index=False)
    pd.set_option("display.width", 220)
    print(m.pivot_table(index=["benchmark", "arm"], columns="metric", values="mean").round(4))
    print()
    cols = ["benchmark", "metric", "arm", "ref", "seeds_used", "delta",
            "ci_low_units_seeds", "ci_high_units_seeds", "units_improved", "n_units",
            "seeds_same_sign", "per_seed"]
    print(c[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
