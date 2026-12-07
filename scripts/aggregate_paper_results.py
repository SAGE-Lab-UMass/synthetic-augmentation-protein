"""Rebuild every number the paper reports, from the raw per-run outputs.

Reads final_results.json from each completed (arm, unit, fold) run and writes tidy
per-run and per-arm tables to paper_results/. Nothing here is copied from a previous
summary document: if a number appears in the paper it is recomputed here.

Evaluation units differ by benchmark and are never mixed in a comparison:
  BigTB              drug-level   (mean over folds within drug, paired across drugs)
  ProteinGym sim100  protein-level (mean over folds within protein, paired across proteins)
  GB1 / GFP          fold-level   (paired across the 5 outer folds)

Every run is checked to carry metric_role == "untouched_outer_test" before it is used,
so a score that came from a tuned fold cannot silently enter a table.

Primary statistic is the paired mean delta against the no-augmentation baseline with a
95% bootstrap CI and a two-sided Wilcoxon signed-rank p-value. A null claim is carried
by a tight interval around zero, not by a non-significant one-sided test, so the
two-sided test is what is reported.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_results"

ARM_LABEL = {
    "baseline": "No augmentation",
    "single_mut": "Single substitution",
    "mut1_0p01": "LM threshold-filtered",
    "mut1_top50": "LM rank-filtered (top 50\\%)",
    "mut1_random50": "Random 50\\% retention",
    "equal_step_baseline": "Duplication control",
    "mut1_llr0": "LLR-feature, unfiltered",
    "mut1_llr_top50": "LLR-feature, rank-filtered",
    "mut1_llr_random50": "LLR-feature, random 50\\%",
    "copied": "Copied label (the method)",
    "true": "True measured label",
    "shuffled": "Shuffled label",
}
# Arms that add real synthetic mutations, as opposed to the baseline or the
# duplication control which add no new sequence content.
ADDS_MUTATIONS = {"single_mut", "mut1_0p01", "mut1_top50", "mut1_random50",
                  "mut1_llr0", "mut1_llr_top50", "mut1_llr_random50", "copied",
                  "true", "shuffled"}


def read_run(path: Path):
    """Return the outer-test AUC of one run, or None, refusing any tuned metric."""
    if not path.exists():
        return None
    try:
        r = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    role = r.get("metric_role")
    if role != "untouched_outer_test":
        raise SystemExit(f"{path}: metric_role={role!r}, not an untouched outer test")
    auc = r.get("outer_test_auc")
    return None if auc is None else float(auc)


def collect(run_root: Path, arms, units, folds=range(5), arm_dir_fmt="{arm}"):
    rows = []
    for arm in arms:
        for unit in units:
            for fold in folds:
                p = run_root / arm_dir_fmt.format(arm=arm) / unit / f"val_{fold}" / "final_results.json"
                auc = read_run(p)
                if auc is not None:
                    rows.append({"arm": arm, "unit": unit, "fold": fold, "auc": auc})
    return pd.DataFrame(rows)


def boot_ci(x, n_boot=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(df, benchmark, unit_name):
    """Per-arm mean AUC and paired delta vs baseline, at the benchmark's own unit."""
    per_unit = df.groupby(["arm", "unit"], as_index=False).auc.mean()
    base = per_unit[per_unit.arm == "baseline"].set_index("unit").auc
    rows = []
    for arm in per_unit.arm.unique():
        a = per_unit[per_unit.arm == arm].set_index("unit").auc
        common = base.index.intersection(a.index)
        d = (a[common] - base[common]).to_numpy()
        lo, hi = boot_ci(d) if arm != "baseline" else (np.nan, np.nan)
        p = (stats.wilcoxon(a[common], base[common]).pvalue
             if arm != "baseline" and len(common) >= 6 and np.any(d != 0) else np.nan)
        rows.append({
            "benchmark": benchmark, "unit_type": unit_name, "arm": arm,
            "label": ARM_LABEL.get(arm, arm), "n_units": len(common),
            "mean_auc": float(a[common].mean()), "delta": float(d.mean()) if arm != "baseline" else 0.0,
            "ci_low": lo, "ci_high": hi, "p_two_sided": p,
            "units_improved": int((d > 0).sum()) if arm != "baseline" else np.nan,
            "adds_mutations": arm in ADDS_MUTATIONS,
        })
    out = pd.DataFrame(rows)
    # Benjamini-Hochberg across the non-baseline arms of this benchmark.
    m = out.arm != "baseline"
    pv = out.loc[m, "p_two_sided"]
    ok = pv.notna()
    q = pd.Series(np.nan, index=out.index)
    if ok.any():
        pvals = pv[ok].to_numpy()
        order = np.argsort(pvals)
        n = len(pvals)
        adj = np.empty(n)
        prev = 1.0
        for rank in range(n - 1, -1, -1):
            i = order[rank]
            prev = min(prev, pvals[i] * n / (rank + 1))
            adj[i] = prev
        q.loc[pv[ok].index] = adj
    out["q_bh"] = q
    return out


def main():
    OUT.mkdir(exist_ok=True)
    summaries, per_run = [], []

    # ---- BigTB, drug-level -------------------------------------------------
    bigtb_root = ROOT / "runs_nested_cv" / "bigtb_paper_hparams_baseline"
    drugs = sorted(p.name for p in (bigtb_root / "baseline").iterdir() if p.is_dir())
    arms = sorted(p.name for p in bigtb_root.iterdir() if p.is_dir())
    d = collect(bigtb_root, arms, drugs)
    d["benchmark"] = "BigTB"
    per_run.append(d)
    summaries.append(summarise(d, "BigTB", "drug"))
    print(f"BigTB: {len(d)} runs, {d.unit.nunique()} drugs, {d.arm.nunique()} arms")

    # ---- ProteinGym similarity100, protein-level ---------------------------
    pg_root = ROOT / "nested_validation" / "runs"
    pg_arms = sorted(p.name.replace("proteingym_similarity100_within5_", "")
                     for p in pg_root.glob("proteingym_similarity100_within5_*"))
    proteins = sorted(p.name for p in
                      (pg_root / "proteingym_similarity100_within5_baseline").iterdir() if p.is_dir())
    d = collect(pg_root, pg_arms, proteins,
                arm_dir_fmt="proteingym_similarity100_within5_{arm}")
    d["benchmark"] = "ProteinGym sim100"
    per_run.append(d)
    summaries.append(summarise(d, "ProteinGym sim100", "protein"))
    print(f"ProteinGym sim100: {len(d)} runs, {d.unit.nunique()} proteins, {d.arm.nunique()} arms")

    # ---- GB1 / GFP positive control and label swap, fold-level -------------
    for name, root, arms_pc in [
        ("positive_control", ROOT / "runs_nested_cv" / "positive_control",
         ["baseline", "equal_step_baseline", "single_mut"]),
        ("label_swap", ROOT / "runs_nested_cv" / "label_swap",
         ["baseline", "copied", "true", "shuffled"]),
    ]:
        if not root.exists():
            print(f"{name}: not present yet, skipping")
            continue
        for assay in ["gb1", "gfp"]:
            rows = []
            for arm in arms_pc:
                for fold in range(5):
                    auc = read_run(root / arm / assay / f"val_{fold}" / "final_results.json")
                    if auc is not None:
                        rows.append({"arm": arm, "unit": f"fold{fold}", "fold": fold, "auc": auc})
            if not rows:
                continue
            d = pd.DataFrame(rows)
            bench = f"{assay.upper()} ({name.replace('_', ' ')})"
            d["benchmark"] = bench
            per_run.append(d)
            s = summarise(d, bench, "fold")
            # 5 paired folds: Wilcoxon has no power, so report the sign count too.
            summaries.append(s)
            print(f"{bench}: {len(d)} runs, {d.arm.nunique()} arms")

    allruns = pd.concat(per_run, ignore_index=True)
    allsum = pd.concat(summaries, ignore_index=True)
    allruns.to_csv(OUT / "per_run_auc.csv", index=False)
    allsum.to_csv(OUT / "arm_summary.csv", index=False)

    pd.set_option("display.width", 200)
    for b in allsum.benchmark.unique():
        g = allsum[allsum.benchmark == b].sort_values("delta", ascending=False)
        print(f"\n{'='*96}\n{b}   (unit = {g.unit_type.iloc[0]}, n = {g.n_units.iloc[0]})\n{'='*96}")
        print(g[["label", "mean_auc", "delta", "ci_low", "ci_high",
                 "p_two_sided", "q_bh", "units_improved"]].to_string(index=False,
              float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {OUT/'per_run_auc.csv'} and {OUT/'arm_summary.csv'}")


if __name__ == "__main__":
    main()
