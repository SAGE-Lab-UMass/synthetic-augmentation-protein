"""Seed replication analysis, with fold and seed treated as separate variance sources.

The earlier analysis pooled seed x fold observations as if they were independent
replicates. They are not: the five folds are one cross-validation partition of a single
dataset, and seeds re-randomise training on that same partition. This script keeps the
two apart.

Structure:

  1. Within each (unit, seed), average the five folds. A CV partition estimates one
     number for that unit under that seed; its folds are not replications of each other.
  2. Form the arm's delta against baseline within (unit, seed), so pairing over the
     split is preserved exactly.
  3. The primary estimate is the mean over UNITS of those deltas, with a bootstrap
     interval resampling units -- units are the independent sampling dimension (drugs,
     proteins).
  4. Seed is reported as its own axis: the per-seed unit-mean delta is listed for every
     seed, so a result that only exists at one seed is visible rather than averaged
     away.
  5. A variance decomposition reports how much of the spread in per-(unit, seed) deltas
     sits between units versus between seeds within a unit.

Direct contrasts are reported alongside baseline contrasts, because the questions that
matter are augmentation-versus-duplication and rank-filtering-versus-matched-random,
neither of which is answered by comparing each arm to baseline.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_results"
ARMS = ["baseline", "equal_step_baseline", "mut1_top50", "mut1_random50",
        "mut1_llr_top50", "mut1_llr_random50"]
LABEL = {
    "baseline": "no augmentation",
    "equal_step_baseline": "duplication control",
    "mut1_top50": "ESM score, top 50%",
    "mut1_random50": "random 50% (control)",
    "mut1_llr_top50": "ESM LLR, top 50%",
    "mut1_llr_random50": "random 50% (control)",
}
SEED42_ROOT = {
    "bigtb": lambda arm, unit, fold:
        ROOT / "runs_nested_cv" / "bigtb_paper_hparams_baseline" / arm / unit / f"val_{fold}",
    "sim100": lambda arm, unit, fold:
        ROOT / "nested_validation" / "runs" / f"proteingym_similarity100_within5_{arm}"
        / unit / f"val_{fold}",
}


def read_auc(p: Path):
    f = p / "final_results.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    if r.get("metric_role") != "untouched_outer_test":
        raise SystemExit(f"{f}: metric_role={r.get('metric_role')!r}")
    return float(r["outer_test_auc"])


def units_for(benchmark, max_units=None):
    """Unit list, optionally the SAME deterministic subset the runner used.

    Imported from the runner rather than reimplemented, so the analysis cannot
    silently disagree with which units were actually trained. Without this, a
    subset run would be compared against all 100 seed-42 proteins -- seed 42 on
    the full set versus seeds 43/44 on a subset is not a paired comparison.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_runner", Path(__file__).with_name("run_seed_replication_shard.py"))
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner.units(benchmark, max_units)


def collect(benchmark, seeds, max_units=None):
    rows = []
    for seed in seeds:
        for arm in ARMS:
            for unit in units_for(benchmark, max_units):
                for fold in range(5):
                    if seed == 42:
                        p = SEED42_ROOT[benchmark](arm, unit, fold)
                    else:
                        p = (ROOT / "runs_seed_replication" / benchmark / f"seed{seed}"
                             / arm / unit / f"val_{fold}")
                    a = read_auc(p)
                    if a is not None:
                        rows.append({"seed": seed, "arm": arm, "unit": unit,
                                     "fold": fold, "auc": a})
    return pd.DataFrame(rows)


def boot_units(per_unit_delta, seed=0, n=10000):
    """Bootstrap over units -- the independent sampling dimension."""
    x = np.asarray(per_unit_delta, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_units_seeds(delta_us, n=20000, rs=0):
    """Resample UNITS and SEEDS jointly.

    A unit-only bootstrap holds the realised seeds fixed, so its interval describes
    "another sample of drugs, these three seeds" rather than "another sample of drugs
    and another sample of training runs". Both sources are live here, so the reported
    interval resamples both. With 3 seeds the seed dimension is coarse; that is a
    reason to call the interval wide, not a reason to omit the source.
    """
    t = delta_us.unstack("seed")
    A = t.to_numpy()
    if A.ndim != 2 or min(A.shape) < 2 or not np.isfinite(A).all():
        return (np.nan, np.nan)
    U, S = A.shape
    rng = np.random.default_rng(rs)
    ui = rng.integers(0, U, size=(n, U))
    si = rng.integers(0, S, size=(n, S))
    means = np.array([A[np.ix_(ui[k], si[k])].mean() for k in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def var_components(delta_us):
    """Between-unit and between-seed variance, and the SE combining both."""
    A = delta_us.unstack("seed").to_numpy()
    if A.ndim != 2 or min(A.shape) < 2:
        return (np.nan, np.nan, np.nan)
    gm = A.mean(); U, S = A.shape
    vu = float(((A.mean(axis=1) - gm) ** 2).mean())
    vs = float(((A.mean(axis=0) - gm) ** 2).mean())
    return vu, vs, float(np.sqrt(vu / U + vs / S))


def contrast(unit_seed, arm, ref, seeds):
    """Paired delta of `arm` against `ref` at (unit, seed), then summarised."""
    a = unit_seed[unit_seed.arm == arm].set_index(["unit", "seed"]).auc
    b = unit_seed[unit_seed.arm == ref].set_index(["unit", "seed"]).auc
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return None
    d = (a[common] - b[common]).rename("delta").reset_index()
    per_unit = d.groupby("unit").delta.mean()
    per_seed = d.groupby("seed").delta.mean()
    lo, hi = boot_units(per_unit.to_numpy())
    dus = d.set_index(["unit", "seed"]).delta
    lo2, hi2 = boot_units_seeds(dus)
    vu_c, vs_c, se2 = var_components(dus)
    # variance between units vs between seeds within unit
    gm = d.delta.mean()
    v_unit = float(((per_unit - gm) ** 2).mean())
    resid = d.delta - d.unit.map(per_unit)
    v_within = float((resid ** 2).mean())
    return {
        "arm": arm, "ref": ref, "n_units": int(per_unit.notna().sum()),
        "n_obs": len(d), "delta": float(gm), "ci_low": lo, "ci_high": hi,
        "ci_low_units_seeds": lo2, "ci_high_units_seeds": hi2,
        "se_two_source": se2, "var_seed_share": (vs_c / (vu_c + vs_c)
                                                 if (vu_c + vs_c) > 0 else float("nan")),
        "units_improved": int((per_unit > 0).sum()),
        "per_seed": {int(k): float(v) for k, v in per_seed.items()},
        "seeds_same_sign": bool(len(set(np.sign(per_seed.to_numpy()))) == 1),
        "var_between_units": v_unit, "var_within_unit_across_seeds": v_within,
    }


def report(benchmark, seeds, max_units=None):
    d = collect(benchmark, seeds, max_units)
    if d.empty:
        print(f"{benchmark}: no runs found yet"); return None
    have = d.groupby(["seed", "arm"]).size().unstack(fill_value=0)
    expected = len(units_for(benchmark, max_units)) * 5
    print(f"\n{'='*100}\n{benchmark.upper()}  "
          f"(expected {expected} runs per seed/arm)\n{'='*100}")
    print(have.to_string(), "\n")
    complete = [s for s in seeds
                if s in have.index and (have.loc[s] == expected).all()]
    print(f"complete seeds: {complete or 'none'}")
    if not complete:
        print("  -> not enough complete seeds to analyse yet")
        return None

    d = d[d.seed.isin(complete)]
    unit_seed = d.groupby(["arm", "unit", "seed"], as_index=False).auc.mean()

    rows = []
    print(f"\n  {'contrast':<46}{'delta':>9}{'95% CI (units)':>21}"
          f"{'95% CI (units+seeds)':>23}{'units up':>10}{'same sign':>11}")
    pairs = [(a, "baseline") for a in ARMS if a != "baseline"]
    pairs += [("mut1_top50", "equal_step_baseline"),
              ("mut1_llr_top50", "equal_step_baseline"),
              # the matched random controls against duplication too: without these the
              # "filtering helps in practice" question cannot be separated from
              # "adding any real content helps"
              ("mut1_random50", "equal_step_baseline"),
              ("mut1_llr_random50", "equal_step_baseline"),
              ("mut1_top50", "mut1_random50"),
              ("mut1_llr_top50", "mut1_llr_random50")]
    for arm, ref in pairs:
        r = contrast(unit_seed, arm, ref, complete)
        if r is None:
            continue
        r["benchmark"] = benchmark
        rows.append(r)
        name = f"{LABEL.get(arm, arm)} vs {LABEL.get(ref, ref)}"
        print(f"  {name:<46}{r['delta']:>+9.4f}   [{r['ci_low']:+.4f},{r['ci_high']:+.4f}]"
              f"    [{r['ci_low_units_seeds']:+.4f},{r['ci_high_units_seeds']:+.4f}]"
              f"{r['units_improved']:>7}/{r['n_units']}{str(r['seeds_same_sign']):>11}")
    print(f"\n  per-seed unit-mean deltas (a result present at only one seed is not a result):")
    for r in rows:
        ps = "  ".join(f"s{k}:{v:+.4f}" for k, v in sorted(r["per_seed"].items()))
        print(f"    {LABEL.get(r['arm'], r['arm'])} vs {LABEL.get(r['ref'], r['ref'])}: {ps}")
    print(f"\n  variance of the (unit, seed) delta:")
    for r in rows[:len(ARMS) - 1]:
        tot = r["var_between_units"] + r["var_within_unit_across_seeds"]
        frac = r["var_between_units"] / tot if tot > 0 else float("nan")
        print(f"    {LABEL.get(r['arm'], r['arm']):<26} between units {frac*100:5.1f}% | "
              f"within unit across seeds {(1-frac)*100:5.1f}%")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", default=["bigtb", "sim100"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--max-units", type=int, default=None,
                    help="Restrict to the same deterministic unit subset the runner "
                         "used, for EVERY seed including 42. Required when a subset "
                         "replication is analysed, or seed 42 would be averaged over "
                         "more units than seeds 43/44 and the comparison is unpaired.")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    out = [r for r in (report(b, a.seeds, a.max_units) for b in a.benchmarks)
           if r is not None]
    if out:
        df = pd.concat(out, ignore_index=True)
        df.drop(columns=["per_seed"]).to_csv(OUT / "seed_replication_summary.csv", index=False)
        print(f"\nwrote {OUT/'seed_replication_summary.csv'}")


if __name__ == "__main__":
    main()
