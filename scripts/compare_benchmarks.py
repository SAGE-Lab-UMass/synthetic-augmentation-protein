"""Direct BigTB-minus-ProteinGym comparison of the augmentation effect.

"Significant on BigTB, not significant on ProteinGym" does not establish that the two
benchmarks differ. Two intervals that straddle each other's point estimates can easily
produce that pattern with no real difference, and the comparison that the claim actually
needs is the difference of the two effects, with its own uncertainty.

So this computes, for a chosen arm-versus-reference contrast:

    D(seed) = mean_over_drugs    delta_bigtb(drug, seed)
            - mean_over_proteins delta_sim100(protein, seed)

reported per seed and pooled, with a bootstrap that resamples drugs and proteins
independently (they are separate unit populations) and, for the pooled figure, seeds as
well. Deltas are formed within (unit, seed) after averaging that unit's five folds, so
pairing over the cross-validation partition is preserved exactly as in the per-benchmark
analysis.

Both benchmarks must be analysed over the same unit sets used for training: pass
--sim100-max-units when the ProteinGym side is a subset replication, so seed 42 is
restricted to those same proteins instead of all 100.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = _load("analyse_seed_replication")


def unit_seed_delta(benchmark, arm, ref, seeds, max_units=None):
    """delta[unit, seed] for one contrast, folds averaged within (unit, seed)."""
    d = A.collect(benchmark, seeds, max_units)
    if d.empty:
        return None
    us = d.groupby(["arm", "unit", "seed"], as_index=False).auc.mean()
    p = us.pivot_table(index=["unit", "seed"], columns="arm", values="auc")
    if arm not in p.columns or ref not in p.columns:
        return None
    t = (p[arm] - p[ref]).unstack("seed").dropna(how="any")
    return t if len(t) else None


def boot_diff(tb, ts, n=20000, rs=0, resample_seeds=False):
    """Resample drugs and proteins independently; optionally seeds too."""
    Ab, As = tb.to_numpy(), ts.to_numpy()
    Ub, S = Ab.shape
    Us = As.shape[0]
    rng = np.random.default_rng(rs)
    out = np.empty(n)
    for k in range(n):
        si = rng.integers(0, S, size=S) if resample_seeds else np.arange(S)
        bi = rng.integers(0, Ub, size=Ub)
        pi = rng.integers(0, Us, size=Us)
        out[k] = Ab[np.ix_(bi, si)].mean() - As[np.ix_(pi, si)].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="mut1_top50")
    # equal_step_baseline first: it is the PRIMARY contrast per
    # paper_results/prereg_sim100_replication.md. The rest are secondary/descriptive.
    ap.add_argument("--refs", nargs="+", default=["equal_step_baseline", "baseline",
                                                  "mut1_random50"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--sim100-max-units", type=int, default=None)
    a = ap.parse_args()

    for ref in a.refs:
        print(f"\n{'='*92}\n{A.LABEL.get(a.arm, a.arm)}  vs  {A.LABEL.get(ref, ref)}"
              f"\n{'='*92}")
        tb = unit_seed_delta("bigtb", a.arm, ref, a.seeds)
        ts = unit_seed_delta("sim100", a.arm, ref, a.seeds, a.sim100_max_units)
        if tb is None or ts is None:
            print("  insufficient runs on one benchmark"); continue
        shared = [s for s in tb.columns if s in ts.columns]
        if not shared:
            print(f"  no seed present on BOTH benchmarks (bigtb {list(tb.columns)}, "
                  f"sim100 {list(ts.columns)}) -- cannot compare per seed yet")
            continue
        tb, ts = tb[shared], ts[shared]
        print(f"  units: {len(tb)} drugs, {len(ts)} proteins | seeds on both: {shared}")
        print(f"\n  {'seed':>6}{'BigTB':>11}{'ProteinGym':>13}{'difference':>13}"
              f"{'95% CI (units)':>22}")
        for s in shared:
            b, p = tb[[s]], ts[[s]]
            lo, hi = boot_diff(b, p, rs=int(s))
            print(f"  {s:>6}{b.mean().iloc[0]:>+11.4f}{p.mean().iloc[0]:>+13.4f}"
                  f"{b.mean().iloc[0]-p.mean().iloc[0]:>+13.4f}"
                  f"   [{lo:+.4f},{hi:+.4f}]")
        if len(shared) > 1:
            lo, hi = boot_diff(tb, ts, rs=7, resample_seeds=True)
            d = tb.to_numpy().mean() - ts.to_numpy().mean()
            print(f"\n  pooled over {len(shared)} seeds: difference {d:+.4f}"
                  f"   [{lo:+.4f},{hi:+.4f}]  (units + seeds resampled)")
            per = [tb[[s]].mean().iloc[0] - ts[[s]].mean().iloc[0] for s in shared]
            print(f"  per-seed differences: "
                  + "  ".join(f"s{s}:{v:+.4f}" for s, v in zip(shared, per))
                  + f"   same sign: {len(set(np.sign(per))) == 1}")
        else:
            print("\n  only one shared seed -- no seed uncertainty available; "
                  "this is a point estimate, not evidence of a benchmark difference")


if __name__ == "__main__":
    main()
