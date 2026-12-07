#!/usr/bin/env python
"""Figures 1C and S1, computed from the nested run outputs (never retyped).

Figure 1C - five-row contrast panel (forest plot):
    BigTB    score top 50% - duplication
    BigTB    score top 50% - matched random 50%
    Clinical score top 50% - duplication
    Clinical score top 50% - matched random 50%
    BigTB - clinical, on score top 50% - duplication
  Point = pooled delta over units and seeds; whisker = 95% interval resampling
  units AND seeds (analyse_seed_replication.boot_units_seeds; for the difference
  row compare_benchmarks.boot_diff with resample_seeds=True); three small dots =
  the per-seed means. Vertical line at zero.

Figure S1 - per-unit distribution of the same two contrasts on each benchmark:
  one point per unit (drug or protein) = its delta averaged over the 3 seeds,
  faint ticks = that unit's per-seed deltas. Same contrasts as 1C, so S1 is the
  unit-level view of 1C, not a comparison against baseline.

Clinical = sim30-rep (30 proteins, paper_results/sim30_rep_units.tsv), seeds 42/43/44.
Writes paper_results/figures_revision/fig1c_contrasts.{pdf,png},
fig_s1_per_unit.{pdf,png} and fig1c_values.csv (the plotted numbers, for checking
against Table 3b).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_results" / "figures_revision"
SEEDS = [42, 43, 44]
SUB = 30
SEED_C = {42: "#2c5f8a", 43: "#c77c3c", 44: "#6a994e"}  # same as fig_seeds.pdf


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = _load("analyse_seed_replication")
B = _load("compare_benchmarks")


def unit_seed(bench, mu):
    d = A.collect(bench, SEEDS, mu)
    us = d.groupby(["arm", "unit", "seed"], as_index=False).auc.mean()
    return us.pivot_table(index=["unit", "seed"], columns="arm", values="auc")


def delta(p, arm, ref):
    return (p[arm] - p[ref]).rename("delta").dropna()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = {"BigTB": unit_seed("bigtb", None), "Clinical": unit_seed("sim100", SUB)}
    REFS = [("equal_step_baseline", "duplication"), ("mut1_random50", "matched random 50%")]

    rows, unit_tabs = [], {}
    for bench, p in P.items():
        for ref, rlab in REFS:
            d = delta(p, "mut1_top50", ref)
            lo, hi = A.boot_units_seeds(d)
            ps = d.groupby("seed").mean()
            rows.append(dict(label=f"{bench}: score top 50% − {rlab}", bench=bench,
                             ref=rlab, delta=d.mean(), lo=lo, hi=hi,
                             **{f"seed{s}": ps[s] for s in SEEDS}))
            unit_tabs[(bench, rlab)] = d.unstack("seed")
    # Built by compare_benchmarks' own function so the bootstrap sees the same
    # array order and reproduces Table 3b's interval exactly.
    tb = B.unit_seed_delta("bigtb", "mut1_top50", "equal_step_baseline", SEEDS)
    ts = B.unit_seed_delta("sim100", "mut1_top50", "equal_step_baseline", SEEDS, SUB)
    lo, hi = B.boot_diff(tb, ts, rs=7, resample_seeds=True)  # rs=7 as in make_paper_v2_tables.py
    rows.append(dict(label="BigTB − clinical: top 50% − duplication", bench="diff",
                     ref="duplication", delta=tb.to_numpy().mean() - ts.to_numpy().mean(),
                     lo=lo, hi=hi,
                     **{f"seed{s}": tb[s].mean() - ts[s].mean() for s in SEEDS}))
    V = pd.DataFrame(rows)
    V.to_csv(OUT / "fig1c_values.csv", index=False)
    print(V.round(4).to_string(index=False))

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # ---------------- Figure 1C
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    n = len(V)
    ys = np.arange(n)[::-1].astype(float)
    ys[-1] -= 0.35  # separate the difference row from the four benchmark rows
    for y, (_, r) in zip(ys, V.iterrows()):
        ax.plot([r.lo, r.hi], [y, y], color="0.25", lw=1.4, solid_capstyle="butt", zorder=2)
        for e in (r.lo, r.hi):
            ax.plot([e, e], [y - 0.09, y + 0.09], color="0.25", lw=1.4, zorder=2)
        for k, s in enumerate(SEEDS):
            ax.scatter(r[f"seed{s}"], y + 0.16 + 0.08 * k, s=22, color=SEED_C[s],
                       edgecolor="white", linewidth=0.6, zorder=3,
                       label=f"seed {s}" if y == ys[0] else None)
        ax.scatter(r.delta, y, marker="D", s=34, color="0.1", edgecolor="white",
                   linewidth=0.8, zorder=4, label="pooled Δ, 95% interval (units + seeds)"
                   if y == ys[0] else None)
    ax.axvline(0, color="0.55", lw=0.9, ls="--", zorder=1)
    ax.axhline((ys[-2] + ys[-1]) / 2, color="0.85", lw=0.8, zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels(V.label)
    ax.set_xlabel("Δ AUROC")
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.92", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, frameon=False,
              fontsize=7.5, handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1c_contrasts.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure S1
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1]})
    rng = np.random.default_rng(0)
    for ax, bench in zip(axes, ["BigTB", "Clinical"]):
        for k, (ref, rlab) in enumerate(REFS):
            t = unit_tabs[(bench, rlab)]
            m = t.mean(axis=1)
            jit = rng.uniform(-0.12, 0.12, size=len(m))
            for j, (u, row) in enumerate(t.iterrows()):
                ax.plot([k + jit[j]] * 2, [row.min(), row.max()], color="0.8", lw=0.8, zorder=1)
            ax.scatter(k + jit, m, s=20, color="0.2", edgecolor="white", linewidth=0.5,
                       zorder=3)
            ax.plot([k - 0.25, k + 0.25], [m.median()] * 2, color="0.05", lw=2.0, zorder=4,
                    label="median over units" if (bench, k) == ("BigTB", 0) else None)
            up = int((m > 0).sum())
            ax.text(k, 1.02, f"{up}/{len(m)} above 0", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7.5, color="0.3")
            if bench == "BigTB":
                for j, (u, val) in enumerate(m.items()):
                    if abs(val) > 0.04:
                        ax.annotate(u, (k + jit[j], val), xytext=(4, 0),
                                    textcoords="offset points", fontsize=6.5, va="center",
                                    color="0.35")
        ax.axhline(0, color="0.55", lw=0.9, ls="--", zorder=0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["top 50% −\nduplication", "top 50% −\nmatched random"])
        ax.set_xlim(-0.6, 1.6)
        n_u = len(unit_tabs[(bench, "duplication")])
        ax.set_title(f"{bench} ({n_u} {'drugs' if bench == 'BigTB' else 'proteins'})",
                     fontsize=9, pad=14)
        ax.grid(axis="y", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Δ AUROC per unit (mean of 3 seeds)")
    axes[0].plot([], [], color="0.8", lw=0.8, label="range over the 3 seeds")
    axes[0].legend(loc="lower right", frameon=False, fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_s1_per_unit.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
