"""Figure: why one seed cannot settle this.

Left   - primary contrast (rank-filtered minus duplication) at each seed, both benchmarks.
Centre - the same contrast per drug, one marker per seed, ordered by the drug's baseline.
Right  - the unaugmented baseline per unit and seed, showing where it is unstable.
"""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44]; SUB = 30
spec = importlib.util.spec_from_file_location("A", ROOT/"scripts"/"analyse_seed_replication.py")
A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)

def panel(bench, mu=None):
    d = A.collect(bench, SEEDS, mu)
    us = d.groupby(["arm","unit","seed"], as_index=False).auc.mean()
    return us.pivot_table(index=["unit","seed"], columns="arm", values="auc")

pb, ps = panel("bigtb"), panel("sim100", SUB)
C = {42:"#2c5f8a", 43:"#c77c3c", 44:"#6a994e"}
fig, ax = plt.subplots(1, 3, figsize=(13.2, 3.5))

# --- left: per-seed primary contrast
for k,(tag,p) in enumerate([("Resistance\n(8 drugs)", pb), ("Clinical\n(30 proteins)", ps)]):
    dl = (p["mut1_top50"] - p["equal_step_baseline"]).rename("d")
    t = dl.unstack("seed")
    for s in SEEDS:
        ax[0].scatter(k + (SEEDS.index(s)-1)*0.13, t[s].mean(), color=C[s], s=46,
                      zorder=3, label=f"seed {s}" if k==0 else None)
    lo, hi = A.boot_units_seeds(dl)
    ax[0].errorbar(k, dl.mean(), yerr=[[dl.mean()-lo],[hi-dl.mean()]], color="0.25",
                   capsize=4, lw=1.4, zorder=2)
    ax[0].scatter(k, dl.mean(), marker="D", color="0.15", s=30, zorder=4)
ax[0].axhline(0, color="0.6", lw=0.9, ls="--")
ax[0].set_xticks([0,1]); ax[0].set_xticklabels(["Resistance\n(8 drugs)","Clinical\n(30 proteins)"])
ax[0].set_ylabel("AUC, filtered $-$ duplication")
ax[0].set_title("Primary contrast by seed", fontsize=10)
ax[0].legend(frameon=False, fontsize=8, loc="upper right")
ax[0].set_xlim(-0.5, 1.5)

# --- centre: per-drug
bm = pb["baseline"].groupby("unit").mean().sort_values()
dl = (pb["mut1_top50"] - pb["equal_step_baseline"]).unstack("seed")
y = np.arange(len(bm))
for s in SEEDS:
    ax[1].scatter(dl.loc[bm.index, s], y, color=C[s], s=38, zorder=3)
ax[1].axvline(0, color="0.6", lw=0.9, ls="--")
ax[1].set_yticks(y); ax[1].set_yticklabels(
    [f"{u[:12]}  ({bm[u]:.2f})" for u in bm.index], fontsize=8)
ax[1].set_xlabel("AUC, filtered $-$ duplication")
ax[1].set_title("Per drug (baseline AUC in brackets)", fontsize=10)

# --- right: baseline stability
for k,(lab,p) in enumerate([("drugs", pb), ("proteins", ps)]):
    b = p["baseline"].unstack("seed")
    sd = b.std(axis=1, ddof=1)
    ax[2].scatter(b.mean(axis=1), sd, s=26, alpha=0.75,
                  color="#2c5f8a" if k==0 else "#c77c3c", label=lab, zorder=3)
ax[2].axhline(0, color="0.6", lw=0.9, ls="--")
ax[2].set_xlabel("mean unaugmented baseline AUC")
ax[2].set_ylabel("s.d. across seeds")
ax[2].set_title("Baseline instability by unit", fontsize=10)
ax[2].legend(frameon=False, fontsize=8)

for a in ax: a.spines[["top","right"]].set_visible(False)
fig.tight_layout()
out = ROOT/"paper_results"/"figures"/"fig_seeds.pdf"; out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, bbox_inches="tight"); print("wrote", out)
