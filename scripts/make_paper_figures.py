"""Produce every figure in the paper from the aggregated result tables.

Inputs  paper_results/arm_summary.csv, paper_results/per_run_auc.csv,
        runs_nested_cv/label_copy_fidelity_panel.csv,
        datasets/proteingym_engineering/labelswap_manifest.csv
Outputs paper_results/figures/*.pdf

Figures are sized for a two-column layout: 3.25in single column,
6.75in full width, 8pt tick labels, 9pt axis labels.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "paper_results"
FIG = ROOT / "paper_results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
})
C_NULL = "#4C6EF5"     # arms that add synthetic mutations
C_CTRL = "#F08C00"     # duplication control: adds volume, no new content
C_BASE = "#495057"
C_TRUE = "#2F9E44"
C_SHUF = "#C92A2A"

ORDER_IDX = {a: i for i, a in enumerate(
    ["single_mut", "mut1_0p01", "mut1_top50", "mut1_random50", "mut1_llr0",
     "mut1_llr_top50", "mut1_llr_random50", "equal_step_baseline",
     "copied", "true", "shuffled"])}


SHORT = {
    "single_mut": "unfilt.", "mut1_0p01": "score$>$.01", "mut1_top50": "score top50",
    "mut1_random50": "rand50", "mut1_llr0": "LLR$>$0", "mut1_llr_top50": "LLR top50",
    "mut1_llr_random50": "rand50$^\\dagger$", "equal_step_baseline": "DUP",
    "copied": "copied", "true": "true", "shuffled": "shuf",
}


def fig_forest():
    """Delta AUC against baseline: one compact panel per benchmark, arms on x."""
    s = pd.read_csv(RES / "arm_summary.csv")
    s = s[s.arm != "baseline"]
    panels = [("BigTB", "BigTB (8 drugs)"),
              ("ProteinGym sim100", "ProteinGym clinical (100 proteins)"),
              ("GB1 (positive control)", "GB1 (5 folds)"),
              ("GFP (positive control)", "GFP (5 folds)")]
    panels = [(b, t) for b, t in panels if not s[s.benchmark == b].empty]
    if not panels:
        print("forest: no data"); return

    # Each panel gets its own y-scale: the effects differ by an order of magnitude
    # between benchmarks, and a shared axis flattens the two large ones to a line.
    widths = [max(len(s[s.benchmark == b]), 2.5) for b, _ in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.75, 2.5), sharey=False,
                             gridspec_kw={"width_ratios": widths})
    axes = np.atleast_1d(axes)
    for ax, (b, title) in zip(axes, panels):
        g = s[s.benchmark == b].copy()
        g["ord"] = [ORDER_IDX.get(a, 99) for a in g.arm]
        g = g.sort_values("ord")
        x = np.arange(len(g))
        for xi, (_, r) in zip(x, g.iterrows()):
            col = C_CTRL if not r.adds_mutations else C_NULL
            lo = r.ci_low if np.isfinite(r.ci_low) else r.delta
            hi = r.ci_high if np.isfinite(r.ci_high) else r.delta
            ax.plot([xi, xi], [lo, hi], color=col, lw=1.3, solid_capstyle="round", zorder=2)
            ax.plot([xi], [r.delta], "o", color=col, ms=4.0, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.5)
        ax.axhline(0, color="black", lw=0.7, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(a, a) for a in g.arm], rotation=90, fontsize=6.4)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-0.8, len(g) - 0.2)
        lo = min(g.ci_low.min(), 0.0)
        hi = max(g.ci_high.max(), 0.0)
        pad = 0.18 * (hi - lo) if hi > lo else 0.01
        ax.set_ylim(lo - pad, hi + pad)
        ax.tick_params(axis="y", labelsize=6.8)
    axes[0].set_ylabel("$\\Delta$ AUC vs.\\ no augmentation")
    h = [plt.Line2D([], [], color=C_NULL, marker="o", ls="-", ms=4, lw=1.3),
         plt.Line2D([], [], color=C_CTRL, marker="o", ls="-", ms=4, lw=1.3)]
    fig.legend(h, ["adds synthetic mutations", "duplication control (no new content)"],
               loc="lower center", ncol=2, frameon=False, handlelength=1.5,
               fontsize=7, bbox_to_anchor=(0.5, -0.045))
    fig.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "fig_forest.pdf")
    print("wrote fig_forest.pdf")


def fig_label_fidelity():
    """Positive rate of parent singles against the doubles they generate, per assay."""
    # Panel v2 records the positive rate of BOTH sides over the same parent-child
    # pairs, so the comparison is pair-matched rather than reconstructed.
    p = RES / "label_copy_fidelity_panel_v2.csv"
    if not p.exists():
        print("fidelity: no panel v2"); return
    d = pd.read_csv(p).dropna(subset=["pos_rate_copied", "pos_rate_true"]).copy()
    d["pos_rate_singles"] = d.pos_rate_copied
    d["pos_rate_doubles"] = d.pos_rate_true
    d["n_pairs"] = d.n_pairs_binarised

    fig, ax = plt.subplots(figsize=(3.25, 2.7))
    lim = [0, 1]
    ax.plot(lim, lim, color="black", lw=0.7, ls="--", zorder=1)
    for tsub, mk, lab, col in [(True, "o", "Tsuboyama 2023 stability", "#868E96"),
                               (False, "D", "function / fitness", "#1864AB")]:
        g = d[d.is_tsuboyama == tsub]
        ax.scatter(g.pos_rate_singles, g.pos_rate_doubles, s=np.clip(g.n_pairs / 2500, 6, 90),
                   marker=mk, c=col, alpha=0.75, linewidths=0.3, edgecolors="white",
                   label=f"{lab} (n={len(g)})", zorder=2)
    below = int((d.pos_rate_doubles < d.pos_rate_singles).sum())
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("positive rate, parent singles")
    ax.set_ylabel("positive rate, measured doubles")
    ax.set_title(f"doubles are less positive in {below} of {len(d)} assays", fontsize=8.5,
                 pad=4)
    ax.legend(loc="lower right", frameon=False, handletextpad=0.2, borderpad=0.1,
              labelspacing=0.3)
    ax.text(0.03, 0.95, "marker area $\\propto$ measured pairs", fontsize=6.5,
            ha="left", va="top", transform=ax.transAxes, color="#555555")
    fig.savefig(FIG / "fig_label_fidelity.pdf")
    print(f"wrote fig_label_fidelity.pdf ({below}/{len(d)} below diagonal)")


def fig_label_swap():
    """The mechanism test: same synthetic sequences, three different labels."""
    r = RES / "per_run_auc.csv"
    if not r.exists():
        print("labelswap: no runs"); return
    d = pd.read_csv(r)
    d = d[d.benchmark.str.contains("label swap", na=False)]
    if d.empty:
        print("labelswap: not finished yet"); return

    arms = ["baseline", "copied", "true", "shuffled"]
    names = ["no\naugmentation", "copied\nlabel", "true measured\nlabel", "shuffled\nlabel"]
    cols = [C_BASE, C_NULL, C_TRUE, C_SHUF]
    assays = [a for a in ["GB1", "GFP"] if any(d.benchmark.str.startswith(a))]

    fig, axes = plt.subplots(1, len(assays), figsize=(3.25 * len(assays), 3.0), squeeze=False)
    for ax, assay in zip(axes[0], assays):
        g = d[d.benchmark.str.startswith(assay)]
        base = g[g.arm == "baseline"].set_index("fold").auc
        for i, (arm, col) in enumerate(zip(arms, cols)):
            a = g[g.arm == arm]
            if a.empty:
                continue
            ax.bar(i, a.auc.mean(), width=0.62, color=col, alpha=0.3,
                   edgecolor=col, linewidth=1.0, zorder=1)
            jit = np.linspace(-0.16, 0.16, len(a))
            ax.scatter(i + jit, a.auc, s=11, color=col, zorder=3,
                       linewidths=0.4, edgecolors="white")
        ax.axhline(base.mean(), color=C_BASE, lw=0.7, ls=":", zorder=2)
        ax.axhline(0.5, color="#ADB5BD", lw=0.6, ls="--", zorder=0)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(names, fontsize=8.0)
        ax.set_ylabel("outer-test AUC" if assay == assays[0] else "")
        ax.set_title(assay, fontsize=9)
        ax.set_ylim(0.3, 0.85)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "fig_label_swap.pdf")
    print("wrote fig_label_swap.pdf")


def fig_optimism():
    """How far the copied label's positive rate sits above the truth, per fold."""
    p = ROOT / "datasets" / "proteingym_engineering" / "labelswap_manifest.csv"
    if not p.exists():
        print("optimism: no manifest"); return
    m = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(3.25, 2.2))
    for i, (assay, g) in enumerate(m.groupby("assay")):
        x = np.arange(len(g)) + i * (len(g) + 1)
        ax.plot(x, g.pos_rate_copied, "o-", ms=3.5, lw=1.0, color=C_NULL,
                label="copied label" if i == 0 else None)
        ax.plot(x, g.pos_rate_true, "s-", ms=3.5, lw=1.0, color=C_TRUE,
                label="true measured label" if i == 0 else None)
        ax.fill_between(x, g.pos_rate_true, g.pos_rate_copied, color=C_NULL, alpha=0.12)
        ax.text(x.mean(), 0.60, assay.upper(), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks([]); ax.set_ylim(0.55, 1.0)
    ax.set_ylabel("fraction labelled functional")
    ax.set_xlabel("outer fold")
    ax.legend(loc="lower right", frameon=False, ncol=1)
    fig.savefig(FIG / "fig_optimism.pdf")
    print("wrote fig_optimism.pdf")


if __name__ == "__main__":
    fig_forest()
    fig_label_fidelity()
    fig_optimism()
    fig_label_swap()
