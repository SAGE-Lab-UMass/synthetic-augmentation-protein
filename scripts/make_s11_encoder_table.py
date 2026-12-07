#!/usr/bin/env python3
"""Generate the S11 encoder-adaptation table from the VERIFIED run outputs.

Answers "why not fine-tune the PLM instead of augmenting?" with data.

Why this script exists: an earlier version of this table was hand-typed, and
it came from the wrong run set -- results/augmentation/, which covers 10 drugs (adding
capreomycin and amikacin) on a much larger cohort (rifampicin 17,582 rows
against the paper's 661 isolates). This script reads results/augmentation_
verified/ instead, whose configs point at
synthetic-augmentation-protein/datasets/legacy_schema_verified, i.e. the
paper's own cohort; its per-drug counts match the paper's Table 1 exactly.

PAIRING CAVEAT, measured and handled here rather than described in prose: the
frozen baseline needs precomputed embeddings for every gene of a drug, and the
gyrB bank covers only 37 of the 47 levofloxacin isolates, so the frozen arm
runs levofloxacin on 37 isolates (29 train / 8 test) while the adapted arms,
which embed from sequence, use all 47 (37 / 10). Levofloxacin is therefore NOT
a paired unit. It is also the smallest task, and it alone flips the sign of two
arms. The script reports the 7 properly paired drugs as primary and the all-8
figure beside it, and refuses to print only one of them.

Intervals are a paired bootstrap over DRUGS, the paper's unit. The per-drug
bootstrap_stats.csv files in the run directories resample test examples within
a drug and so cannot give an interval on a mean across drugs.

Protocol note for whoever writes the caption: these runs are a single
stratified 80/20 isolate-level split per drug, one seed, no nested CV, and a
token-level CNN over ESM-2 (8M) embeddings. They are not comparable with the
paper's Table 3 and belong in the supplement.

Usage:
    python3 scripts/make_s11_encoder_table.py
Outputs (all regenerated, nothing hand-typed):
    paper_results/s11_encoder_adaptation.csv   per-drug, every arm
    paper_results/s11_encoder_summary.csv      per-arm means and deltas
    stdout                                     markdown table
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = (
    REPO_ROOT.parents[1]
    / "homolog_augmentation" / "protein_augment"
    / "results" / "augmentation_verified"
)
OUT_CSV = REPO_ROOT / "paper_results" / "s11_encoder_adaptation.csv"
OUT_SUMMARY = REPO_ROOT / "paper_results" / "s11_encoder_summary.csv"

BASELINE = "frozen"
ARMS = {
    "frozen": ("bigtb_frozen_esm320_verified", "Frozen ESM-2 embeddings"),
    "lastlayer": ("bigtb_evo_lastlayer_tokencnn_verified", "Last-layer adaptation"),
    "pooled_lora": ("bigtb_evo_lora_tokencnn_verified", "Pooled LoRA"),
    "drugwise_lora": ("bigtb_evo_lora_tokencnn_drugwise_verified", "Drug-specific LoRA"),
}
# Dropped from the paired analysis: the frozen arm and the adapted arms do not
# use the same isolates here (see the module docstring).
UNPAIRED = ["levofloxacin"]
N_BOOT = 10000
SEED = 20261203


def load_per_drug() -> pd.DataFrame:
    frames = []
    for arm, (dirname, label) in ARMS.items():
        path = RESULTS / dirname / "summary_metrics.csv"
        if not path.exists():
            raise FileNotFoundError(f"missing verified run output: {path}")
        df = pd.read_csv(path)[["drug", "n_train", "n_test", "auroc", "auprc"]]
        df.insert(0, "arm", arm)
        df.insert(1, "arm_label", label)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV.relative_to(REPO_ROOT)}")
    return out


def check_pairing(per_drug: pd.DataFrame) -> list[str]:
    """Any drug whose test-set size differs between arms is not paired."""
    sizes = per_drug.pivot(index="drug", columns="arm", values="n_test")
    mismatched = sizes[sizes.nunique(axis=1) > 1]
    if not mismatched.empty:
        print("\n[CHECK] drugs whose n_test differs across arms (not paired):")
        print(mismatched.to_string())
    unexpected = sorted(set(mismatched.index) - set(UNPAIRED))
    if unexpected:
        raise SystemExit(
            f"[CHECK] FAILED: unexpected unpaired drugs {unexpected}. "
            "Investigate before reporting; do not widen UNPAIRED to silence this."
        )
    missing = sorted(set(UNPAIRED) - set(mismatched.index))
    if missing:
        print(f"[CHECK] {missing} no longer mismatch -- the embedding gap may be fixed; "
              "if so, remove them from UNPAIRED and rerun.")
    return sorted(mismatched.index)


def paired_ci(deltas: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    n = len(deltas)
    if n < 2:
        return float("nan"), float("nan")
    draws = rng.integers(0, n, size=(N_BOOT, n))
    means = deltas[draws].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(per_drug: pd.DataFrame, drop: list[str]) -> pd.DataFrame:
    wide = per_drug.pivot(index="drug", columns="arm", values=["auroc", "auprc"])
    wide = wide.drop(index=drop, errors="ignore")
    rows = []
    for arm, (_, label) in ARMS.items():
        row = {
            "arm": arm,
            "arm_label": label,
            "n_drugs": int(wide["auroc"][arm].notna().sum()),
            "auroc": wide["auroc"][arm].mean(),
            "auprc": wide["auprc"][arm].mean(),
        }
        if arm != BASELINE:
            d_auroc = (wide["auroc"][arm] - wide["auroc"][BASELINE]).dropna().to_numpy()
            d_auprc = (wide["auprc"][arm] - wide["auprc"][BASELINE]).dropna().to_numpy()
            lo, hi = paired_ci(d_auroc)
            row.update(
                d_auroc=d_auroc.mean(),
                ci_low=lo,
                ci_high=hi,
                drugs_up=int((d_auroc > 0).sum()),
                d_auprc=d_auprc.mean(),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(x: float, places: int = 3, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "---"
    return f"{x:+.{places}f}" if signed else f"{x:.{places}f}"


def markdown(summary: pd.DataFrame, label: str) -> str:
    lines = [
        f"**{label}**",
        "",
        "| Encoder | AUROC | d AUROC [95% CI] | drugs up | AUPRC | d AUPRC |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in summary.iterrows():
        ci = (
            "---"
            if pd.isna(r.get("ci_low"))
            else f"{fmt(r['d_auroc'], signed=True)} [{fmt(r['ci_low'], signed=True)}, {fmt(r['ci_high'], signed=True)}]"
        )
        up = "---" if pd.isna(r.get("drugs_up")) else f"{int(r['drugs_up'])}/{int(r['n_drugs'])}"
        lines.append(
            f"| {r['arm_label']} | {fmt(r['auroc'])} | {ci} | {up} | "
            f"{fmt(r['auprc'])} | {fmt(r.get('d_auprc'), signed=True)} |"
        )
    return "\n".join(lines)


def main() -> None:
    per_drug = load_per_drug()
    dropped = check_pairing(per_drug)

    primary = summarise(per_drug, drop=dropped)
    secondary = summarise(per_drug, drop=[])
    primary.insert(0, "panel", f"paired_{int(primary['n_drugs'].max())}_drugs")
    secondary.insert(0, "panel", f"all_{int(secondary['n_drugs'].max())}_drugs")
    pd.concat([primary, secondary], ignore_index=True).to_csv(OUT_SUMMARY, index=False)
    print(f"wrote {OUT_SUMMARY.relative_to(REPO_ROOT)}")

    n_p = int(primary["n_drugs"].max())
    n_s = int(secondary["n_drugs"].max())
    print()
    print(markdown(primary, f"Primary: {n_p} paired drugs (excludes {', '.join(dropped)})"))
    print()
    print(markdown(secondary, f"All {n_s} drugs, including the unpaired one -- disclosure only"))
    print()
    print("Sign check (does excluding the unpaired drug change the direction?):")
    for arm in ARMS:
        if arm == BASELINE:
            continue
        p = primary.loc[primary.arm == arm, "d_auroc"].iloc[0]
        s = secondary.loc[secondary.arm == arm, "d_auroc"].iloc[0]
        flag = "  <-- SIGN FLIPS" if np.sign(p) != np.sign(s) else ""
        print(f"  {ARMS[arm][1]:26s} {n_p}-drug {p:+.4f}   {n_s}-drug {s:+.4f}{flag}")


if __name__ == "__main__":
    main()
