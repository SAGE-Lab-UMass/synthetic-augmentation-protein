"""Recompute the label-copy fidelity panel, recording the positive rate of BOTH sides.

The earlier panel stored the doubles' positive rate and the copied label's accuracy but
not the parents' positive rate, so the headline claim -- doubles are less positive than
their parent singles in N of M assays -- could not be recomputed from it. This version
records both rates directly over the same parent-child pairs, so the claim is checked
against the data rather than carried over.

Pairs are formed exactly as the augmentation policy would: parents are measured single
mutants, children are measured doubles that contain the parent's substitution. A double
neighbours both of its singles and contributes a pair for each.
"""
import glob
import os

import numpy as np
import pandas as pd

DIR = ("/project/pi_annagreen_umass_edu/mahbuba/all_projects/homolog_augmentation"
       "/protein_augment/proteingym/cv_folds_multiples_substitutions")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = (_REPO +
       "/paper_results/label_copy_fidelity_panel_v2.csv")


def one_assay(path):
    df = pd.read_csv(path, usecols=lambda c: c in {
        "mutant", "DMS_score", "DMS_score_bin", "mutation_depth"})
    if "mutation_depth" not in df.columns:
        return None
    has_bin = "DMS_score_bin" in df.columns
    singles = df[df.mutation_depth == 1]
    doubles = df[df.mutation_depth == 2]
    if len(singles) < 20 or len(doubles) < 20:
        return None

    plab = dict(zip(singles.mutant, singles.DMS_score_bin)) if has_bin else {}
    pscore = dict(zip(singles.mutant, singles.DMS_score))

    copied, true, ps, ts = [], [], [], []
    dbin = (doubles.DMS_score_bin if has_bin
            else pd.Series([np.nan] * len(doubles), index=doubles.index))
    for m, yb, ysc in zip(doubles.mutant, dbin, doubles.DMS_score):
        parts = str(m).split(":")
        if len(parts) != 2:
            continue
        for parent in parts:
            if parent in pscore:
                copied.append(plab.get(parent, np.nan))
                true.append(yb)
                ps.append(pscore[parent])
                ts.append(ysc)
    if len(ps) < 50:
        return None

    copied = np.array(copied, float)
    true = np.array(true, float)
    ps = np.array(ps, float)
    ts = np.array(ts, float)
    rec = {
        "assay": os.path.basename(path).replace(".csv", ""),
        "n_singles": len(singles), "n_doubles": len(doubles), "n_pairs": len(ps),
        "pearson_parent_vs_true": float(np.corrcoef(ps, ts)[0, 1]),
        "spearman_parent_vs_true": float(pd.Series(ps).corr(pd.Series(ts), method="spearman")),
        "mean_score_parent": float(ps.mean()), "mean_score_true": float(ts.mean()),
    }
    if has_bin and np.isfinite(copied).all() and np.isfinite(true).all():
        rec.update(
            # both rates over the SAME pairs, which is what makes them comparable
            pos_rate_copied=float(copied.mean()),
            pos_rate_true=float(true.mean()),
            copied_correct=float((copied == true).mean()),
            n_pairs_binarised=len(true),
        )
    else:
        rec.update(pos_rate_copied=np.nan, pos_rate_true=np.nan,
                   copied_correct=np.nan, n_pairs_binarised=0)
    return rec


def main():
    paths = sorted(glob.glob(f"{DIR}/*.csv"))
    print(f"{len(paths)} assay files", flush=True)
    rows = []
    for i, p in enumerate(paths, 1):
        r = one_assay(p)
        if r:
            rows.append(r)
        if i % 10 == 0:
            print(f"  {i}/{len(paths)}", flush=True)
    r = pd.DataFrame(rows)
    r["is_tsuboyama"] = r.assay.str.contains("Tsuboyama")
    r["doubles_less_positive"] = r.pos_rate_true < r.pos_rate_copied
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    r.to_csv(OUT, index=False)

    b = r[r.pos_rate_copied.notna()]
    print(f"\n{'='*78}")
    print(f"assays with a binarisation: {len(b)} of {len(r)}")
    print(f"doubles LESS positive than their parents: "
          f"{int(b.doubles_less_positive.sum())} of {len(b)}")
    print(f"  per-assay mean positive rate : "
          f"{b.pos_rate_copied.mean():.4f} -> {b.pos_rate_true.mean():.4f}")
    w = np.average(b.pos_rate_copied, weights=b.n_pairs_binarised), \
        np.average(b.pos_rate_true, weights=b.n_pairs_binarised)
    print(f"  pair-weighted positive rate  : {w[0]:.4f} -> {w[1]:.4f}")
    print(f"  total measured pairs         : {int(b.n_pairs_binarised.sum()):,}")
    for name, g in [("Tsuboyama", b[b.is_tsuboyama]), ("function/fitness", b[~b.is_tsuboyama])]:
        print(f"  {name:<17}: {len(g)} assays, "
              f"{int(g.n_pairs_binarised.sum()):,} pairs "
              f"({100*g.n_pairs_binarised.sum()/b.n_pairs_binarised.sum():.1f}%), "
              f"{g.pos_rate_copied.mean():.4f} -> {g.pos_rate_true.mean():.4f}")
    print(f"  copied label correct: per-assay {b.copied_correct.mean():.4f}, "
          f"pair-weighted {np.average(b.copied_correct, weights=b.n_pairs_binarised):.4f}")
    print(f"  parent vs true score: pearson {r.pearson_parent_vs_true.mean():.4f}, "
          f"spearman {r.spearman_parent_vs_true.mean():.4f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
