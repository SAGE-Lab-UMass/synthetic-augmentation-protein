"""Does copying a parent's label onto a synthetic mutant give the right label?

The audited augmentation policy takes a labelled sequence, applies one further substitution, and
copies the parent's label to the result. On deep mutational scanning assays that contain both
singles and multiples, the result of that further substitution has often actually been MEASURED,
so the assumption can be checked rather than argued about.

For every assay: parents = measured single mutants; synthetic targets = measured doubles that
contain the parent's mutation. Compares the copied label against the measured one.
"""
import glob
import os

import numpy as np
import pandas as pd

DIR = ("/project/pi_annagreen_umass_edu/mahbuba/all_projects/homolog_augmentation"
       "/protein_augment/proteingym/cv_folds_multiples_substitutions")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = (_REPO +
       "/runs_nested_cv/label_copy_fidelity_panel.csv")


def one_assay(path):
    df = pd.read_csv(path)
    if "mutation_depth" not in df.columns:
        return None
    has_bin = "DMS_score_bin" in df.columns      # 4 of 69 assays ship no binarisation
    singles = df[df.mutation_depth == 1]
    doubles = df[df.mutation_depth == 2]
    if len(singles) < 20 or len(doubles) < 20:
        return None

    plab = (dict(zip(singles.mutant, singles.DMS_score_bin)) if has_bin else {})
    pscore = dict(zip(singles.mutant, singles.DMS_score))

    copied, true, ps, ts = [], [], [], []
    dbin = doubles.DMS_score_bin if has_bin else pd.Series([np.nan] * len(doubles), index=doubles.index)
    for m, yb, ysc in zip(doubles.mutant, dbin, doubles.DMS_score):
        parts = str(m).split(":")
        if len(parts) != 2:
            continue
        for parent in parts:                      # a double neighbours both its singles
            if parent in pscore:
                copied.append(plab.get(parent, np.nan)); true.append(yb)
                ps.append(pscore[parent]); ts.append(ysc)
    if len(ps) < 50:
        return None

    copied = np.array(copied, float); true = np.array(true, float)
    ps = np.array(ps, float); ts = np.array(ts, float)
    rec = {
        "assay": os.path.basename(path).replace(".csv", ""),
        "n_singles": len(singles), "n_doubles": len(doubles), "n_pairs": len(ps),
        "pearson_parent_vs_true": float(np.corrcoef(ps, ts)[0, 1]),
        "spearman_parent_vs_true": float(pd.Series(ps).corr(pd.Series(ts), method="spearman")),
    }
    if has_bin:
        base = true.mean()
        rec.update(copied_correct=float((copied == true).mean()),
                   majority_guess=float(max(base, 1 - base)),
                   pos_rate_doubles=float(base))
    else:
        rec.update(copied_correct=np.nan, majority_guess=np.nan, pos_rate_doubles=np.nan)
    return rec


rows = [r for r in (one_assay(p) for p in sorted(glob.glob(f"{DIR}/*.csv"))) if r]
r = pd.DataFrame(rows)
r["lift"] = r.copied_correct - r.majority_guess
r["is_tsuboyama"] = r.assay.str.contains("Tsuboyama")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
r.to_csv(OUT, index=False)

for name, g in [("ALL", r), ("Tsuboyama", r[r.is_tsuboyama]), ("other", r[~r.is_tsuboyama])]:
    if g.empty:
        continue
    print(f"\n=== {name}  (assays={len(g)}, pairs={g.n_pairs.sum():,})")
    print(f"  copied label correct : {g.copied_correct.mean():.4f}  (median {g.copied_correct.median():.4f})  [n={g.copied_correct.notna().sum()} assays with binarisation]")
    print(f"  majority-class guess : {g.majority_guess.mean():.4f}")
    print(f"  lift over guessing   : {g.lift.mean():+.4f}  (median {g.lift.median():+.4f})")
    print(f"  assays with lift > 0 : {(g.lift > 0).sum()}/{len(g)}")
    print(f"  parent vs true score : pearson r={g.pearson_parent_vs_true.mean():.4f} "
          f"(median {g.pearson_parent_vs_true.median():.4f}), spearman {g.spearman_parent_vs_true.mean():.4f}")
print(f"\nwrote {OUT}")
