"""Is the functional-parent/dead-double transition actually epistasis?

The transition alone does not show interaction: an
independently damaging second mutation, or two additive effects that together cross a
binarisation threshold, produce the same thing. This script tests it against an
explicit non-interaction null.

For every measured double whose two singles are also measured, on the assay's own
continuous scale:

    additive prediction   s_hat(ab) = s(a) + s(b) - s(wt)
    epistasis             eps(ab)   = s(ab) - s_hat(ab)

with s(wt) taken as 0 on ProteinGym's DMS_score scale (scores are already expressed
relative to wild type; the script reports the implied wild-type offset so that
assumption is visible rather than hidden).

Then, restricted to the pairs that drive the label-swap intervention -- doubles whose
parent single is labelled functional but which are themselves labelled dead -- it asks
whether additivity alone accounts for them, by checking how many are predicted dead by
the additive model.

Reports, per assay: the distribution of eps, the fraction of variance in double-mutant
scores left unexplained by additivity, and the additive model's accuracy on exactly the
flipped subset.
"""
import argparse
import os

import numpy as np
import pandas as pd

ASSAY_FILES = {
    "gb1": ("/project/pi_annagreen_umass_edu/mahbuba/all_projects/homolog_augmentation"
            "/protein_augment/proteingym/cv_folds_multiples_substitutions"
            "/SPG1_STRSG_Olson_2014.csv"),
    "gfp": ("/project/pi_annagreen_umass_edu/mahbuba/all_projects/homolog_augmentation"
            "/protein_augment/proteingym/cv_folds_multiples_substitutions"
            "/GFP_AEQVI_Sarkisyan_2016.csv"),
}
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = (_REPO +
       "/paper_results/epistasis.csv")


def run(assay: str) -> dict:
    df = pd.read_csv(ASSAY_FILES[assay],
                     usecols=["mutant", "DMS_score", "DMS_score_bin", "mutation_depth"])
    s = df[df.mutation_depth == 1]
    d = df[df.mutation_depth == 2].copy()
    score = dict(zip(s.mutant, s.DMS_score))
    lab = dict(zip(s.mutant, s.DMS_score_bin))

    parts = d.mutant.astype(str).str.split(":", expand=True)
    d["a"], d["b"] = parts[0], parts[1]
    d = d[d.a.isin(score) & d.b.isin(score)].copy()
    d["sa"] = d.a.map(score)
    d["sb"] = d.b.map(score)
    d["la"] = d.a.map(lab)
    d["lb"] = d.b.map(lab)
    # Non-interaction null with a free wild-type offset:
    #     s_hat(ab) = s(a) + s(b) - s(wt)
    # ProteinGym's DMS_score is expressed relative to wild type on some assays (GB1)
    # and on an absolute scale on others (GFP log-fluorescence, wild type well above
    # zero). Assuming s(wt)=0 is therefore wrong for the second kind and produces a
    # grossly negative R^2. The offset is fitted by least squares on the doubles,
    # which is the one-parameter additive model, and reported so the scale assumption
    # is visible.
    s_wt = float((d.sa + d.sb - d.DMS_score).mean())
    d["additive"] = d.sa + d.sb - s_wt
    d["eps"] = d.DMS_score - d.additive

    ss_res = float(((d.DMS_score - d.additive) ** 2).sum())
    ss_tot = float(((d.DMS_score - d.DMS_score.mean()) ** 2).sum())
    r2_add = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # The subset that drives the label-swap result: a functional parent whose double
    # is dead. Does additivity alone predict those doubles to be dead?
    thr = _threshold(s, d)
    flipped = d[((d.la == 1) | (d.lb == 1)) & (d.DMS_score_bin == 0)]
    add_pred_dead = (flipped.additive < thr).mean() if len(flipped) else float("nan")

    rec = {
        "assay": assay,
        "n_doubles_with_both_singles": len(d),
        "mean_observed": float(d.DMS_score.mean()),
        "mean_additive": float(d.additive.mean()),
        "mean_epistasis": float(d.eps.mean()),
        "median_epistasis": float(d.eps.median()),
        "sd_epistasis": float(d.eps.std()),
        "sd_observed": float(d.DMS_score.std()),
        "additive_r2_on_doubles": r2_add,
        "frac_variance_unexplained": 1 - r2_add if np.isfinite(r2_add) else float("nan"),
        "fitted_wildtype_offset": s_wt,
        "implied_binarisation_threshold": thr,
        "n_flipped_functional_parent_dead_double": int(len(flipped)),
        "additive_predicts_dead_on_flipped": float(add_pred_dead),
        "mean_epistasis_on_flipped": float(flipped.eps.mean()) if len(flipped) else float("nan"),
    }
    print(f"\n{'='*82}\n{assay.upper()}  ({len(d):,} doubles with both singles measured)\n{'='*82}")
    print(f"  fitted wild-type offset s(wt) = {s_wt:+.3f} (least squares on doubles)")
    print(f"  observed mean {rec['mean_observed']:+.3f} vs additive prediction "
          f"{rec['mean_additive']:+.3f}")
    print(f"  epistasis eps = observed - additive: mean {rec['mean_epistasis']:+.3f}, "
          f"median {rec['median_epistasis']:+.3f}, sd {rec['sd_epistasis']:.3f}")
    print(f"  sd of observed double scores: {rec['sd_observed']:.3f}")
    print(f"  additive model R^2 on doubles: {r2_add:.3f}  "
          f"-> {100*(1-r2_add):.1f}% of variance NOT explained by additivity")
    print(f"  flipped pairs (functional parent, dead double): "
          f"{rec['n_flipped_functional_parent_dead_double']:,}")
    print(f"    additive model already predicts dead for "
          f"{100*add_pred_dead:.1f}% of them")
    print(f"    their mean epistasis: {rec['mean_epistasis_on_flipped']:+.3f}")
    return rec


def _threshold(singles: pd.DataFrame, doubles: pd.DataFrame) -> float:
    """Recover the assay's binarisation cut from the labelled rows themselves."""
    both = pd.concat([
        singles[["DMS_score", "DMS_score_bin"]],
        doubles[["DMS_score", "DMS_score_bin"]],
    ])
    pos = both[both.DMS_score_bin == 1].DMS_score
    neg = both[both.DMS_score_bin == 0].DMS_score
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos.min() + neg.max()) / 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assays", nargs="+", default=["gb1", "gfp"])
    a = ap.parse_args()
    rows = [run(x) for x in a.assays]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
