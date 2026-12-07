"""Build held-out DOUBLE-mutant evaluation sets, matched to the singles fold structure.

The label-swap experiment trains on doubles and grades on singles. That mismatch is a
confound in the original design, and the point of this script is to turn it into the
independent variable: with a held-out doubles test set alongside the existing held-out
singles test set, the same trained model can be graded on both, and the training
distribution can be crossed with the evaluation distribution.

Fold assignment. Folds are grouped by mutated position. A double carries two positions,
so it is assigned to fold f only when BOTH of its positions belong to fold f. That makes
the doubles test set position-disjoint from the training side of fold f in exactly the
same sense as the singles test set, with no position appearing on both sides.

Note what this costs: requiring both positions in one fold keeps roughly 1/5 of the
doubles a looser rule would admit, and it keeps a different, more position-clustered
subset than a random sample of doubles. That is the price of the disjointness guarantee
and is stated rather than hidden.

Writes datasets/proteingym_engineering/{assay}_doubles_eval.csv with the same schema as
the singles files, so --extra-eval-path can read it directly.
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
SEQ_COL = {"gb1": "seq_gb1", "gfp": "seq_gfp"}
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = (_REPO +
            "/datasets/proteingym_engineering")
N_FOLDS = 5


def mutation_position(token: str) -> int:
    return int("".join(c for c in token if c.isdigit()))


def build(assay: str, max_per_fold: int, seed: int) -> pd.DataFrame:
    seq_col = SEQ_COL[assay]
    orig = pd.read_csv(f"{DATA_DIR}/{assay}_original.csv")
    pos2fold = dict(zip(orig.protein_id.astype(int), orig.is_val.astype(int)))
    train_seqs = set(orig[seq_col].astype(str))
    print(f"\n{'='*78}\n{assay.upper()}\n{'='*78}", flush=True)

    dms = pd.read_csv(ASSAY_FILES[assay],
                      usecols=["mutant", "mutated_sequence", "DMS_score_bin",
                               "mutation_depth"])
    d = dms[dms.mutation_depth == 2].copy()
    del dms
    parts = d.mutant.astype(str).str.split(":", expand=True)
    d["pos_a"] = parts[0].map(mutation_position)
    d["pos_b"] = parts[1].map(mutation_position)
    d["fold_a"] = d.pos_a.map(pos2fold)
    d["fold_b"] = d.pos_b.map(pos2fold)
    d = d[d.fold_a.notna() & d.fold_b.notna()]
    # BOTH positions in the same fold -> that fold's held-out doubles
    same = d[d.fold_a == d.fold_b].copy()
    same["is_val"] = same.fold_a.astype(int)
    print(f"  measured doubles with both positions assigned: {len(d):,}")
    print(f"  both positions in one fold (usable as held-out): {len(same):,}")

    rng = np.random.default_rng(seed)
    out_parts = []
    for fold in range(N_FOLDS):
        g = same[same.is_val == fold]
        if len(g) > max_per_fold:
            g = g.iloc[rng.permutation(len(g))[:max_per_fold]]
        # never grade on a sequence that exists in the singles training data
        g = g[~g.mutated_sequence.astype(str).isin(train_seqs)]
        out_parts.append(g)
        pos_rate = g.DMS_score_bin.mean() if len(g) else float("nan")
        print(f"  fold {fold}: {len(g):>6,} held-out doubles | positive rate {pos_rate:.3f}")
    out = pd.concat(out_parts, ignore_index=True)

    res = pd.DataFrame({
        "Filename": out.mutant.astype(str),
        "Phenotype": out.DMS_score_bin.astype(int),
        "is_val": out.is_val.astype(int),
        "aug_mutations": 0,
        "protein_id": out.pos_a.astype(int),
        seq_col: out.mutated_sequence.astype(str),
    })
    path = f"{DATA_DIR}/{assay}_doubles_eval.csv"
    res.to_csv(path, index=False)
    print(f"  wrote {path}  ({len(res):,} rows, positive rate {res.Phenotype.mean():.3f})")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assays", nargs="+", default=["gb1", "gfp"])
    ap.add_argument("--max-per-fold", type=int, default=4000,
                    help="cap per fold to keep evaluation cost bounded")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)
    for assay in a.assays:
        build(assay, a.max_per_fold, a.seed)


if __name__ == "__main__":
    main()
