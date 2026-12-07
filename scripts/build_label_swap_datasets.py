"""Build the label-swap augmentation pools.

The audited augmentation policy adds one further substitution to a labelled sequence and
copies the parent's label onto the result. Every null in the audit is consistent with two
different explanations that no run so far can tell apart:

  (a) the copied LABEL is wrong in a systematic direction, so the added rows teach the
      classifier something false;
  (b) the added ROWS carry no usable signal for this classifier whatever label they get,
      so the label is beside the point.

This script builds the pools for the experiment that separates them. The synthetic
sequences are held completely fixed; only the label column changes:

  copied    the parent single's measured label -- exactly what the method does
  true      the double's OWN measured label -- the same rows with the label error removed
  shuffled  the copied labels randomly permuted -- the same rows with all label
            information destroyed, keeping the label marginal

Both assays measure enormous numbers of doubles (GB1 535,917; GFP 12,777), so the
synthetic sequences the method would invent a label for have very often actually been
measured. That is what makes `true` constructible at all.

LEAKAGE CONTROL. A double carries mutations at two positions. Folds are grouped by
position, so a synthetic row is only admissible for fold f if BOTH of its positions sit
outside fold f -- otherwise a training row would carry a held-out position. The pool is
therefore built separately per fold and the constraint is asserted, not assumed. The
script also checks that no synthetic sequence equals an outer-test original sequence.

Writes datasets/proteingym_engineering/{assay}_labelswap_{arm}_fold{f}.csv plus a
manifest with per-fold pool statistics.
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
ARMS = ["copied", "true", "shuffled"]
N_FOLDS = 5


def mutation_position(token: str) -> int:
    """'Q228L' -> 228. The middle digits of a ProteinGym substitution token."""
    return int("".join(c for c in token if c.isdigit()))


def build_assay(assay: str, per_parent: int, seed: int) -> pd.DataFrame:
    seq_col = SEQ_COL[assay]
    orig = pd.read_csv(f"{DATA_DIR}/{assay}_original.csv")
    pos2fold = dict(zip(orig.protein_id.astype(int), orig.is_val.astype(int)))
    parent_label = dict(zip(orig.Filename.astype(str), orig.Phenotype.astype(int)))
    test_seqs_by_fold = {
        f: set(orig.loc[orig.is_val == f, seq_col].astype(str)) for f in range(N_FOLDS)
    }
    print(f"\n{'='*78}\n{assay.upper()}: {len(orig)} measured singles across "
          f"{orig.protein_id.nunique()} positions\n{'='*78}", flush=True)

    usecols = ["mutant", "mutated_sequence", "DMS_score_bin", "mutation_depth"]
    dms = pd.read_csv(ASSAY_FILES[assay], usecols=usecols)
    doubles = dms[dms.mutation_depth == 2].copy()
    del dms
    print(f"  measured doubles in assay: {len(doubles):,}", flush=True)

    parts = doubles.mutant.astype(str).str.split(":", expand=True)
    doubles["tok_a"], doubles["tok_b"] = parts[0], parts[1]
    doubles["pos_a"] = doubles.tok_a.map(mutation_position)
    doubles["pos_b"] = doubles.tok_b.map(mutation_position)
    doubles["fold_a"] = doubles.pos_a.map(pos2fold)
    doubles["fold_b"] = doubles.pos_b.map(pos2fold)

    # A double is usable only if BOTH of its singles were measured (so a parent exists)
    # and both positions carry a fold assignment.
    usable = doubles[doubles.tok_a.isin(parent_label) & doubles.tok_b.isin(parent_label)
                     & doubles.fold_a.notna() & doubles.fold_b.notna()].copy()
    print(f"  usable (both singles measured): {len(usable):,}", flush=True)

    # Attach each double to each of its two parents: a double neighbours both singles.
    long = pd.concat([
        usable.assign(parent=usable.tok_a, parent_pos=usable.pos_a,
                      other_fold=usable.fold_b),
        usable.assign(parent=usable.tok_b, parent_pos=usable.pos_b,
                      other_fold=usable.fold_a),
    ], ignore_index=True)
    long["parent_fold"] = long.parent_pos.map(pos2fold).astype(int)
    long["other_fold"] = long.other_fold.astype(int)
    long["copied"] = long.parent.map(parent_label).astype(int)
    long["true"] = long.DMS_score_bin.astype(int)
    del usable, doubles

    rng = np.random.default_rng(seed)
    long = long.iloc[rng.permutation(len(long))].reset_index(drop=True)

    manifest = []
    for fold in range(N_FOLDS):
        # Both positions must sit outside the held-out fold.
        elig = long[(long.parent_fold != fold) & (long.other_fold != fold)]
        pool = elig.groupby("parent", sort=False).head(per_parent).reset_index(drop=True)

        assert (pool.parent_fold != fold).all(), "parent position leaked into held-out fold"
        assert (pool.other_fold != fold).all(), "second position leaked into held-out fold"
        overlap = pool.mutated_sequence.astype(str).isin(test_seqs_by_fold[fold]).sum()
        assert overlap == 0, f"{overlap} synthetic sequences equal an outer-test sequence"

        out = pd.DataFrame({
            "Filename": pool.parent + "_sw" + pool.groupby("parent").cumcount().astype(str),
            "is_val": pool.parent_fold.astype(int),
            "aug_mutations": 1,
            "protein_id": pool.parent_pos.astype(int),
            seq_col: pool.mutated_sequence.astype(str),
        })
        labels = {
            "copied": pool.copied.to_numpy(),
            "true": pool.true.to_numpy(),
            "shuffled": np.random.default_rng(seed + fold).permutation(pool.copied.to_numpy()),
        }
        for arm in ARMS:
            df = out.copy()
            df["Phenotype"] = labels[arm]
            df = df[["Filename", "Phenotype", "is_val", "aug_mutations", "protein_id", seq_col]]
            df.to_csv(f"{DATA_DIR}/{assay}_labelswap_{arm}_fold{fold}.csv", index=False)

        agree = float((labels["copied"] == labels["true"]).mean())
        manifest.append({
            "assay": assay, "fold": fold, "n_rows": len(pool),
            "n_parents": int(pool.parent.nunique()),
            "pos_rate_copied": float(labels["copied"].mean()),
            "pos_rate_true": float(labels["true"].mean()),
            "copied_equals_true": agree,
            "outer_test_seq_overlap": int(overlap),
        })
        print(f"  fold {fold}: {len(pool):>6,} rows from {pool.parent.nunique():>4} parents | "
              f"copied pos {labels['copied'].mean():.3f} -> true pos {labels['true'].mean():.3f} | "
              f"labels agree {agree:.3f} | test-seq overlap {overlap}", flush=True)
    return pd.DataFrame(manifest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assays", nargs="+", default=["gb1", "gfp"])
    ap.add_argument("--per-parent", type=int, default=10,
                    help="synthetic rows per parent, matching the audited pool's multiplier")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    man = pd.concat([build_assay(a, args.per_parent, args.seed) for a in args.assays],
                    ignore_index=True)
    out = f"{DATA_DIR}/labelswap_manifest.csv"
    man.to_csv(out, index=False)
    print(f"\n{'='*78}\nwrote {out}\n{man.to_string(index=False)}")


if __name__ == "__main__":
    main()
