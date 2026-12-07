"""Why does the true measured label behave differently from the copied one?

The label-swap arms share their synthetic sequences exactly; only the Phenotype column
differs. This script characterises what that column change actually does, so the
result can be explained rather than just reported.

Three questions:

1. WHICH rows change, and in which direction. A row flips when the double's measured
   label disagrees with its parent single's. Flips are overwhelmingly 1 -> 0: a
   functional parent whose double is dead.

2. What the flipped rows TEACH. Under the copied label, every synthetic neighbour of a
   functional parent is labelled functional, which is a smoothness prior around the
   training point. Under the true label, a fifth of those neighbours are labelled dead
   -- sequences one substitution from a functional single, presented as non-functional.
   The model is then graded on held-out SINGLE mutants, so the question is whether that
   is the signal the evaluation rewards.

3. What the class-balanced sampler does with them. The pipeline draws a 50/50
   functional/dead subset each epoch, so changing the labels also changes which rows
   are drawn. This quantifies how much of the pool each arm actually sees, which is a
   confound the experiment cannot remove and should therefore state.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "proteingym_engineering"
OUT = ROOT / "paper_results"


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for assay in ["gb1", "gfp"]:
        seq_col = f"seq_{assay}"
        orig = pd.read_csv(DATA / f"{assay}_original.csv")
        parent_label = dict(zip(orig.Filename.astype(str), orig.Phenotype.astype(int)))
        for fold in range(5):
            cop = pd.read_csv(DATA / f"{assay}_labelswap_copied_fold{fold}.csv")
            tru = pd.read_csv(DATA / f"{assay}_labelswap_true_fold{fold}.csv")
            assert (cop[seq_col].values == tru[seq_col].values).all(), \
                "arms do not share identical sequences -- the experiment is invalid"
            assert (cop.Filename.values == tru.Filename.values).all()

            c, t = cop.Phenotype.to_numpy(), tru.Phenotype.to_numpy()
            flip_down = int(((c == 1) & (t == 0)).sum())
            flip_up = int(((c == 0) & (t == 1)).sum())
            n = len(c)
            # Of the synthetic neighbours of a FUNCTIONAL parent, how many does the
            # true label call dead? This is the signal the true arm adds and the
            # copied arm does not.
            from_functional = int((c == 1).sum())
            rows.append({
                "assay": assay, "fold": fold, "n_rows": n,
                "pos_rate_copied": float(c.mean()), "pos_rate_true": float(t.mean()),
                "agree": float((c == t).mean()),
                "flip_1to0": flip_down, "flip_0to1": flip_up,
                "flip_1to0_frac": flip_down / n, "flip_0to1_frac": flip_up / n,
                "frac_of_functional_parents_called_dead": flip_down / max(from_functional, 1),
                # the balanced sampler draws equally from each class pool, so the
                # smaller pool is cycled more often
                "dead_pool_copied": int((c == 0).sum()),
                "dead_pool_true": int((t == 0).sum()),
            })
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "label_swap_mechanism.csv", index=False)

    pd.set_option("display.width", 200)
    for assay, g in d.groupby("assay"):
        print(f"\n{'='*86}\n{assay.upper()}\n{'='*86}")
        print(g[["fold", "n_rows", "pos_rate_copied", "pos_rate_true", "agree",
                 "flip_1to0", "flip_0to1", "frac_of_functional_parents_called_dead",
                 "dead_pool_copied", "dead_pool_true"]].to_string(
                     index=False, float_format=lambda v: f"{v:.4f}"))
        m = g.mean(numeric_only=True)
        print(f"\n  mean over folds:")
        print(f"    labels disagree on {1-m.agree:.1%} of rows; of those, "
              f"{m.flip_1to0/(m.flip_1to0+m.flip_0to1):.1%} are functional->dead")
        print(f"    {m.frac_of_functional_parents_called_dead:.1%} of synthetic neighbours of a "
              f"FUNCTIONAL parent are called dead by the true label")
        print(f"    dead-labelled pool grows {m.dead_pool_copied:.0f} -> {m.dead_pool_true:.0f} rows "
              f"({m.dead_pool_true/m.dead_pool_copied:.2f}x), so the balanced sampler "
              f"draws a different and larger set of negatives")
    print(f"\nwrote {OUT/'label_swap_mechanism.csv'}")


if __name__ == "__main__":
    main()
