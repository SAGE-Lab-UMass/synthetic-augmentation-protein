"""Training distribution x evaluation distribution.

Every arm is trained once and graded twice with the same model: on held-out SINGLES
(the outer test fold) and on held-out DOUBLES (both mutated positions outside the
graded fold). The arms differ only in what is added to the singles training set:

    baseline   nothing
    dup        duplicates of existing rows          volume, no new content
    copied     synthetic doubles, parent's label    volume + a label wrong for the row
    true       real doubles, measured label         volume + the correct label

The hypothesis is that the operative variable is the match between the training and
evaluation distributions rather than label correctness. It predicts an interaction:
correct double-mutant labels should help where the evaluation is doubles and hurt
where it is singles, while the duplication control should be flat in both.

Reports each arm against baseline separately per evaluation set, and the
difference-in-differences that the hypothesis is actually about.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs_nested_cv" / "train_test_cross"
OUT = ROOT / "paper_results"
ARMS = ["baseline", "dup", "copied", "true"]
LABEL = {"baseline": "no augmentation", "dup": "duplication control",
         "copied": "synthetic doubles, copied label",
         "true": "real doubles, true label"}


def boot_ci(x, seed=0, n=10000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def collect():
    rows = []
    for assay in ["gb1", "gfp"]:
        for arm in ARMS:
            for fold in range(5):
                p = RUNS / arm / assay / f"val_{fold}" / "final_results.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text())
                if r.get("metric_role") != "untouched_outer_test":
                    raise SystemExit(f"{p}: metric_role={r.get('metric_role')!r}")
                rows.append({
                    "assay": assay, "arm": arm, "fold": fold,
                    "auc_singles": r["outer_test_auc"],
                    "auc_doubles": r.get("extra_eval_auc"),
                    "n_doubles": r.get("extra_eval_n"),
                })
    return pd.DataFrame(rows)


def main():
    d = collect()
    if d.empty:
        raise SystemExit(f"no runs under {RUNS}")
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "train_test_cross_runs.csv", index=False)
    done = d.groupby("assay").arm.value_counts()
    print("completed runs per assay/arm:\n", done.to_string(), "\n")

    summary = []
    for assay in ["gb1", "gfp"]:
        g = d[d.assay == assay]
        if g.empty:
            continue
        base = {m: g[(g.arm == "baseline")].set_index("fold")[m] for m in
                ("auc_singles", "auc_doubles")}
        print(f"\n{'='*94}\n{assay.upper()}   "
              f"(held-out doubles per fold: {int(g.n_doubles.dropna().mean()) if g.n_doubles.notna().any() else 0})"
              f"\n{'='*94}")
        print(f"  {'arm':<34}{'AUC singles':>13}{'vs base':>10}"
              f"{'AUC doubles':>14}{'vs base':>10}{'  interaction':>14}")
        for arm in ARMS:
            a = g[g.arm == arm]
            if a.empty:
                continue
            line = f"  {LABEL[arm]:<34}"
            deltas = {}
            for m, key in (("auc_singles", "singles"), ("auc_doubles", "doubles")):
                s = a.set_index("fold")[m]
                if s.isna().all():
                    line += f"{'--':>13}{'--':>10}" if key == "singles" else f"{'--':>14}{'--':>10}"
                    deltas[key] = np.nan
                    continue
                c = base[m].index.intersection(s.dropna().index)
                dd = (s[c] - base[m][c]).to_numpy()
                deltas[key] = dd
                w = 13 if key == "singles" else 14
                line += f"{s[c].mean():>{w}.3f}"
                line += ("---".rjust(10) if arm == "baseline" else f"{dd.mean():>+10.3f}")
            if arm != "baseline" and isinstance(deltas["singles"], np.ndarray) \
               and isinstance(deltas["doubles"], np.ndarray):
                # difference-in-differences: does this arm help doubles MORE than singles?
                did = deltas["doubles"].mean() - deltas["singles"].mean()
                line += f"{did:>+14.3f}"
            print(line)
            if arm != "baseline":
                for key in ("singles", "doubles"):
                    if isinstance(deltas[key], np.ndarray):
                        lo, hi = boot_ci(deltas[key])
                        summary.append({
                            "assay": assay, "arm": arm, "eval_set": key,
                            "mean_auc": float(np.nan), "delta": float(deltas[key].mean()),
                            "ci_low": lo, "ci_high": hi,
                            "folds_improved": int((deltas[key] > 0).sum()),
                            "n_folds": len(deltas[key]),
                        })
        print("\n  interaction = (gain on doubles) - (gain on singles); positive means the arm "
              "\n  helps the matched evaluation more than the mismatched one.")
    if summary:
        pd.DataFrame(summary).to_csv(OUT / "train_test_cross_summary.csv", index=False)
        print(f"\nwrote {OUT/'train_test_cross_summary.csv'}")
    print(f"wrote {OUT/'train_test_cross_runs.csv'}")


if __name__ == "__main__":
    main()
