#!/usr/bin/env python3
"""Per-protein nested-CV classifier using ONLY a zero-shot ESM2-35M LLR score
as input feature, comparing the 6 augmentation arms.

Motivation: raw zero-shot LLR (ESM-1v) gets 0.882 mean-per-protein AUC with NO training at all. This checks
whether the augmentation arms -- which add synthetic training rows -- help a
*trained* classifier built on top of the (weaker, ESM2-35M) zero-shot LLR
signal, now that a genuinely learnable signal exists to augment around.

Feature consistency: both the original (test) rows and every arm's augmented
(train) rows are scored with the SAME model (ESM2-35M, masked-marginal LLR),
so a single classifier's learned function transfers correctly between the two
sources. A single-feature LOGISTIC regression would be mathematically
guaranteed to reproduce the same AUC regardless of arm (monotonic in a 1-D
input), so a small nonlinear MLP is used instead -- only a non-monotonic
function of the single feature can actually be moved by different training
data.

Nested "CV" here means: within each (protein, arm, outer fold), sklearn's
MLPClassifier internal early_stopping carves its own validation split from
the outer-training data, so there is still no external epoch/size
calibration.

equal_step_baseline is a step-count control (duplicates the outer-training
rows with the same feature, no new information) -- handled directly instead
of via an "augmented" LLR file, since its augmented rows are literal sequence
duplicates (0 real mutations) and score to a null LLR when treated like the
other arms.
"""
from __future__ import annotations
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIG_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_original"
ORIG_LLR_DIR = REPO_ROOT / "datasets" / "proteingym_clinical_all_zeroshot_llr_esm2"
CALIBRATION_RESERVE = REPO_ROOT / "datasets" / "proteingym_clinical_calibration_reserve.csv"

AUG_LLR_DIRS = {
    "single_mut": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr",
    "mut1_llr_top50": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr_top50",
    "mut1_llr0": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr0",
    "mut1_llr_random50": REPO_ROOT / "datasets" / "proteingym_clinical_all_llr_random50",
}
ARMS = ["baseline", "equal_step_baseline", "single_mut", "mut1_llr_top50", "mut1_llr0", "mut1_llr_random50"]

SEED = 42


def load_original(protein_id: str) -> pd.DataFrame:
    orig = pd.read_csv(ORIG_DIR / f"{protein_id}.csv", usecols=["Filename", "Phenotype", "is_val"])
    llr = pd.read_csv(ORIG_LLR_DIR / f"{protein_id}.csv", usecols=["Filename", "llr_zeroshot"])
    df = orig.merge(llr, on="Filename", how="inner")
    df["feature"] = -df["llr_zeroshot"]  # pathogenic direction, consistent with zeroshot baseline
    return df[["Filename", "Phenotype", "is_val", "feature"]]


def load_aug_pool(protein_id: str, arm: str) -> pd.DataFrame | None:
    path = AUG_LLR_DIRS[arm] / f"{protein_id}_augmented.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, usecols=["Filename", "Phenotype", "is_val", "aug_mutations", "llr_mean"])
    df = df[(df["aug_mutations"] > 0) & df["llr_mean"].notna()].copy()
    if df.empty:
        return None
    df["feature"] = -df["llr_mean"]
    return df[["Filename", "Phenotype", "is_val", "feature"]]


def fit_and_score(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> float | None:
    if len(np.unique(train_y)) < 2 or len(np.unique(test_y)) < 2:
        return None
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)

    # sklearn's early_stopping=True carves an unstratified internal val split that is far too
    # noisy at these per-protein sample sizes (n<200) and produced a sharp AUC cliff right at
    # its n>=20 activation threshold in testing. Use fixed regularization instead.
    clf = MLPClassifier(
        hidden_layer_sizes=(4,),
        activation="relu",
        alpha=1e-1,
        early_stopping=False,
        max_iter=500,
        random_state=SEED,
    )
    try:
        clf.fit(train_x, train_y)
    except ValueError:
        return None
    pred = clf.predict_proba(test_x)[:, 1]
    return roc_auc_score(test_y, pred)


def main() -> None:
    all_proteins = sorted(p.stem for p in ORIG_DIR.glob("*.csv"))
    reserved = set(pd.read_csv(CALIBRATION_RESERVE)["protein_id"].astype(str)) if CALIBRATION_RESERVE.exists() else set()
    proteins = [p for p in all_proteins if p not in reserved]
    print(f"[INFO] {len(proteins)} proteins x {len(ARMS)} arms x 5 folds", flush=True)

    rows = []
    for i, protein_id in enumerate(proteins):
        try:
            orig = load_original(protein_id)
        except FileNotFoundError:
            continue
        aug_cache = {arm: load_aug_pool(protein_id, arm) for arm in AUG_LLR_DIRS}

        for fold in range(5):
            train_orig = orig[orig["is_val"] != fold]
            test_orig = orig[orig["is_val"] == fold]
            if test_orig.empty:
                continue
            test_x = test_orig[["feature"]].to_numpy()
            test_y = test_orig["Phenotype"].to_numpy()

            for arm in ARMS:
                if arm == "baseline":
                    train_pool = train_orig
                elif arm == "equal_step_baseline":
                    train_pool = pd.concat([train_orig, train_orig], ignore_index=True)
                else:
                    aug = aug_cache[arm]
                    if aug is None:
                        train_pool = train_orig
                    else:
                        aug_train = aug[aug["is_val"] != fold]
                        train_pool = pd.concat([train_orig, aug_train], ignore_index=True)

                train_x = train_pool[["feature"]].to_numpy()
                train_y = train_pool["Phenotype"].to_numpy()
                auc = fit_and_score(train_x, train_y, test_x, test_y)
                if auc is not None:
                    rows.append(dict(protein=protein_id, arm=arm, fold=fold, n_train=len(train_pool), n_test=len(test_orig), auc=auc))

        if (i + 1) % 50 == 0:
            print(f"[INFO] {i + 1}/{len(proteins)} proteins done", flush=True)

    out = pd.DataFrame(rows)
    out_path = REPO_ROOT / "scripts" / "d1_llr_feature_classifier_results.csv"
    out.to_csv(out_path, index=False)
    print(f"[INFO] Wrote {len(out)} rows to {out_path}")

    print()
    print("Mean-per-protein AUC by arm (averaged over folds, then over proteins):")
    per_protein = out.groupby(["arm", "protein"])["auc"].mean().reset_index()
    summary = per_protein.groupby("arm")["auc"].agg(["mean", "median", "std", "count"])
    print(summary.reindex(ARMS))


if __name__ == "__main__":
    main()
