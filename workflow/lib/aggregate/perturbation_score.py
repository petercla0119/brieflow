"""Per-cell perturbation scores and a per-perturbation AUC.

Each non-control perturbation is scored against an equal-sized random sample of control cells
with out-of-fold logistic regression on the raw features. All wells are scored together: a
genome-wide screen spreads each perturbation over many wells, so per-well scoring leaves almost
every perturbation under the minimum cell count.

Functions:
- score_perturbations: score every non-control perturbation, all wells at once
- calculate_perturbation_scores: out-of-fold scores and AUC for one perturbation vs controls
"""

import os
import warnings
import zlib

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline


def calculate_perturbation_scores(
    X: np.ndarray,
    y: np.ndarray,
    n_differential_features: int = 200,
    minimum_cell_count: int = 100,
) -> tuple[np.ndarray, float]:
    """Out-of-fold perturbation scores and AUC for one perturbation against controls.

    Top-k ANOVA feature selection is fit inside each fold (upstream cheeseman-lab/brieflow
    PR 316), so held-out cells never choose the features and the AUC is about 0.5 when there
    is no phenotype, at any cell count.

    AUROC guide: < 0.6 noise; 0.6-0.75 weak; > 0.75 decent; > 0.85 strong.

    Args:
        X (np.ndarray): Cells x features for the perturbation cells and their sampled controls.
        y (np.ndarray): 1 for perturbation cells, 0 for controls.
        n_differential_features (int, optional): Features kept by the ANOVA F-test. Defaults to 200.
        minimum_cell_count (int, optional): Fewer cells than this gives NaN. Defaults to 100.

    Returns:
        tuple[np.ndarray, float]: Out-of-fold probability of being perturbed per cell, and the AUC.
    """
    if X.shape[0] < minimum_cell_count:
        return np.full(X.shape[0], np.nan), np.nan
    y = np.asarray(y).astype(int)
    n_splits = 5 if X.shape[0] < minimum_cell_count * 2 else 10
    clf = make_pipeline(
        SelectKBest(score_func=f_classif, k=min(n_differential_features, X.shape[1])),
        LogisticRegression(
            max_iter=2000, class_weight="balanced", solver="liblinear", random_state=0
        ),
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    with (
        warnings.catch_warnings()
    ):  # constant features in a fold; set here so joblib workers see it
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        scores = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return scores, roc_auc_score(y, scores)


def _scale_on_controls(X: np.ndarray, batches: np.ndarray, is_ctrl: np.ndarray) -> None:
    """Z-score every cell, in place, on the control cells of its batch.

    Uses all controls of the batch (hundreds per well), not the per-perturbation sample;
    a batch without controls falls back to all controls.
    """

    def stats(idx):
        ref = X[idx]
        sd = ref.std(axis=0)
        sd[sd == 0] = 1.0
        return ref.mean(axis=0), sd

    global_stats = stats(np.flatnonzero(is_ctrl))
    for batch in pd.unique(batches):
        rows = np.flatnonzero(batches == batch)
        ctrl = rows[is_ctrl[rows]]
        mu, sd = stats(ctrl) if ctrl.size else global_stats
        X[rows] = (X[rows] - mu) / sd


def score_perturbations(
    X: np.ndarray,
    names: np.ndarray,
    batches: np.ndarray,
    control_key: str,
    minimum_cell_count: int = 100,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Score every non-control perturbation against sampled controls, all wells together.

    ``X`` is z-scored in place per batch on that batch's controls. Each perturbation is then
    compared with an equal-sized control sample (seeded by a stable hash of its name), and its
    cells get their out-of-fold probability and the perturbation's AUC.

    Args:
        X (np.ndarray): Cells x raw features (float32); modified in place.
        names (np.ndarray): Perturbation name per cell (e.g. gene symbol); controls start with ``control_key``.
        batches (np.ndarray): Batch label per cell (plate and well).
        control_key (str): Prefix identifying control cells.
        minimum_cell_count (int, optional): Perturbation plus control cells below this give NaN. Defaults to 100.
        n_jobs (int, optional): joblib workers; -1 uses all CPUs. Defaults to -1.

    Returns:
        tuple[np.ndarray, np.ndarray]: Per-cell score and per-cell AUC of its perturbation;
        NaN for controls and for perturbations under the minimum.
    """
    names = pd.Series(names).astype(str).to_numpy()
    batches = pd.Series(batches).astype(str).to_numpy()
    is_ctrl = pd.Series(names).str.startswith(control_key).to_numpy()
    _scale_on_controls(X, batches, is_ctrl)

    ctrl_idx = np.flatnonzero(is_ctrl)
    groups = pd.Series(np.arange(len(names))).groupby(names).indices
    genes = sorted(g for g in groups if not g.startswith(control_key))
    scores = np.full(len(names), np.nan)
    aucs = np.full(len(names), np.nan)

    def subset(gene):
        idx = groups[gene]
        rng = np.random.default_rng(zlib.crc32(gene.encode()))
        ctrl = rng.choice(ctrl_idx, size=min(len(idx), len(ctrl_idx)), replace=False)
        y = np.r_[np.ones(len(idx), int), np.zeros(len(ctrl), int)]
        return idx, X[np.concatenate([idx, ctrl])], y

    chunk = 4 * ((os.cpu_count() or 1) if n_jobs == -1 else n_jobs)
    print(
        f"Scoring {len(genes)} perturbations against {len(ctrl_idx)} control cells, n_jobs={n_jobs}"
    )
    for start in range(0, len(genes), chunk):
        batch = [subset(g) for g in genes[start : start + chunk]]
        results = Parallel(n_jobs=n_jobs)(
            delayed(calculate_perturbation_scores)(
                Xs, y, minimum_cell_count=minimum_cell_count
            )
            for _, Xs, y in batch
        )
        for (idx, _, _), (s, auc) in zip(batch, results):
            scores[idx] = s[: len(idx)]
            aucs[idx] = auc
    n_scored = int(np.isfinite(aucs[~is_ctrl]).sum())
    print(f"Scored {n_scored} of {int((~is_ctrl).sum())} perturbation cells")
    return scores, aucs
