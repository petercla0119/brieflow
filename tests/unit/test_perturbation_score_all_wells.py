"""Perturbation scoring over all wells: unbiased AUC, cross-well pooling, per-well control scaling."""

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (_REPO_ROOT, _REPO_ROOT / "workflow"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from lib.aggregate.perturbation_score import (  # noqa: E402
    calculate_perturbation_scores,
    score_perturbations,
)


def _screen(
    n_wells=5,
    gene_cells_per_well=30,
    ctrl_per_well=200,
    n_feat=300,
    effect=1.5,
    well_shift=5.0,
    seed=0,
):
    """Gene HIT shifted on 20 features, gene NULL drawn like controls; each well has its own offset."""
    rng = np.random.default_rng(seed)
    X, names, batches = [], [], []
    for w in range(n_wells):
        offset = rng.normal(scale=well_shift, size=n_feat)
        for name, n in [
            ("nontargeting_a", ctrl_per_well),
            ("HIT", gene_cells_per_well),
            ("NULL", gene_cells_per_well),
        ]:
            x = rng.normal(size=(n, n_feat)) + offset
            if name == "HIT":
                x[:, :20] += effect
            X.append(x)
            names += [name] * n
            batches += [f"1_A{w}"] * n
    return (
        np.vstack(X).astype(np.float32),
        np.array(names, dtype=object),
        np.array(batches, dtype=object),
    )


def test_auc_is_unbiased_on_pure_noise():
    """Feature selection inside the folds: no phenotype gives AUC near 0.5 even with many features."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 2000)).astype(np.float32)
    y = np.r_[np.ones(150, int), np.zeros(150, int)]
    scores, auc = calculate_perturbation_scores(X, y)
    assert scores.shape == (300,)
    assert abs(auc - 0.5) < 0.12, (
        auc
    )  # selection fit on all cells before CV gives ~0.8 here


def test_gene_split_across_wells_is_scored_from_all_wells():
    """30 cells per well (60 with controls) is under the 100-cell minimum per well, 150 cells over 5 wells is not."""
    X, names, batches = _screen()
    scores, aucs = score_perturbations(X, names, batches, "nontargeting", n_jobs=1)
    hit, null, ctrl = names == "HIT", names == "NULL", names == "nontargeting_a"
    assert np.isfinite(aucs[hit]).all() and np.unique(aucs[hit]).size == 1
    assert aucs[hit][0] > 0.85
    assert aucs[null][0] < 0.7
    assert np.isnan(aucs[ctrl]).all() and np.isnan(scores[ctrl]).all()
    assert np.isfinite(scores[hit]).all()


def test_well_offsets_are_removed_by_per_well_control_scaling():
    """A null gene present in only some wells must not pick up those wells' offsets as a phenotype."""
    rng = np.random.default_rng(2)
    n_feat, X, names, batches = 300, [], [], []
    for w in range(5):
        offset = rng.normal(scale=5.0, size=n_feat)
        groups = [("nontargeting_a", 200)] + ([("NULL", 75)] if w < 2 else [])
        for name, n in groups:
            X.append(rng.normal(size=(n, n_feat)) + offset)
            names += [name] * n
            batches += [f"1_A{w}"] * n
    X = np.vstack(X).astype(np.float32)
    _, aucs = score_perturbations(
        X,
        np.array(names, dtype=object),
        np.array(batches, dtype=object),
        "nontargeting",
        n_jobs=1,
    )
    assert aucs[np.array(names) == "NULL"][0] < 0.7


def test_genes_below_minimum_are_nan_and_scoring_is_deterministic():
    X, names, batches = _screen(n_wells=1, gene_cells_per_well=20)
    scores, aucs = score_perturbations(
        X, names, batches, "nontargeting", minimum_cell_count=100, n_jobs=1
    )
    assert np.isnan(aucs).all()
    X, names, batches = _screen()
    a1 = score_perturbations(X.copy(), names, batches, "nontargeting", n_jobs=1)[1]
    a2 = score_perturbations(X.copy(), names, batches, "nontargeting", n_jobs=2)[1]
    np.testing.assert_array_equal(a1, a2)
