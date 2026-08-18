"""Shared machinery for the H3 analysis.

Everything here is implemented directly on numpy rather than pulled from
scikit-learn. That is partly forced -- this machine's Python has no scipy or
sklearn and is PEP 668 externally-managed -- and partly a positive: the models
in this hypothesis are small enough that a transparent implementation is easier
to defend out loud than a library call whose defaults would have to be
explained anyway.

Loading goes through one function so that the burn variables are defined once
and the same rows are excluded everywhere.

Reporting rule, from the Phase 4 design: bin edges and any model choice come
off the FIT half; every number that reaches the writeup is computed on the
HOLDOUT half.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

# The three speed classes with enough games to condition on. Classical (3.4k)
# and UltraBullet (2.8k) survive the filters but cannot support a three-way
# split by rating band, so they are excluded rather than reported thinly.
PRIMARY_SPEEDS = ["Bullet", "Blitz", "Rapid"]

# Rating bands kept for the conditioned figures. The extreme bands are thin
# once crossed with speed, so the figure grid uses these four.
FIGURE_BANDS = ["1200-1399", "1400-1599", "1600-1799", "1800-1999"]

N_PRIMARY = 10                 # plies; five moves each side
BOOTSTRAP_RESAMPLES = 2000
RANDOM_SEED = 20260818


def load(primary_speeds_only: bool = True) -> pd.DataFrame:
    """Read the step-1 table."""
    df = pd.read_csv(paths.CLOCK_CSV, compression="gzip")
    if primary_speeds_only:
        df = df[df["tc_class"].isin(PRIMARY_SPEEDS)].copy()
    return df


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (what AUC needs), without scipy."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney identity.

    AUC is reported alongside accuracy throughout because accuracy is flattered
    by always naming the majority class -- the same reason H1 reported it.
    """
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _average_ranks(np.asarray(score, dtype=float))
    return (r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def accuracy(y: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> float:
    return float(((np.asarray(prob) >= threshold) == np.asarray(y).astype(bool)).mean())


# --------------------------------------------------------------------------- #
# Logistic regression (Newton / IRLS)
# --------------------------------------------------------------------------- #
def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class Logistic:
    """Binary logistic regression by iteratively reweighted least squares.

    No regularisation: the feature count here is tiny (a burn term plus a few
    indicators), so a penalty would only make the coefficients harder to read
    without changing the fit in any way that matters.
    """

    def __init__(self, max_iter: int = 50, tol: float = 1e-9):
        self.max_iter, self.tol = max_iter, tol
        self.beta: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Logistic":
        X = np.asarray(X, dtype=float)
        X = np.column_stack([np.ones(len(X)), X])
        y = np.asarray(y, dtype=float)
        beta = np.zeros(X.shape[1])
        for _ in range(self.max_iter):
            p = _sigmoid(X @ beta)
            w = np.clip(p * (1 - p), 1e-10, None)
            z = X @ beta + (y - p) / w
            XtW = X.T * w
            beta_new = np.linalg.solve(XtW @ X + 1e-10 * np.eye(X.shape[1]), XtW @ z)
            if np.max(np.abs(beta_new - beta)) < self.tol:
                beta = beta_new
                break
            beta = beta_new
        self.beta = beta
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
        return _sigmoid(X @ self.beta)


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_ci(values: np.ndarray, statistic, resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = RANDOM_SEED, alpha: float = 0.05):
    """Percentile bootstrap CI for a statistic of one array of rows.

    `values` is an (n, k) array of whatever the statistic needs; rows are
    resampled together so any within-game relationship is preserved.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    out = np.empty(resamples)
    for i in range(resamples):
        idx = rng.integers(0, n, n)
        out[i] = statistic(values[idx])
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def quintile_edges(x: np.ndarray) -> np.ndarray:
    """Quintile cut points. Computed on the FIT half and reused on the holdout,
    so the bins are not a function of the data they are evaluated on."""
    return np.percentile(np.asarray(x, dtype=float), [20, 40, 60, 80])


def assign_quintile(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, np.asarray(x, dtype=float), side="right")
