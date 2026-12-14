"""Quantile binning of the input columns (fitted on training rows only)."""
from __future__ import annotations

import numpy as np


class Binner:
    """Maps every column to integer bins 0..B_j-1 with B_j <= max_bins.

    Cut points are midpoints between distinct training quantiles, so a column with
    few distinct values keeps one bin per value.  Missing values go to bin 0."""

    def __init__(self, max_bins: int = 64):
        self.max_bins = max_bins

    def fit(self, X):
        X = np.asarray(X, float)
        self.edges_ = []
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[np.isfinite(col)]
            u = np.unique(col)
            if len(u) <= self.max_bins:
                e = (u[:-1] + u[1:]) / 2.0
            else:
                q = np.quantile(col, np.linspace(0, 1, self.max_bins + 1)[1:-1])
                e = np.unique(q)
            self.edges_.append(e)
        self.n_bins_ = np.array([len(e) + 1 for e in self.edges_])
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        out = np.empty(X.shape, dtype=np.uint8)
        for j, e in enumerate(self.edges_):
            col = np.where(np.isfinite(X[:, j]), X[:, j], -np.inf)
            out[:, j] = np.searchsorted(e, col, side="right")
        return out
