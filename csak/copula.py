"""Empirical-copula (rank) transform of tabular features."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


class CopulaTransform:
    """Map each feature to (0,1) by its empirical CDF (mid-ranks for ties).

    Training points get u = (midrank - 1/2) / n, so each column is (up to ties)
    exactly the uniform grid {1/2n, 3/2n, ...}: its empirical law *is* the
    discrete uniform law.  New points are mapped by interpolating the empirical
    CDF between the sorted distinct training values:

    * ``mode="linear"``: piecewise-linear interpolation (continuous in x);
    * ``mode="step"``  : the same mid-rank rule as for training points, which
      makes the whole predictor exactly invariant to strictly increasing
      transformations of any feature (Proposition 3).
    Values outside the training range are clamped to the extreme ranks.
    """

    def __init__(self, mode: str = "linear"):
        if mode not in ("linear", "step"):
            raise ValueError("mode must be 'linear' or 'step'")
        self.mode = mode

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.n_ = n
        self.knots_, self.values_, self.sorted_ = [], [], []
        for j in range(d):
            col = X[:, j]
            u = (rankdata(col, method="average") - 0.5) / n
            xs, idx = np.unique(col, return_index=True)
            self.knots_.append(xs)
            self.values_.append(u[idx])
            self.sorted_.append(np.sort(col))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        U = np.empty_like(X)
        n = self.n_
        for j in range(X.shape[1]):
            if self.mode == "linear":
                U[:, j] = np.interp(X[:, j], self.knots_[j], self.values_[j])
            else:
                s = self.sorted_[j]
                lo = np.searchsorted(s, X[:, j], side="left")
                hi = np.searchsorted(s, X[:, j], side="right")
                # mid-rank of x among training values; clamp to the extreme ranks
                U[:, j] = np.clip((lo + hi) / 2.0, 0.5, n - 0.5) / n
        return U

    def fit_transform(self, X):
        return self.fit(X).transform(X)
