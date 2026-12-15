"""Residual-feature augmentation for axis-aligned tree ensembles.

For every feature j with >= 10 distinct values, fit m_j(x_{-j}) ~ E[x_j | x_{-j}] and add the column
r_j = x_j - m_j(x_{-j}) (the "innovation" of x_j given the other features). Training rows get out-of-fold residuals
(5-fold cross-fitting) so the tree never sees a residual computed by a model that saw that row; new rows use the mean
of the 5 fold models. Only the training rows are used. The tree model is then fitted on [x, r].

mode = "nonlin": m_j is a small CatBoost (200 rounds, depth 4, lr 0.1).
mode = "lin":    m_j is ridge regression on standardised x_{-j}  (control: residual is a linear, oblique feature).
mode = "pred":   add m_j(x_{-j}) itself instead of the residual  (control: same nonlinear information, but the tree
                 still has to compare x_j with m_j through axis-aligned splits).
"""
import numpy as np
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold


def _fit_m(mode, Z, t, seed):
    if mode == "lin":
        mu, sd = Z.mean(0), Z.std(0) + 1e-12
        m = Ridge(alpha=1.0).fit((Z - mu) / sd, t)
        return lambda A: m.predict((A - mu) / sd)
    m = CatBoostRegressor(iterations=200, depth=4, learning_rate=0.1, random_seed=seed, verbose=0, thread_count=1)
    m.fit(Z, t)
    return m.predict


class ResidualAugmenter:
    def __init__(self, mode="nonlin", folds=5, min_unique=10, seed=0):
        self.mode, self.folds, self.min_unique, self.seed = mode, folds, min_unique, seed

    def fit_transform(self, X):
        X = np.asarray(X, float)
        n, p = X.shape
        self.cols = [j for j in range(p) if len(np.unique(X[:, j])) >= self.min_unique]
        self.models = {j: [] for j in self.cols}
        new = np.empty((n, len(self.cols)))
        kf = KFold(self.folds, shuffle=True, random_state=self.seed)
        for k, j in enumerate(self.cols):
            Z, t = np.delete(X, j, 1), X[:, j]
            for a, b in kf.split(X):
                f = _fit_m(self.mode, Z[a], t[a], self.seed)
                self.models[j].append(f)
                mb = f(Z[b])
                new[b, k] = mb if self.mode == "pred" else t[b] - mb
        return np.hstack([X, new])

    def transform(self, X):
        X = np.asarray(X, float)
        new = np.empty((len(X), len(self.cols)))
        for k, j in enumerate(self.cols):
            Z = np.delete(X, j, 1)
            m = np.mean([f(Z) for f in self.models[j]], 0)
            new[:, k] = m if self.mode == "pred" else X[:, j] - m
        return np.hstack([X, new])
