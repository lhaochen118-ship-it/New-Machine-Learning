"""R2SL refit variants (amendment 2026-12-16, docs/r2sl/amendment_refit.md).

The v1.0 pipeline selects a residual group with a CatBoost backbone fitted on B0 (55% of train). Here the backbone
is CatBoost on the full train split (identical to the CB_FULL baseline), residuals are 5-fold cross-fitted, the ridge
weights are refitted on all rows and the amplitude gamma is chosen by 5-fold CV over {0} + GAMMAS."""
import numpy as np
from sklearn.model_selection import KFold

from .config import GAMMAS
from .features import midrank
from .moments import ridge

N_FOLDS = 5


def _fit_cb(X, y, seed, cfg):
    from benchmark.plugins._common import fit_catboost, inner_split
    Xf, Xe, yf, ye = inner_split(X, y, "reg", seed)
    return fit_catboost("reg", seed, cfg, Xf, yf, Xe, ye)[0]


def cv_gamma(Z, r, folds, gammas=(0.0,) + tuple(GAMMAS)):
    """Returns (best gamma, its CV mse, mse of gamma=0). w is refitted on the training folds."""
    loss = np.zeros(len(gammas))
    for tr, te in folds:
        h = Z[te] @ ridge(Z[tr], r[tr])
        loss += np.array([np.sum((r[te] - g * h) ** 2) for g in gammas])
    loss /= len(r)
    k = int(np.argmin(loss))
    return gammas[k], float(loss[k]), float(loss[0])


class R2SLRefit:
    def __init__(self, selector, cfg, seed, mode="refit", full_model=None):
        """selector: an R2SLRegressor already fitted in explore mode (gives the bank, groups and C selection).
        mode: 'refit' keeps the selector's group; 'cv' picks (group, gamma) among its top-k groups by CV."""
        self.sel, self.cfg, self.seed, self.mode, self.full_model = selector, cfg, seed, mode, full_model

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        s = self.sel
        self.base_ = self.full_model if self.full_model is not None else _fit_cb(X, y, self.seed, self.cfg)
        self.group_, self.w_, self.gamma_, self.key_, self.cv_ = None, None, 0.0, None, {}
        if self.mode == "refit":
            keys = [s.selected_[0]] if s.selected_ is not None else []
        else:
            keys = list(s.chosen_ or [])
        if not keys:
            return self
        groups = {g.key: g for g in s.bank_}
        folds = list(KFold(N_FOLDS, shuffle=True, random_state=self.seed).split(X))
        oof = np.empty(len(y))
        for tr, te in folds:
            oof[te] = np.asarray(_fit_cb(X[tr], y[tr], self.seed, self.cfg).predict(X[te]), float).ravel()
        r = (y - oof) / s.sigma_
        U = midrank(X, s.sorted_)
        best = None
        for k in keys:
            Z = groups[k].transform(X, U)
            g, l, l0 = cv_gamma(Z, r, folds)
            self.cv_[str(k)] = dict(gamma=g, cv_mse=l, cv_mse0=l0)
            if best is None or l < best[0]:
                best = (l, k, g, Z)
        _, k, g, Z = best
        if g > 0:
            self.key_, self.gamma_, self.group_, self.w_ = k, g, groups[k], ridge(Z, r)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        p = np.asarray(self.base_.predict(X), float).ravel()
        if self.gamma_:
            p = p + self.sel.sigma_ * self.gamma_ * (self.group_.transform(X, midrank(X, self.sel.sorted_)) @ self.w_)
        return p
