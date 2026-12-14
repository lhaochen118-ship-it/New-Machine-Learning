"""Wave-0 candidate learners built on the quantile-Sobolev feature maps.

D1  QSGroupAdditive  : additive model, exact quantile-Sobolev features, proper loss,
                       convex group-elastic-net penalty (smoothness and feature selection
                       are chosen by the convex penalty, not by evidence).
D3  QSRandomPairs    : main-effect features + random centred interaction features
                       (unbiased random features of the order-2 CSAK kernel), L2 penalty.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from csak.copula import CopulaTransform

from .features import COMPONENTS, QuantileSobolevMap, random_pair_features
from .solvers import fista, lambda_max, loss_grad, spectral_norm_sq

log = logging.getLogger("qsa")


class _InputMap:
    def _fit_map(self, X):
        X = np.asarray(X, float)
        self.keep_ = np.ptp(X, axis=0) > 0
        if not self.keep_.any():
            self.keep_[:] = True
        self.copula_ = CopulaTransform(self.copula_mode).fit(X[:, self.keep_])
        return self.copula_.transform(X[:, self.keep_])

    def _map(self, X):
        X = check_array(X)
        return self.copula_.transform(X[:, self.keep_])


def _targets(task, y):
    if task == "reg":
        mu, sd = float(np.mean(y)), float(np.std(y)) + 1e-12
        return "squared", ((y - mu) / sd)[:, None], (mu, sd), None
    le = LabelEncoder().fit(y)
    yi = le.transform(y)
    K = len(le.classes_)
    if K == 2:
        return "logistic", yi[:, None].astype(float), None, le
    return "multinomial", np.eye(K)[yi], None, le


def _cv_score(kind, Z, Y):
    if kind == "squared":
        return float(np.mean((Z - Y) ** 2))
    f, _ = loss_grad(kind, Z, Y)
    return float(f)


# ------------------------------------------------------------------ D1
class _QSGroupAdditive(_InputMap, BaseEstimator):
    def __init__(self, M=16, components=COMPONENTS, alpha=0.9, n_lambdas=15, lambda_ratio=1e-3,
                 cv=5, max_iter=500, tol=1e-6, copula_mode="linear", random_state=None):
        self.M = M
        self.components = components
        self.alpha = alpha
        self.n_lambdas = n_lambdas
        self.lambda_ratio = lambda_ratio
        self.cv = cv
        self.max_iter = max_iter
        self.tol = tol
        self.copula_mode = copula_mode
        self.random_state = random_state

    def _path(self, kind, Phi, Y, lams, L):
        B, b, out = None, None, []
        for lam in lams:
            B, b, info = fista(kind, Phi, Y, self.fmap_.groups_, lam, self.alpha, B, b, L,
                               self.max_iter, self.tol)
            out.append((B.copy(), b.copy()))
        return out

    def _fit(self, X, y, task):
        X, y = check_X_y(X, y, y_numeric=(task == "reg"))
        U = self._fit_map(X)
        self.fmap_ = QuantileSobolevMap(self.M, self.components).fit(U.shape[1])
        Phi = self.fmap_.transform(U)
        kind, Y, self.yscale_, self.le_ = _targets(task, y)
        self.kind_ = kind
        b0 = Y.mean(0) if kind == "squared" else (
            np.log(Y.mean(0) / (1 - Y.mean(0))) if kind == "logistic" else np.log(Y.mean(0) + 1e-12))
        gsize = np.bincount(self.fmap_.groups_)
        lmax = lambda_max(kind, Phi, Y, self.fmap_.groups_, gsize, self.alpha, b0)
        lams = lmax * np.logspace(0, np.log10(self.lambda_ratio), self.n_lambdas)
        L = None
        # K-fold CV over the lambda path (warm-started)
        if task == "clf":
            yi = np.argmax(Y, 1) if Y.shape[1] > 1 else Y[:, 0].astype(int)
            splits = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state).split(Phi, yi)
        else:
            splits = KFold(self.cv, shuffle=True, random_state=self.random_state).split(Phi)
        err = np.zeros(len(lams))
        for tr, va in splits:
            Lf = None
            path = self._path(kind, Phi[tr], Y[tr], lams, Lf)
            for i, (B, b) in enumerate(path):
                err[i] += _cv_score(kind, Phi[va] @ B + b, Y[va])
        self.cv_error_ = err / self.cv
        best = int(np.argmin(self.cv_error_))
        self.lambdas_ = lams
        self.lambda_ = lams[best]
        path = self._path(kind, Phi, Y, lams[: best + 1], L)
        self.coef_, self.intercept_ = path[-1]
        norms = np.sqrt(np.bincount(self.fmap_.groups_, weights=np.sum(self.coef_ ** 2, 1)))
        self.group_norms_ = norms
        self.n_active_groups_ = int(np.sum(norms > 0))
        log.info("QSGroupAdditive: lambda=%.3g active groups %d/%d", self.lambda_, self.n_active_groups_, len(norms))
        return self

    def _scores(self, X):
        check_is_fitted(self, "coef_")
        return self.fmap_.transform(self._map(X)) @ self.coef_ + self.intercept_

    def component_summary(self):
        """Norm of every (feature, component) block; shows which smoothness was selected."""
        return [(j, c, float(nm)) for (j, c, _), nm in zip(self.fmap_.group_info_, self.group_norms_)]


class QSGroupAdditiveRegressor(RegressorMixin, _QSGroupAdditive):
    def fit(self, X, y):
        return self._fit(X, y, "reg")

    def predict(self, X):
        mu, sd = self.yscale_
        return self._scores(X)[:, 0] * sd + mu


class QSGroupAdditiveClassifier(ClassifierMixin, _QSGroupAdditive):
    def fit(self, X, y):
        self._fit(X, y, "clf")
        self.classes_ = self.le_.classes_
        return self

    def predict_proba(self, X):
        Z = self._scores(X)
        if self.kind_ == "logistic":
            p = expit(Z[:, 0])
            return np.column_stack([1 - p, p])
        return softmax(Z, axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]


# ------------------------------------------------------------------ D3
class _QSRandomPairs(_InputMap, BaseEstimator):
    def __init__(self, M=16, n_pairs_features=1000, components=COMPONENTS, interaction_scale=1.0,
                 Cs=12, cv=5, copula_mode="linear", random_state=None):
        self.M = M
        self.n_pairs_features = n_pairs_features
        self.components = components
        self.interaction_scale = interaction_scale
        self.Cs = Cs
        self.cv = cv
        self.copula_mode = copula_mode
        self.random_state = random_state

    def _design(self, U):
        main = self.fmap_.transform(U) / np.sqrt(len(self.components))  # sum of blocks = a_j
        if self.pairs_ is None:
            return main
        Z = random_pair_features(U, self.pairs_, self.s_, self.t_, self.comps_, self.components)
        return np.hstack([main, Z * np.sqrt(self.interaction_scale * self.n_pairs_ / len(self.s_))])

    def _setup(self, U):
        d = U.shape[1]
        rng = np.random.default_rng(self.random_state)
        self.fmap_ = QuantileSobolevMap(self.M, self.components).fit(d)
        if d < 2 or self.n_pairs_features == 0:
            self.pairs_ = None
            return
        iu, ju = np.triu_indices(d, 1)
        self.n_pairs_ = len(iu)
        R = self.n_pairs_features
        idx = rng.integers(0, self.n_pairs_, R)
        self.pairs_ = np.column_stack([iu[idx], ju[idx]])
        self.s_, self.t_ = rng.random(R), rng.random(R)
        self.comps_ = rng.integers(0, len(self.components), (R, 2))

    def _scores(self, X):
        check_is_fitted(self, "est_")
        D = self._design(self._map(X))
        return D


class QSRandomPairsRegressor(RegressorMixin, _QSRandomPairs):
    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True)
        U = self._fit_map(X)
        self._setup(U)
        D = self._design(U)
        self.est_ = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(D, y)
        return self

    def predict(self, X):
        return self.est_.predict(self._scores(X))


class QSRandomPairsClassifier(ClassifierMixin, _QSRandomPairs):
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        U = self._fit_map(X)
        self._setup(U)
        D = self._design(U)
        self.est_ = LogisticRegressionCV(alphas=self.Cs, cv=self.cv, scoring="neg_log_loss", max_iter=2000,
                                         random_state=self.random_state).fit(D, y)
        self.classes_ = self.est_.classes_
        return self

    def predict_proba(self, X):
        return self.est_.predict_proba(self._scores(X))

    def predict(self, X):
        return self.est_.predict(self._scores(X))
