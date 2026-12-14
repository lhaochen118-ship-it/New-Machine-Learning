"""D4  QSPairScreen: quantile-Sobolev ANOVA model of order <= 2, fitted as one convex
group elastic net, with interaction groups chosen by a KKT (gradient) screen.

Added after Wave 0 (see docs/qsa_experiment_plan.md, "Thay đổi sau Wave 0").  Design
reasons taken from the Wave 0 diagnosis:
  * D1 (additive) fixed the loss (R1) and the cost (R4) but cannot express interactions,
    so it lost to CSAK on friedman1 and mixed_smoothness;
  * D3 added interactions through *random* features, whose Monte-Carlo variance under a
    single shared L2 penalty made the fit worse than D1.
D4 keeps D1's convex group penalty and replaces the random interaction features by
deterministic tensor-product groups, one group per pair (j, k).  Only the pairs whose
group-lasso KKT condition is most violated at the additive solution are admitted:

    score_jk = || Phi_jk^T  dLoss/dZ (Z_add) ||_F / sqrt(p_jk)

A pair group with score_jk <= alpha * lambda would stay exactly zero if it were added to
the additive problem at that lambda (Proposition Q3 in docs/qsa_theory.md), so the screen
ranks pairs by how strongly the additive fit's residual asks for them.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted, check_X_y

from .features import COMPONENTS, QuantileSobolevMap
from .models import _InputMap, _cv_score, _targets
from .solvers import fista, lambda_max, loss_grad

log = logging.getLogger("qsa")


def _intercept0(kind, Y):
    if kind == "squared":
        return Y.mean(0)
    if kind == "logistic":
        m = np.clip(Y.mean(0), 1e-6, 1 - 1e-6)
        return np.log(m / (1 - m))
    return np.log(Y.mean(0) + 1e-12)


def cv_group_path(kind, Phi, Y, groups, task, alpha, n_lambdas, lambda_ratio, cv, max_iter, tol, seed):
    """K-fold CV over a warm-started lambda path, then refit on all rows.

    Returns (B, b, lambdas, cv_error, best_index)."""
    gsize = np.bincount(groups)
    b0 = _intercept0(kind, Y)
    lmax = lambda_max(kind, Phi, Y, groups, gsize, alpha, b0)
    lams = lmax * np.logspace(0, np.log10(lambda_ratio), n_lambdas)

    def path(P, T, upto):
        B, b, out = None, None, []
        for lam in lams[:upto]:
            B, b, _ = fista(kind, P, T, groups, lam, alpha, B, b, None, max_iter, tol)
            out.append((B.copy(), b.copy()))
        return out

    if task == "clf":
        yi = np.argmax(Y, 1) if Y.shape[1] > 1 else Y[:, 0].astype(int)
        splits = StratifiedKFold(cv, shuffle=True, random_state=seed).split(Phi, yi)
    else:
        splits = KFold(cv, shuffle=True, random_state=seed).split(Phi)
    err = np.zeros(n_lambdas)
    for tr, va in splits:
        for i, (B, b) in enumerate(path(Phi[tr], Y[tr], n_lambdas)):
            err[i] += _cv_score(kind, Phi[va] @ B + b, Y[va])
    err /= cv
    best = int(np.argmin(err))
    B, b = path(Phi, Y, best + 1)[-1]
    return B, b, lams, err, best


class _QSPairScreen(_InputMap, BaseEstimator):
    def __init__(self, M=16, components=COMPONENTS, pair_M=3, max_pairs=20, alpha=0.9, n_lambdas=15,
                 lambda_ratio=1e-3, cv=5, max_iter=500, tol=1e-6, copula_mode="linear", random_state=None):
        self.M = M
        self.components = components
        self.pair_M = pair_M
        self.max_pairs = max_pairs
        self.alpha = alpha
        self.n_lambdas = n_lambdas
        self.lambda_ratio = lambda_ratio
        self.cv = cv
        self.max_iter = max_iter
        self.tol = tol
        self.copula_mode = copula_mode
        self.random_state = random_state

    # -- interaction blocks -------------------------------------------------
    def _pair_block(self, Bv, j, k):
        q = Bv.shape[2]
        return (Bv[:, j, :, None] * Bv[:, k, None, :]).reshape(len(Bv), q * q)

    def _var_basis(self, U):
        """(n, d, q) reduced per-variable basis used inside tensor products."""
        F = self.pmap_.transform(U)
        q = F.shape[1] // U.shape[1]
        return F.reshape(len(U), U.shape[1], q)

    def _pair_design(self, U):
        if not len(self.pairs_):
            return np.zeros((len(U), 0))
        Bv = self._var_basis(U)
        P = np.hstack([self._pair_block(Bv, j, k) for j, k in self.pairs_])
        return (P - self.pair_mean_) * self.pair_scale_

    def _design(self, U):
        return np.hstack([self.fmap_.transform(U), self._pair_design(U)])

    # -- fit ------------------------------------------------------------------
    def _fit(self, X, y, task):
        X, y = check_X_y(X, y, y_numeric=(task == "reg"))
        U = self._fit_map(X)
        n, d = U.shape
        self.fmap_ = QuantileSobolevMap(self.M, self.components).fit(d)
        self.pmap_ = QuantileSobolevMap(self.pair_M, self.components).fit(d)
        Phi = self.fmap_.transform(U)
        main_rms = float(np.sqrt(np.mean(Phi.var(0))))
        kind, Y, self.yscale_, self.le_ = _targets(task, y)
        self.kind_ = kind
        g_main = self.fmap_.groups_
        args = (self.alpha, self.n_lambdas, self.lambda_ratio, self.cv, self.max_iter, self.tol, self.random_state)
        # stage 1: the additive (D1) solution
        B1, b1, _, _, _ = cv_group_path(kind, Phi, Y, g_main, task, *args)
        _, G = loss_grad(kind, Phi @ B1 + b1, Y)
        # stage 2: KKT screen of every pair group at the additive solution
        Bv = self._var_basis(U)
        iu, ju = np.triu_indices(d, 1)
        scores = np.empty(len(iu))
        for t, (j, k) in enumerate(zip(iu, ju)):
            Pj = self._pair_block(Bv, j, k)
            Pj = Pj - Pj.mean(0)
            sc = main_rms / (np.sqrt(np.mean(Pj.var(0))) + 1e-12)
            scores[t] = np.linalg.norm(sc * (Pj.T @ G)) / np.sqrt(Pj.shape[1])
        order = np.argsort(-scores)[: min(self.max_pairs, len(iu))]
        self.pair_scores_ = scores
        self.pairs_ = np.column_stack([iu[order], ju[order]]) if len(order) else np.zeros((0, 2), int)
        if len(self.pairs_):
            Praw = np.hstack([self._pair_block(Bv, j, k) for j, k in self.pairs_])
            self.pair_mean_ = Praw.mean(0)
            q2 = Bv.shape[2] ** 2
            blk_rms = np.sqrt(np.mean((Praw - self.pair_mean_).var(0).reshape(-1, q2), 1)) + 1e-12
            self.pair_scale_ = np.repeat(main_rms / blk_rms, q2)
        q2 = Bv.shape[2] ** 2
        groups = np.concatenate([g_main, g_main.max() + 1 + np.repeat(np.arange(len(self.pairs_)), q2)])
        self.groups_ = groups
        D = np.hstack([Phi, self._pair_design(U)])
        # stage 3: one convex problem over main + screened pair groups
        self.coef_, self.intercept_, self.lambdas_, self.cv_error_, best = cv_group_path(
            kind, D, Y, groups, task, *args)
        self.lambda_ = self.lambdas_[best]
        norms = np.sqrt(np.bincount(groups, weights=np.sum(self.coef_ ** 2, 1)))
        self.group_norms_ = norms
        n_main = g_main.max() + 1
        self.active_pairs_ = [tuple(p) for p, nm in zip(self.pairs_, norms[n_main:]) if nm > 0]
        log.info("QSPairScreen: lambda=%.3g, active main groups %d/%d, active pairs %d/%d", self.lambda_,
                 int(np.sum(norms[:n_main] > 0)), n_main, len(self.active_pairs_), len(self.pairs_))
        return self

    def _scores(self, X):
        check_is_fitted(self, "coef_")
        return self._design(self._map(X)) @ self.coef_ + self.intercept_


class QSPairScreenRegressor(RegressorMixin, _QSPairScreen):
    def fit(self, X, y):
        return self._fit(X, y, "reg")

    def predict(self, X):
        mu, sd = self.yscale_
        return self._scores(X)[:, 0] * sd + mu


class QSPairScreenClassifier(ClassifierMixin, _QSPairScreen):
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
