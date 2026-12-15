"""GRAFT estimator on top of CatBoost (docs/graft_algorithm_spec.md, Algorithm 1).

    margin(x) = b_c(x) + gamma_c * k(u(x), U)^T (K + Sigma_c)^-1 z_c

b_c      : CatBoost with configuration c, fitted on all training rows exactly as the CatBoost baseline is
           (same inner early-stopping split), so gamma = 0 reproduces the baseline prediction bit for bit.
z_c      : honest residual / IRLS working response of the 5-fold cross-fitted CatBoost with configuration c.
K        : infinite random oblivious forest kernel on mid-rank coordinates; geometry fitted once per (dataset, seed)
           by type-II ML on the standardised response; noise-to-signal ratio by LOO on the cross-fitted
           residuals of configuration 0.
gamma_c  : LOO gate in [0, 1] (SURE as an ablation).

Everything that does not depend on c (rank map, hyperparameters, K, kernel rows of prediction inputs) is cached
per training set inside the worker process, like the EGA plug-in does.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold, StratifiedKFold

from benchmark.plugins._common import CATBOOST_GRID, fingerprint, fit_catboost, inner_split, raw
from .core import InfiniteForestGP, RankMap, ResidualSmoother, working_response

N_FOLDS = 5
_SETUP, _KROWS, _OOF = {}, {}, {}


def cross_fit_margins(X, y, task, seed, cfg, n_folds=N_FOLDS):
    """Out-of-fold raw CatBoost output (log-odds or prediction) for every training row."""
    key = fingerprint(X, y, extra=f"oof|{task}|{seed}|{sorted(cfg.items())}|{n_folds}")
    if key in _OOF:
        return _OOF[key]
    kf = (StratifiedKFold if task == "clf" else KFold)(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.empty(len(y))
    for tr, te in kf.split(X, y):
        Xf, Xe, yf, ye = inner_split(X[tr], y[tr], task, seed)
        m, _, _ = fit_catboost(task, seed, cfg, Xf, yf, Xe, ye)
        oof[te] = raw(m, X[te])
    _OOF[key] = oof
    return oof


def in_sample_margins(X, y, task, seed, cfg):
    """Ablation: residuals of the full model on its own training rows (not honest)."""
    Xf, Xe, yf, ye = inner_split(X, y, task, seed)
    m, _, _ = fit_catboost(task, seed, cfg, Xf, yf, Xe, ye)
    return raw(m, X)


def setup(X, y, task, seed, R=8, m_fit=1000, maxiter=60):
    key = fingerprint(X, y, extra=f"setup|{task}|{seed}|{R}|{m_fit}|{maxiter}")
    if key in _SETUP:
        return _SETUP[key], True
    # a new training set: drop every cache of the previous one (each holds n x n matrices; workers run many jobs)
    _SETUP.clear()
    _KROWS.clear()
    _OOF.clear()
    t0 = time.perf_counter()
    rm = RankMap().fit(X)
    U = rm.transform(X)
    # 1. Kernel geometry (ARD rates alpha_j, interaction-order weights s2_r) by type-II ML on the response itself,
    #    exactly as the round-8 ROF-GP does (clf: least-squares on +-1 labels).
    t = 2.0 * np.asarray(y, float) - 1.0 if task == "clf" else np.asarray(y, float)
    t = (t - t.mean()) / (t.std() or 1.0)
    gp = InfiniteForestGP(R=R, m_fit=m_fit, maxiter=maxiter, seed=seed).fit_hyper(U, t, np.ones(len(t)))
    # 2. Noise-to-signal ratio of the residual process by LOO on the honest residuals of configuration 0.
    oof0 = cross_fit_margins(X, y, task, seed, CATBOOST_GRID[0])
    z0, d0 = working_response(y, oof0, task)
    scale = float(np.sqrt(np.mean(z0 ** 2 / d0))) or 1.0
    d0 = d0 / np.mean(d0)
    gp.select_ratio(U, z0 / scale, d0)
    K = gp.kernel(U, U)
    out = dict(rm=rm, U=U, gp=gp, K=K, scale=scale, smoothers={}, time=time.perf_counter() - t0)
    _SETUP[key] = out
    return out, False


class GRAFTModel(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None, gate="loo", residuals="oof"):
        self.task, self.seed, self.cfg, self.gate, self.residuals = task, seed, cfg, gate, residuals

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        S, cached = setup(X, y, self.task, self.seed)
        self.setup_time_s_, self.setup_cached_ = S["time"], cached
        self.rm_, self.U_, self.gp_ = S["rm"], S["U"], S["gp"]
        self.train_key_ = fingerprint(X, y, extra=f"{self.task}|{self.seed}")
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        self.model_, self.inner_loss_, self.rounds_ = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        if self.residuals == "oof":
            m = cross_fit_margins(X, y, self.task, self.seed, self.cfg)
        else:
            m = in_sample_margins(X, y, self.task, self.seed, self.cfg)
        z, dv = working_response(y, m, self.task)
        sc = S["scale"]
        lam = self.gp_.lam_
        dv = dv / np.mean(dv)
        if self.task == "reg":  # d = 1 for every configuration: one factorisation serves all 8
            if "reg" not in S["smoothers"]:
                S["smoothers"]["reg"] = ResidualSmoother(S["K"], lam, dv)
            sm = S["smoothers"]["reg"]
        else:  # d depends on the configuration: factorise, fit, and let it go
            sm = ResidualSmoother(S["K"], lam, dv)
        sm = sm.fit(z / sc, gate="sure" if self.gate == "sure" else "loo")
        if self.task != "reg":
            sm.release()
        self.gamma_ = {"none": 1.0, "zero": 0.0}.get(self.gate, sm.gamma)
        self.dgate_, self.trS_, self.loo_gain_ = sm.dgate, sm.trS, sm.loo_gain
        self.coef_ = self.gamma_ * sc * sm.a
        return self

    def _correction(self, X):
        if self.gamma_ == 0.0:
            return np.zeros(len(X))
        key = (self.train_key_, fingerprint(X))
        if key not in _KROWS:
            V = self.rm_.transform(X)
            _KROWS.clear() if len(_KROWS) >= 2 else None
            _KROWS[key] = self.gp_.kernel(V, self.U_)
        return _KROWS[key] @ self.coef_

    def margin(self, X):
        X = np.asarray(X, float)
        return raw(self.model_, X) + self._correction(X)

    def predict(self, X):
        f = self.margin(X)
        return (f > 0).astype(int) if self.task == "clf" else f

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.margin(X)))
        return np.column_stack([1 - p, p])

    def extra_info(self):
        return {"gamma": self.gamma_, "loo_gain": self.loo_gain_, "trS": self.trS_, "hyper": self.gp_.hyper(),
                "nll": self.gp_.nll_}
