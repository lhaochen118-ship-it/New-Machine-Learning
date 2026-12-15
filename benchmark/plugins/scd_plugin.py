"""SCD-CatBoost (round 9, direction D3): CatBoost with Stein-copula directions added as columns.

    python -m benchmark.run --algos benchmark.plugins.scd_plugin:SCD --out benchmark/results/round9/scd.jsonl

Mechanism (docs/graft_research_report.md, section D3; docs/graft_theory.md, Proposition S):
1. Gaussian-copula scores  Z = Phi^{-1}(u)  with u the mid-rank ECDF of each training column, then whitened:
   W = (Z - mean) Sigma^{-1/2}.
2. With t the standardised target (2y - 1 for classification), Stein's identity for a Gaussian W gives
   E[t W] = E[grad f] (average derivative, first order) and E[t (W W^T - I)] = E[Hessian f] (principal Hessian
   directions, Li 1992). Directions: the normalised first-order vector and the top-2 eigenvectors of the second
   order matrix by |eigenvalue|.
3. Add the 3 columns W V to the raw features and refit CatBoost over the same 8 configurations.
Model-free: no seed model. Computed once per (dataset, seed) and cached; the cost is added to training time.
"""
import time

import numpy as np
from scipy.special import ndtri
from sklearn.base import BaseEstimator

from benchmark.plugins._common import CATBOOST_GRID, fingerprint, fit_catboost, inner_split
from benchmark.registry import Algorithm
from rofgp.core import RankMap

K2 = 2
_CACHE = {}


def stein_directions(X, y, task, k2=K2):
    rm = RankMap().fit(X)
    Z = ndtri(np.clip(rm.transform(X), 1e-4, 1 - 1e-4))
    mu = Z.mean(0)
    C = np.cov(Z - mu, rowvar=False) + 1e-6 * np.eye(Z.shape[1])
    ev, Q = np.linalg.eigh(C)
    Wh = Q @ np.diag(1 / np.sqrt(np.maximum(ev, 1e-8))) @ Q.T
    W = (Z - mu) @ Wh
    t = 2.0 * np.asarray(y, float) - 1.0 if task == "clf" else np.asarray(y, float)
    t = (t - t.mean()) / (t.std() or 1.0)
    m1 = W.T @ t / len(t)
    M2 = (W * t[:, None]).T @ W / len(t) - t.mean() * np.eye(W.shape[1])
    val, vec = np.linalg.eigh(M2)
    order = np.argsort(-np.abs(val))[:k2]
    V = np.column_stack([m1 / (np.linalg.norm(m1) or 1.0), vec[:, order]])
    return dict(rm=rm, mu=mu, Wh=Wh, V=V, m1_norm=float(np.linalg.norm(m1)), eig=val[order].tolist())


class SCDModel(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None):
        self.task, self.seed, self.cfg = task, seed, cfg

    def _aug(self, X):
        X = np.asarray(X, float)
        Z = ndtri(np.clip(self.d_["rm"].transform(X), 1e-4, 1 - 1e-4))
        return np.hstack([X, ((Z - self.d_["mu"]) @ self.d_["Wh"]) @ self.d_["V"]])

    def fit(self, X, y):
        X = np.asarray(X, float)
        key = fingerprint(X, y, extra=f"scd|{self.task}")
        cached = key in _CACHE
        if not cached:
            t0 = time.perf_counter()
            d = stein_directions(X, y, self.task)
            d["time"] = time.perf_counter() - t0
            _CACHE[key] = d
        self.d_ = _CACHE[key]
        self.setup_time_s_, self.setup_cached_ = self.d_["time"], cached
        Xf, Xe, yf, ye = inner_split(self._aug(X), y, self.task, self.seed)
        self.model_, self.inner_loss_, self.rounds_ = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(self._aug(X))).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(self._aug(X))

    def extra_info(self):
        return {"m1_norm": self.d_["m1_norm"], "phd_eigs": self.d_["eig"]}


SCD = Algorithm(
    name="SCD", family="Gradient boosting (mới)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: SCDModel(task=task, seed=seed, cfg=cfg),
    description="CatBoost thêm 3 cột theo hướng Stein trên copula Gauss (đạo hàm trung bình + 2 hướng pHd).",
    fixed_params={"base": "CatBoost", "directions": "1 ADE + 2 pHd", "copula": "Gaussian, mid-rank",
                  "max_rounds": 1000, "early_stopping_patience": 30})
