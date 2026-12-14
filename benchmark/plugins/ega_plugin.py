"""EGA-CatBoost: CatBoost on EGOP-augmented features (docs/next_directions_round4.md, section 2).

    python -m benchmark.evaluate --algo benchmark.plugins.ega_plugin:EGA --name EGA

Mechanism, as specified (Wave 0 proposal, "EGA-CatBoost"):
1. Seed model = CatBoost tuned over the same 8 configurations as the CatBoost baseline. To keep the benchmark
   validation split for the final choice only, the seed is tuned on the inner early-stopping split of the
   training rows (lowest inner Logloss / RMSE).
2. EGOP  M = E[grad f grad f^T] of the seed's raw output (log-odds for classification) on <= 2000 training rows,
   in standardised coordinates (training mean / sd), by central differences with step h = 0.25 sd.
3. V_k = top k = 3 eigenvectors of M. Add the columns  ((X - mu) / sd) V_k  and refit CatBoost; the benchmark
   tunes that refit over the same 8 configurations on the validation split, like every other algorithm.

Steps 1-2 do not depend on the configuration being tried, so they run once per (dataset, seed) and are cached
inside the worker. Their cost is reported once in tuning time and added to the training time of the selected
configuration (`setup_time_s_`), so timings stay comparable with the baselines.
"""
import time

import numpy as np
from sklearn.base import BaseEstimator

from benchmark.baselines import BASELINES  # noqa: F401
from benchmark.plugins._common import (CATBOOST_GRID, fingerprint, fit_catboost, inner_split, raw,
                                       standardiser)
from benchmark.registry import Algorithm

K, H_STEP, N_EGOP = 3, 0.25, 2000
_CACHE = {}


def egop_directions(model, Xs, mu, sd, k=K, h=H_STEP, n=N_EGOP, seed=0):
    """Top-k eigenvectors (columns) and all eigenvalues (descending) of the EGOP of `model`, in standardised
    coordinates. `Xs` are training rows in the original scale."""
    rng = np.random.default_rng(seed)
    Z = (Xs[rng.permutation(len(Xs))[:n]] - mu) / sd
    p = Z.shape[1]
    G = np.empty((len(Z), p))
    for j in range(p):
        e = np.zeros(p)
        e[j] = h
        G[:, j] = (raw(model, (Z + e) * sd + mu) - raw(model, (Z - e) * sd + mu)) / (2 * h)
    M = G.T @ G / len(Z)
    val, vec = np.linalg.eigh(M)
    return vec[:, ::-1][:, :k], val[::-1]


def random_directions(p, k=K, seed=0):
    """Control RAND: k random orthonormal directions (same draw as experiments/round4_egop_placebo.py)."""
    Q, _ = np.linalg.qr(np.random.default_rng(1000 + seed).normal(size=(p, k)))
    return Q


def seed_and_directions(X, y, task, seed, k=K, directions="egop"):
    key = fingerprint(X, y, extra=f"{task}|{seed}|{k}|{directions}")
    if key in _CACHE:
        return _CACHE[key], True
    t0 = time.perf_counter()
    if directions == "rand":
        mu, sd = standardiser(X)
        out = dict(mu=mu, sd=sd, V=random_directions(X.shape[1], k, seed), eigvals=np.zeros(0), seed_cfg=-1,
                   seed_time=time.perf_counter() - t0)
        _CACHE[key] = out
        return out, False
    Xf, Xe, yf, ye = inner_split(X, y, task, seed)
    fits = [fit_catboost(task, seed, cfg, Xf, yf, Xe, ye) for cfg in CATBOOST_GRID]
    i = int(np.argmin([f[1] for f in fits]))
    mu, sd = standardiser(X)
    if k > 0:
        V, ev = egop_directions(fits[i][0], X, mu, sd, k=k, seed=seed)
    else:
        V, ev = np.zeros((X.shape[1], 0)), np.zeros(0)
    out = dict(mu=mu, sd=sd, V=V, eigvals=ev, seed_cfg=i, seed_time=time.perf_counter() - t0)
    _CACHE[key] = out
    return out, False


class EGAModel(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None, k=K, directions="egop"):
        self.task, self.seed, self.cfg, self.k, self.directions = task, seed, cfg, k, directions

    def _aug(self, X):
        X = np.asarray(X, float)
        return np.hstack([X, ((X - self.mu_) / self.sd_) @ self.V_])

    def fit(self, X, y):
        X = np.asarray(X, float)
        d, cached = seed_and_directions(X, y, self.task, self.seed, self.k, self.directions)
        self.mu_, self.sd_, self.V_ = d["mu"], d["sd"], d["V"]
        self.seed_cfg_, self.eigvals_ = d["seed_cfg"], d["eigvals"]
        self.setup_time_s_, self.setup_cached_ = d["seed_time"], cached
        Xf, Xe, yf, ye = inner_split(self._aug(X), y, self.task, self.seed)
        self.model_, self.inner_loss_, self.rounds_ = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(self._aug(X))).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(self._aug(X))

    def extra_info(self):
        ev = self.eigvals_
        return {"seed_cfg_index": self.seed_cfg_,
                "egop_topk_share": float(ev[:self.k].sum() / ev.sum()) if len(ev) and ev.sum() > 0 else None}


EGA = Algorithm(
    name="EGA", family="Gradient boosting (mới)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: EGAModel(task=task, seed=seed, cfg=cfg),
    description="EGA-CatBoost: thêm 3 cột X·V_k (vector riêng lớn nhất của EGOP từ CatBoost mồi) rồi fit lại CatBoost.",
    fixed_params={"base": "CatBoost", "k": K, "egop_step_sd": H_STEP, "egop_rows": N_EGOP,
                  "seed_model": "CatBoost, 8 cấu hình, chọn trên split early-stopping bên trong train",
                  "max_rounds": 1000, "early_stopping_patience": 30, "early_stopping_split": 0.15})


RAND = Algorithm(
    name="RAND", family="Đối chứng (EGA)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: EGAModel(task=task, seed=seed, cfg=cfg, directions="rand"),
    description="Đối chứng của EGA: thêm 3 cột theo 3 hướng trực chuẩn ngẫu nhiên thay cho EGOP, rồi fit CatBoost.",
    fixed_params={"base": "CatBoost", "k": K, "directions": "ngẫu nhiên trực chuẩn, rng 1000 + seed",
                  "max_rounds": 1000, "early_stopping_patience": 30, "early_stopping_split": 0.15})
