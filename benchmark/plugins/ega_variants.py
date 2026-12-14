"""Ablations of EGA for the EGA study (benchmark/ega_study/PREREG.md, part A).

Each variant changes one thing of EGA-CatBoost (benchmark/plugins/ega_plugin.py) and keeps the rest:

    EGA_K1, EGA_K5   number of added directions k = 1 or 5 (EGA uses 3)
    EGA_PCA          top-3 principal components of the standardised training features (unsupervised directions)
    EGA_PLGB         pilot model = LightGBM (8 LightGBM configurations, chosen on the inner split), base CatBoost
    LGB_EGA          EGA on LightGBM: LightGBM pilot, then LightGBM refit on the augmented features, tuned over the
                     LightGBM baseline's 8 configurations (compared with the stored LightGBM baseline)

As in EGA, the pilot is tuned and the directions are computed on training rows only (inner early-stopping split),
once per (dataset, seed), cached, and their cost is added to training time.
"""
import time

import numpy as np
from sklearn.base import BaseEstimator

from benchmark.baselines import ES_PATIENCE, ES_ROUNDS
from benchmark.plugins._common import (CATBOOST_GRID, fingerprint, fit_catboost, inner_split, raw,
                                       standardiser)
from benchmark.plugins.ega_plugin import H_STEP, N_EGOP, random_directions
from benchmark.registry import Algorithm, get

LGB_GRID = get("LightGBM").grid
_CACHE = {}


def fit_lgb(task, seed, cfg, Xf, yf, Xe, ye):
    import lightgbm as lgb
    m = (lgb.LGBMClassifier if task == "clf" else lgb.LGBMRegressor)(
        n_estimators=ES_ROUNDS, n_jobs=1, random_state=seed, verbose=-1, **cfg)
    m.fit(Xf, yf, eval_set=[(Xe, ye)], callbacks=[lgb.early_stopping(ES_PATIENCE, verbose=False)])
    loss = list(m.best_score_["valid_0"].values())[0]
    return m, float(loss), int(m.best_iteration_)


def raw_any(model, X):
    if type(model).__module__.startswith("lightgbm"):
        return np.asarray(model.predict(X, raw_score=True), float).ravel()
    return raw(model, X)


def egop(model, X, mu, sd, h=H_STEP, n=N_EGOP, seed=0):
    rng = np.random.default_rng(seed)
    Z = (X[rng.permutation(len(X))[:n]] - mu) / sd
    p = Z.shape[1]
    G = np.empty((len(Z), p))
    for j in range(p):
        e = np.zeros(p)
        e[j] = h
        G[:, j] = (raw_any(model, (Z + e) * sd + mu) - raw_any(model, (Z - e) * sd + mu)) / (2 * h)
    val, vec = np.linalg.eigh(G.T @ G / len(Z))
    return vec[:, ::-1], val[::-1]


def directions(X, y, task, seed, k, how, pilot):
    key = fingerprint(X, y, extra=f"{task}|{seed}|{k}|{how}|{pilot}")
    if key in _CACHE:
        return _CACHE[key], True
    t0 = time.perf_counter()
    mu, sd = standardiser(X)
    k = min(k, X.shape[1])
    if how == "pca":
        Z = (X - mu) / sd
        val, vec = np.linalg.eigh(Z.T @ Z / len(Z))
        V, ev = vec[:, ::-1][:, :k], val[::-1]
    elif how == "rand":
        V, ev = random_directions(X.shape[1], k, seed), np.zeros(0)
    else:
        Xf, Xe, yf, ye = inner_split(X, y, task, seed)
        fit, grid = (fit_lgb, LGB_GRID) if pilot == "lightgbm" else (fit_catboost, CATBOOST_GRID)
        fits = [fit(task, seed, cfg, Xf, yf, Xe, ye) for cfg in grid]
        best = fits[int(np.argmin([f[1] for f in fits]))][0]
        if how == "dup":
            imp = np.asarray(best.get_feature_importance() if hasattr(best, "get_feature_importance")
                             else best.feature_importances_, float)
            V, ev = np.eye(X.shape[1])[:, np.argsort(-imp)[:k]], imp[np.argsort(-imp)]
        else:
            vec, ev = egop(best, X, mu, sd, seed=seed)
            V = vec[:, :k]
    out = dict(mu=mu, sd=sd, V=V, eigvals=ev, time=time.perf_counter() - t0)
    _CACHE[key] = out
    return out, False


class EGAVariant(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None, k=3, how="egop", pilot="catboost", base="catboost"):
        self.task, self.seed, self.cfg, self.k, self.how, self.pilot, self.base = task, seed, cfg, k, how, pilot, base

    def _aug(self, X):
        X = np.asarray(X, float)
        return np.hstack([X, ((X - self.mu_) / self.sd_) @ self.V_])

    def fit(self, X, y):
        X = np.asarray(X, float)
        d, cached = directions(X, y, self.task, self.seed, self.k, self.how, self.pilot)
        self.mu_, self.sd_, self.V_, self.eigvals_ = d["mu"], d["sd"], d["V"], d["eigvals"]
        self.setup_time_s_, self.setup_cached_ = d["time"], cached
        Xf, Xe, yf, ye = inner_split(self._aug(X), y, self.task, self.seed)
        fit = fit_lgb if self.base == "lightgbm" else fit_catboost
        self.model_, self.inner_loss_, self.rounds_ = fit(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(self._aug(X))).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(self._aug(X))

    def extra_info(self):
        ev, k = self.eigvals_, self.V_.shape[1]
        share = float(ev[:k].sum() / ev.sum()) if len(ev) and ev.sum() > 0 else None
        return {"topk_share": share}


def _variant(name, desc, grid=CATBOOST_GRID, **kw):
    return Algorithm(name=name, family="Ablation EGA", grid=grid,
                     make=lambda cfg, task, seed: EGAVariant(task=task, seed=seed, cfg=cfg, **kw),
                     description=desc, fixed_params={**{"k": 3, "how": "egop", "pilot": "catboost",
                                                        "base": "catboost"}, **kw})


EGA_K1 = _variant("EGA_K1", "EGA với k=1 hướng EGOP.", k=1)
EGA_K5 = _variant("EGA_K5", "EGA với k=5 hướng EGOP.", k=5)
EGA_PCA = _variant("EGA_PCA", "Như EGA nhưng hướng = 3 thành phần chính (PCA) của đặc trưng chuẩn hoá.", how="pca")
EGA_PLGB = _variant("EGA_PLGB", "Như EGA nhưng mô hình mồi là LightGBM (8 cấu hình).", pilot="lightgbm")
LGB_EGA = _variant("LGB_EGA", "EGA trên LightGBM: mồi LightGBM, fit lại LightGBM với 3 cột EGOP.", grid=LGB_GRID,
                   pilot="lightgbm", base="lightgbm")
EGA_DUP = _variant("EGA_DUP", "Đối chứng cơ chế: thêm bản sao chuẩn hoá của 3 đặc trưng quan trọng nhất của mô hình mồi.",
                   how="dup")
