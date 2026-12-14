"""EGA-2: EGA rebuilt from the theory in benchmark/ega_study/EGA2.md.

Changes from EGA (benchmark/plugins/ega_plugin.py), each tied to a statement in EGA2.md:
1. Exact Gaussian-smoothed EGOP of the CatBoost pilot (Theorems 1-2). The gradient of a tree ensemble is zero almost
   everywhere; EGA used finite differences. EGA-2 smooths the pilot with an isotropic Gaussian of width h (in
   standardised coordinates) and computes the gradient of the smoothed pilot in closed form from the oblivious trees.
   Smoothing keeps the multi-index structure exactly, so the smoothed EGOP lies in the index space.
2. Number of directions k by the largest eigengap ratio, and directions that are almost one original axis are dropped
   (Proposition 1 of THEORY.md: an axis direction gives an axis-aligned tree nothing new).
3. Do-no-harm grid (Theorem 4): 4 CatBoost configurations x {without, with} the added directions, so validation can
   fall back to plain CatBoost.
"""
import json
import os
import tempfile
import time

import numpy as np
from scipy.special import ndtr
from sklearn.base import BaseEstimator

from benchmark.plugins._common import CATBOOST_GRID, fingerprint, fit_catboost, inner_split, standardiser
from benchmark.registry import Algorithm

H = 0.25          # smoothing width, standardised units (same as EGA's finite-difference step)
N_EGOP = 1000     # training rows used for the EGOP
K_MAX = 5
AXIS_TOL = 0.1    # drop a direction whose 1 - max_i V_ij^2 is below this
BASE_CFGS = [CATBOOST_GRID[i] for i in (0, 1, 3, 5)]
GRID = [dict(cb=c, aug=a) for c in BASE_CFGS for a in (False, True)]
_CACHE = {}
_PHI = 1 / np.sqrt(2 * np.pi)


def _trees(model):
    """Oblivious trees of a fitted CatBoost model: (scale, bias, [(features, borders, leaf_values)])."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.json")
        model.save_model(p, format="json")
        j = json.load(open(p))
    sb = j.get("scale_and_bias", [1, [0]])
    scale, bias = float(sb[0]), float(np.ravel(sb[1])[0]) if len(np.ravel(sb[1])) else 0.0
    out = []
    for t in j["oblivious_trees"]:
        f = [s["float_feature_index"] for s in t["splits"]]
        b = [s["border"] for s in t["splits"]]
        out.append((f, b, np.asarray(t["leaf_values"], float)))
    return scale, bias, out


def smoothed_value_and_grad(model, X, sigma):
    """Value and gradient (in x units) of E[F(x + sigma * delta)], delta ~ N(0, I), where F is the raw output of an
    oblivious-tree CatBoost model and sigma is a per-feature vector. Exact, no sampling."""
    scale, bias, trees = _trees(model)
    n, p = X.shape
    val = np.zeros(n)
    grad = np.zeros((n, p))
    letters = "abcdefghijklmopqrstuvwxyz"  # no 'n'
    for feats, borders, leaves in trees:
        d = len(feats)
        if d == 0:
            val += leaves[0]
            continue
        # axis i of V is bit i of the leaf index (bit i = 1 when x[feats[i]] > borders[i])
        V = leaves.reshape((2,) * d).transpose(tuple(range(d - 1, -1, -1)))
        groups = {}
        for i, f in enumerate(feats):
            groups.setdefault(f, []).append(i)
        tens, dtens, subs = [], [], []
        for f, pos in groups.items():
            bs = np.array([borders[i] for i in pos])
            cuts = np.unique(bs)
            z = (cuts[None, :] - X[:, [f]]) / sigma[f]                   # n x r
            cdf = np.hstack([np.zeros((n, 1)), ndtr(z), np.ones((n, 1))])  # P(t <= c_k), with c_0=-inf, c_{r+1}=inf
            pdf = np.hstack([np.zeros((n, 1)), _PHI * np.exp(-0.5 * z ** 2), np.zeros((n, 1))])
            prob = np.diff(cdf, axis=1)                                    # n x (r+1): interval k = (c_k, c_{k+1}]
            dprob = -np.diff(pdf, axis=1) / sigma[f]                       # d/dx of each interval probability
            m = len(pos)
            J = np.zeros((n,) + (2,) * m)
            dJ = np.zeros_like(J)
            for k in range(len(cuts) + 1):
                lo = -np.inf if k == 0 else cuts[k - 1]                    # t > lo
                bits = tuple(int(b <= lo) for b in bs)                     # t > b  iff  b <= lo
                J[(slice(None),) + bits] += prob[:, k]
                dJ[(slice(None),) + bits] += dprob[:, k]
            tens.append(J)
            dtens.append((f, dJ))
            subs.append("n" + "".join(letters[i] for i in pos))
        vsub = "".join(letters[i] for i in range(d))
        expr = vsub + "," + ",".join(subs) + "->n"
        val += np.einsum(expr, V, *tens, optimize=True)
        for gi, (f, dJ) in enumerate(dtens):
            ops = list(tens)
            ops[gi] = dJ
            grad[:, f] += np.einsum(expr, V, *ops, optimize=True)
    return scale * val + bias, scale * grad


def smoothed_egop(model, X, mu, sd, h=H, n=N_EGOP, seed=0):
    rng = np.random.default_rng(seed)
    Xs = X[rng.permutation(len(X))[:n]]
    _, g = smoothed_value_and_grad(model, Xs, h * sd)
    G = g * sd  # gradient in standardised coordinates
    val, vec = np.linalg.eigh(G.T @ G / len(G))
    return vec[:, ::-1], np.clip(val[::-1], 0, None)


def choose_directions(vec, val, k_max=K_MAX, axis_tol=AXIS_TOL):
    p = len(val)
    km = max(1, min(k_max, p - 1))
    ratios = [val[k - 1] / max(val[k], 1e-12 * val[0] + 1e-300) for k in range(1, km + 1)]
    k = int(np.argmax(ratios)) + 1
    V = vec[:, :k]
    keep = (1 - (V ** 2).max(0)) > axis_tol
    return V[:, keep], k


def directions(X, y, task, seed):
    key = fingerprint(X, y, extra=f"ega2|{task}|{seed}")
    if key in _CACHE:
        return _CACHE[key], True
    t0 = time.perf_counter()
    Xf, Xe, yf, ye = inner_split(X, y, task, seed)
    fits = [fit_catboost(task, seed, cfg, Xf, yf, Xe, ye) for cfg in CATBOOST_GRID]
    pilot = fits[int(np.argmin([f[1] for f in fits]))][0]
    mu, sd = standardiser(X)
    vec, val = smoothed_egop(pilot, X, mu, sd, seed=seed)
    V, k = choose_directions(vec, val)
    out = dict(mu=mu, sd=sd, V=V, k_gap=k, eigvals=val, time=time.perf_counter() - t0)
    _CACHE[key] = out
    return out, False


class EGA2Model(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None):
        self.task, self.seed, self.cfg = task, seed, cfg

    def _aug(self, X):
        X = np.asarray(X, float)
        if not self.cfg["aug"] or self.V_.shape[1] == 0:
            return X
        return np.hstack([X, ((X - self.mu_) / self.sd_) @ self.V_])

    def fit(self, X, y):
        X = np.asarray(X, float)
        d, cached = directions(X, y, self.task, self.seed)
        self.mu_, self.sd_, self.V_, self.k_gap_ = d["mu"], d["sd"], d["V"], d["k_gap"]
        self.setup_time_s_, self.setup_cached_ = d["time"], cached
        Xf, Xe, yf, ye = inner_split(self._aug(X), y, self.task, self.seed)
        self.model_, self.inner_loss_, self.rounds_ = fit_catboost(self.task, self.seed, self.cfg["cb"], Xf, yf, Xe, ye)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(self._aug(X))).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(self._aug(X))

    def extra_info(self):
        return {"k_gap": self.k_gap_, "k_used": int(self.V_.shape[1]) if self.cfg["aug"] else 0}


EGA2 = Algorithm(
    name="EGA2", family="Gradient boosting (mới)", grid=GRID,
    make=lambda cfg, task, seed: EGA2Model(task=task, seed=seed, cfg=cfg),
    description="EGA-2: EGOP làm trơn Gauss tính đúng dạng đóng từ cây oblivious của CatBoost mồi, k theo khoảng cách "
                "trị riêng, bỏ hướng gần trục, lưới 4 cấu hình CatBoost x {không thêm, thêm}.",
    fixed_params={"base": "CatBoost", "h": H, "egop_rows": N_EGOP, "k_max": K_MAX, "axis_tol": AXIS_TOL,
                  "seed_model": "CatBoost, 8 cấu hình, chọn trên split early-stopping bên trong train",
                  "max_rounds": 1000, "early_stopping_patience": 30, "early_stopping_split": 0.15})
