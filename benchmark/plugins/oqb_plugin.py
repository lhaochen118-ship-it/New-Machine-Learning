"""OQB-CatBoost (round 9, direction D2): CatBoost with split borders placed by optimal-quantisation density.

    python -m benchmark.run --algos benchmark.plugins.oqb_plugin:OQB --out benchmark/results/round9/oqb.jsonl

Mechanism (docs/graft_research_report.md, section D2; docs/graft_theory.md, Proposition Q):
1. Seed model = CatBoost, configuration CATBOOST_GRID[0], fitted on the inner early-stopping split of the
   training rows only.
2. For every numeric feature j with more than 254 distinct training values, estimate in rank space
   u_j = F_j(x_j) the mean squared partial derivative  g_j(u) = E[(d f / d u_j)^2 | u_j = u]  of the seed's raw
   output, by central differences (step DELTA in u, mapped back through the empirical quantile function) on
   <= N_GRAD rows, averaged in N_BINS equal-width u-bins.
3. Asymptotic quantisation theory for a piecewise-constant approximation along u_j gives the optimal point
   density lambda(u) proportional to g_j(u)^{1/3}. Mix with the uniform density (weight ETA) for robustness,
   put 254 borders at the (k - 1/2)/254 quantiles of lambda and map them back to x with the empirical quantile.
4. Pass those borders to CatBoost through `input_borders` (all other features keep CatBoost's own default
   borders, saved from a Pool quantised on the same rows) and refit; the benchmark tunes over the same 8
   configurations on its validation split, like every other algorithm.
Steps 1-3 run once per (dataset, seed) and are cached in the worker; their cost is added to training time.
"""
import os
import tempfile
import time

import numpy as np
from sklearn.base import BaseEstimator

from benchmark.plugins._common import CATBOOST_GRID, fingerprint, fit_catboost, inner_split, raw
from benchmark.registry import Algorithm

N_BORDERS, N_GRAD, N_BINS, DELTA, ETA = 254, 2000, 40, 0.02, 0.2
_CACHE = {}


def _quantile(sorted_col, u):
    n = len(sorted_col)
    return np.interp(np.clip(u, 0.0, 1.0) * (n - 1), np.arange(n), sorted_col)


def oqb_borders(model, X, seed=0, n_borders=N_BORDERS, eta=ETA, density="oqb"):
    """List of border arrays, one per feature (None = let CatBoost choose)."""
    rng = np.random.default_rng(seed)
    rows = X[rng.permutation(len(X))[:N_GRAD]]
    out = []
    for j in range(X.shape[1]):
        col = np.sort(X[:, j])
        uniq = np.unique(col)
        if len(uniq) <= n_borders + 1:
            out.append(None)
            continue
        n = len(col)
        u = (np.searchsorted(col, rows[:, j], "left") + np.searchsorted(col, rows[:, j], "right")) / (2.0 * n)
        if density == "uniform":
            lam = np.ones(N_BINS)
        else:
            up, um = np.clip(u + DELTA, 0, 1), np.clip(u - DELTA, 0, 1)
            Xp, Xm = rows.copy(), rows.copy()
            Xp[:, j], Xm[:, j] = _quantile(col, up), _quantile(col, um)
            g = (raw(model, Xp) - raw(model, Xm)) / np.maximum(up - um, 1e-9)
            b = np.minimum((u * N_BINS).astype(int), N_BINS - 1)
            s = np.bincount(b, g ** 2, N_BINS)
            c = np.bincount(b, None, N_BINS)
            m = np.where(c > 0, s / np.maximum(c, 1), np.nan)
            m = np.where(np.isnan(m), np.nanmean(m) if np.isfinite(np.nanmean(m)) else 1.0, m)
            lam = np.cbrt(np.maximum(m, 0.0))
            lam = lam / lam.mean() if lam.mean() > 0 else np.ones(N_BINS)
        lam = (1 - eta) * lam + eta
        cdf = np.concatenate([[0.0], np.cumsum(lam)]) / lam.sum()
        grid = np.linspace(0, 1, N_BINS + 1)
        uk = np.interp((np.arange(n_borders) + 0.5) / n_borders, cdf, grid)
        bx = np.unique(_quantile(col, uk))
        bx = bx[(bx > uniq[0]) & (bx < uniq[-1])]
        out.append(bx)
    return out


def write_borders(borders, path, Xf, yf):
    """Write CatBoost's own default borders (quantised on the rows CatBoost trains on), with the borders of every
    feature that OQB handles replaced. Any `input_borders` file switches CatBoost's default quantisation off for
    features the file does not list, so a partial file is NOT "default elsewhere" (bug found in Wave 0, see
    docs/graft_results.md); starting from the saved defaults makes OQB differ from CatBoost only where intended."""
    from catboost import Pool
    pool = Pool(Xf, yf)
    pool.quantize()
    pool.save_quantization_borders(path)
    lines = [ln for ln in open(path).read().splitlines() if ln.strip()]
    keep = [ln for ln in lines if borders[int(ln.split("\t")[0])] is None]
    with open(path, "w") as f:
        for ln in keep:
            f.write(ln + "\n")
        for j, b in enumerate(borders):
            if b is None:
                continue
            for v in b:
                f.write(f"{j}\t{v:.17g}\n")


def setup(X, y, task, seed, density):
    key = fingerprint(X, y, extra=f"oqb|{task}|{seed}|{density}")
    if key in _CACHE:
        return _CACHE[key], True
    t0 = time.perf_counter()
    Xf, Xe, yf, ye = inner_split(X, y, task, seed)
    model, _, _ = fit_catboost(task, seed, CATBOOST_GRID[0], Xf, yf, Xe, ye)
    borders = oqb_borders(model, X, seed=seed, density=density)
    fd, path = tempfile.mkstemp(prefix="oqb_", suffix=".tsv")
    os.close(fd)
    write_borders(borders, path, Xf, yf)
    out = dict(path=path, n_custom=sum(b is not None for b in borders), time=time.perf_counter() - t0)
    _CACHE[key] = out
    return out, False


class OQBModel(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None, density="oqb"):
        self.task, self.seed, self.cfg, self.density = task, seed, cfg, density

    def fit(self, X, y):
        X = np.asarray(X, float)
        d, cached = setup(X, y, self.task, self.seed, self.density)
        self.setup_time_s_, self.setup_cached_, self.n_custom_ = d["time"], cached, d["n_custom"]
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        self.model_, self.inner_loss_, self.rounds_ = fit_catboost(
            self.task, self.seed, self.cfg, Xf, yf, Xe, ye, input_borders=d["path"])
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X, float))).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, float))

    def extra_info(self):
        return {"features_with_oqb_borders": self.n_custom_}


_FIXED = {"base": "CatBoost", "borders": N_BORDERS, "grad_rows": N_GRAD, "bins": N_BINS, "delta_u": DELTA,
          "uniform_mix": ETA, "seed_model": "CatBoost CATBOOST_GRID[0] on the inner split", "max_rounds": 1000,
          "early_stopping_patience": 30}

OQB = Algorithm(
    name="OQB", family="Gradient boosting (mới)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: OQBModel(task=task, seed=seed, cfg=cfg),
    description="CatBoost với 254 ngưỡng chia đặt theo mật độ lượng tử hoá tối ưu (đạo hàm^(2/3) trong không gian hạng).",
    fixed_params=_FIXED)

OQB_UNIFORM = Algorithm(
    name="OQB_UNIFORM", family="Đối chứng (OQB)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: OQBModel(task=task, seed=seed, cfg=cfg, density="uniform"),
    description="Đối chứng của OQB: 254 ngưỡng đặt đều theo phân vị (cùng đường ống, mật độ đều).",
    fixed_params={**_FIXED, "density": "uniform"})
