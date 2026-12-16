"""Round 10 variants of GRAFT (docs/round10_plan.md). The round-9 GRAFTModel is left untouched.

One estimator, GRAFTX, with switches; every switch at its default reproduces GRAFT's numerics except where
noted (the residual/geometry setup is recomputed here, not shared with graft.model's caches).

    base       "catboost" | "lightgbm" | "xgboost"        direction 4 (GRAFT on any base model)
    kernel     "forest" | "rbf" | "matern12"               direction 0 ablation (ARD kernels in rank space)
    residuals  "own" | "ref"                               direction 1: "ref" = cross-fitted residuals of grid[0]
    m_fit      rows for type-II ML (1000 in GRAFT)         direction 1 uses 500
    geometry   "ml2" | "loo"                               direction 2: re-tune s2_r, lam, alpha scale by LOO
    backfit    0 | 1                                       direction 3: one honest backfitting round
    laplace    False | True                                direction 5: Newton to the Laplace mode (clf)
    mode       "graft" | "stack"                           direction 0: stacking baseline (CatBoost + GP on y)
"""
from __future__ import annotations

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold, StratifiedKFold

from benchmark.plugins._common import CATBOOST_GRID, fingerprint, inner_split
from benchmark.baselines import ES_PATIENCE, ES_ROUNDS
from rofgp.core import _esp
from math import comb

from .core import InfiniteForestGP, RankMap, ResidualSmoother, loo_gate, loo_residuals, working_response

N_FOLDS = 5
LGBM_GRID = [dict(learning_rate=a, num_leaves=b, min_child_samples=c, reg_lambda=e) for a, b, c, e in
             [(0.1, 31, 20, 0), (0.05, 31, 20, 0), (0.1, 15, 20, 0), (0.1, 63, 20, 0),
              (0.1, 31, 5, 0), (0.1, 31, 50, 0), (0.1, 31, 20, 10), (0.05, 63, 50, 10)]]
XGB_GRID = [dict(learning_rate=a, max_depth=b, min_child_weight=c, reg_lambda=e) for a, b, c, e in
            [(0.1, 6, 1, 1), (0.05, 6, 1, 1), (0.1, 4, 1, 1), (0.1, 8, 1, 1), (0.1, 6, 5, 1),
             (0.1, 6, 1, 10), (0.05, 8, 5, 10), (0.1, 6, 10, 1)]]
GRIDS = {"catboost": CATBOOST_GRID, "lightgbm": LGBM_GRID, "xgboost": XGB_GRID}

_CACHE = {}


def _clear_if_new(key):
    if _CACHE.get("_train") != key:
        _CACHE.clear()
        _CACHE["_train"] = key


# ---------------------------------------------------------------- base models (raw margins, optional offsets)
def fit_base(base, task, seed, cfg, Xf, yf, Xe, ye, off_f=None, off_e=None):
    clf = task == "clf"
    if base == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor, Pool
        m = (CatBoostClassifier if clf else CatBoostRegressor)(
            iterations=ES_ROUNDS, verbose=0, random_seed=seed, thread_count=1, allow_writing_files=False, **cfg)
        m.fit(Pool(Xf, yf, baseline=off_f), eval_set=Pool(Xe, ye, baseline=off_e), early_stopping_rounds=ES_PATIENCE)
        return m
    if base == "lightgbm":
        import lightgbm as lgb
        m = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(
            n_estimators=ES_ROUNDS, n_jobs=1, random_state=seed, verbose=-1, **cfg)
        m.fit(Xf, yf, init_score=off_f, eval_set=[(Xe, ye)], eval_init_score=None if off_e is None else [off_e],
              callbacks=[lgb.early_stopping(ES_PATIENCE, verbose=False)])
        return m
    import xgboost as xgb
    m = (xgb.XGBClassifier if clf else xgb.XGBRegressor)(
        n_estimators=ES_ROUNDS, early_stopping_rounds=ES_PATIENCE, tree_method="hist", n_jobs=1, random_state=seed,
        eval_metric="logloss" if clf else "rmse", **({} if off_f is None else {"base_score": 0.5 if clf else 0.0}), **cfg)
    m.fit(Xf, yf, base_margin=off_f, eval_set=[(Xe, ye)], base_margin_eval_set=None if off_e is None else [off_e],
          verbose=False)
    return m


def raw_base(base, m, X):
    """Raw output WITHOUT any training offset: log-odds (clf) or prediction (reg)."""
    if base == "catboost":
        return np.asarray(m.predict(X, prediction_type="RawFormulaVal"), float).ravel()
    if base == "lightgbm":
        return np.asarray(m.predict(X, raw_score=True), float).ravel()
    import xgboost as xgb
    # Use only the early-stopped trees, as XGBClassifier/XGBRegressor.predict does. Before 2026-12-16 this used every
    # tree, including the ES_PATIENCE rounds after the best one (bug found after Wave 0; see docs/round10_results.md).
    best = getattr(m, "best_iteration", None)
    rng = (0, int(best) + 1) if best is not None else (0, 0)
    return np.asarray(m.get_booster().predict(xgb.DMatrix(X), output_margin=True, iteration_range=rng), float).ravel()


def cross_fit(base, X, y, task, seed, cfg, offset=None, n_folds=N_FOLDS):
    key = ("oof", base, fingerprint(X, y, extra=f"{task}|{seed}|{sorted(cfg.items())}"),
           None if offset is None else fingerprint(offset), n_folds)
    if key in _CACHE:
        return _CACHE[key]
    kf = (StratifiedKFold if task == "clf" else KFold)(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.empty(len(y))
    for tr, te in kf.split(X, y):
        o = None if offset is None else offset[tr]
        Xf, Xe, yf, ye, of, oe = _inner(X[tr], y[tr], o, task, seed)
        m = fit_base(base, task, seed, cfg, Xf, yf, Xe, ye, of, oe)
        oof[te] = raw_base(base, m, X[te])
    _CACHE[key] = oof
    return oof


def _inner(X, y, off, task, seed):
    if off is None:
        Xf, Xe, yf, ye = inner_split(X, y, task, seed)
        return Xf, Xe, yf, ye, None, None
    idx = np.arange(len(y))
    jf, je, _, _ = inner_split(idx, y, task, seed)
    return X[jf], X[je], y[jf], y[je], off[jf], off[je]


# ---------------------------------------------------------------- ARD kernels for the ablation
class ARDKernelGP:
    """ARD squared-exponential or Matern-1/2 kernel in rank space, hyperparameters by sklearn's type-II ML on a
    subsample of the standardised response (same role as InfiniteForestGP.fit_hyper)."""

    def __init__(self, kind="rbf", m_fit=1000, seed=0):
        self.kind, self.m_fit, self.seed = kind, m_fit, seed

    def fit_hyper(self, U, t, dv):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
        d = U.shape[1]
        base = RBF(np.full(d, 0.5), (1e-3, 1e3)) if self.kind == "rbf" else Matern(np.full(d, 0.5), (1e-3, 1e3), nu=0.5)
        k = ConstantKernel(1.0, (1e-3, 1e2)) * base + WhiteKernel(0.5, (1e-6, 10))
        idx = np.random.default_rng(self.seed).choice(len(t), min(self.m_fit, len(t)), replace=False)
        g = GaussianProcessRegressor(k, normalize_y=False, random_state=self.seed, n_restarts_optimizer=0)
        g.fit(U[idx], t[idx])
        self.k_ = g.kernel_.k1  # drop the white-noise term
        self.d = d
        return self

    def kernel(self, U, V):
        return self.k_(U, V)

    select_ratio = InfiniteForestGP.select_ratio

    def hyper(self):
        return {"kernel": str(self.k_), "lam": getattr(self, "lam_", None)}


# ---------------------------------------------------------------- direction 2: LOO-tuned geometry
def loo_geometry(gp, U, z, dv, seed, m=1000, scales=(0.5, 1.0, 2.0)):
    """Re-tune (alpha scale c, s2_r, lam) of the forest kernel by the closed-form LOO risk of the residual z on
    one half of a subsample; accept only if the held-out half's LOO risk also improves over the ML-II values."""
    rng = np.random.default_rng(seed + 104729)
    j = rng.choice(len(z), min(2 * m, len(z)), replace=False)
    A_, B_ = j[: len(j) // 2], j[len(j) // 2:]
    alpha, s2, _ = gp.unpack(gp.th_)
    R, d = gp.R_, gp.d
    binom = np.array([comb(d, r) for r in range(R + 1)], float)

    def risk(E, s2v, lam, idx_dv, zz):
        K = np.tensordot(s2v / binom, E, 1)
        try:
            L = cho_factor(K + np.diag(lam * idx_dv), lower=True)
        except np.linalg.LinAlgError:
            return np.inf
        e, _ = loo_residuals(L, zz)
        return float(np.mean(e ** 2 / idx_dv))

    base_B = risk(_esp(U[B_], U[B_], alpha, R), s2, gp.lam_, dv[B_], z[B_])
    best = (np.inf, None)
    for c in scales:
        EA = _esp(U[A_], U[A_], c * alpha, R)
        f = lambda th: risk(EA, np.exp(th[:R + 1]), np.exp(th[-1]), dv[A_], z[A_])
        th0 = np.r_[np.log(np.maximum(s2, 1e-8)), np.log(gp.lam_)]
        res = minimize(f, th0, method="L-BFGS-B", bounds=[(-14, 5)] * (R + 1) + [(np.log(2 ** -6), np.log(2 ** 10))],
                       options={"maxiter": 40})
        if res.fun < best[0]:
            best = (res.fun, (c, np.exp(res.x[:R + 1]), float(np.exp(res.x[-1]))))
    c, s2n, lamn = best[1]
    new_B = risk(_esp(U[B_], U[B_], c * alpha, R), s2n, lamn, dv[B_], z[B_])
    info = {"loo_geom_scale": c, "loo_geom_lam": lamn, "riskB_ml2": base_B, "riskB_loo": new_B,
            "accepted": bool(new_B < base_B)}
    if new_B < base_B:
        th = gp.th_.copy()
        th[:d] = np.log(np.minimum(c * alpha, 1e6))
        th[d:d + R + 1] = np.log(np.maximum(s2n, 1e-300))
        gp.th_ = th
        gp.lam_ = lamn
    return info


# ---------------------------------------------------------------- direction 5: Laplace mode for classification
def laplace_correction(Kf, b, y, max_iter=30, tol=1e-8):
    """Mode of p(f | y) with prior f ~ N(0, Kf) and likelihood Bernoulli(sigmoid(b + f)) at the training rows
    (Rasmussen & Williams 2006, Algorithm 3.1, with step halving on the Newton direction in a = Kf^-1 f).
    Returns (f, a, zs, ds): the mode, a = y - p(mode) (so the predictive mean is k_f(x)^T a), and the IRLS
    linearisation at the mode: working response zs = f + (y - p) / W and its variances ds = 1 / W."""
    y = np.asarray(y, float)
    n = len(y)
    a = np.zeros(n)
    f = np.zeros(n)

    def objective(a_, f_):
        m = b + f_
        return float(np.sum(y * m - np.logaddexp(0, m)) - 0.5 * a_ @ f_)

    obj = objective(a, f)
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-(b + f)))
        W = np.clip(p * (1 - p), 1e-10, None)
        sW = np.sqrt(W)
        L = cho_factor(np.eye(n) + sW[:, None] * Kf * sW[None, :], lower=True)
        g = W * f + (y - p)
        a_new = g - sW * cho_solve(L, sW * (Kf @ g))
        step, accepted = 1.0, False
        for _h in range(12):
            a_t = a + step * (a_new - a)
            f_t = Kf @ a_t
            o_t = objective(a_t, f_t)
            if o_t >= obj - 1e-12:
                accepted = True
                break
            step /= 2
        if not accepted:
            break
        done = o_t - obj < tol * (1 + abs(obj))
        a, f, obj = a_t, f_t, o_t
        if done:
            break
    p = 1 / (1 + np.exp(-(b + f)))
    W = np.clip(p * (1 - p), 1e-3, None)
    return f, y - p, f + (y - p) / W, 1 / W


def laplace_log_evidence(Kf, b, y):
    """Laplace approximation of log p(y | X) (Rasmussen & Williams 2006, eq. 3.32) at the mode found by
    laplace_correction: -1/2 a^T f + sum log p(y | b + f) - sum log diag(L), L = chol(I + W^1/2 Kf W^1/2)."""
    y = np.asarray(y, float)
    f, a, _, _ = laplace_correction(Kf, b, y)
    m = b + f
    p = 1 / (1 + np.exp(-m))
    sW = np.sqrt(np.clip(p * (1 - p), 1e-10, None))
    L = np.linalg.cholesky(np.eye(len(y)) + sW[:, None] * Kf * sW[None, :])
    return float(-0.5 * a @ f + np.sum(y * m - np.logaddexp(0, m)) - np.sum(np.log(np.diag(L))))


# ---------------------------------------------------------------- direction 1: Nystrom smoother
class NystromSmoother:
    """Same interface as core.ResidualSmoother for A = Q Q^T + diag(dvar), K ~ Q Q^T (Nystrom with m landmarks).
    A^-1 z and diag(A^-1) by the Woodbury identity in O(n m^2) (Williams & Seeger 2001)."""

    def __init__(self, Q, lam, dv):
        self.Q = Q
        self.dvar = lam * np.asarray(dv, float)
        Di = 1.0 / self.dvar
        M = np.eye(Q.shape[1]) + (Q.T * Di) @ Q
        self.Mc = cho_factor(M, lower=True)
        QD = Q * Di[:, None]
        self.diag_inv = Di - np.einsum("ij,ij->i", QD, cho_solve(self.Mc, QD.T).T)

    def fit(self, z):
        Di = 1.0 / self.dvar
        self.a = Di * z - Di * (self.Q @ cho_solve(self.Mc, self.Q.T @ (Di * z)))
        mu_loo = z - self.a / self.diag_inv
        self.gamma, self.dgate = loo_gate(z, mu_loo, self.dvar)
        self.loo_gain = float(1 - np.sum((z - self.gamma * mu_loo) ** 2 / self.dvar) / np.sum(z ** 2 / self.dvar))
        return self

    def release(self):
        return self


def nystrom_factor(gp, U, m, seed):
    """Landmarks Z (random rows), Q with K_UU ~ Q Q^T, and P mapping k(x, Z) to the feature space: phi(x) = k(x,Z) P."""
    rng = np.random.default_rng(seed + 31337)
    Z = U[rng.choice(len(U), min(m, len(U)), replace=False)]
    w, V = np.linalg.eigh(gp.kernel(Z, Z))
    keep = w > 1e-10 * w.max()
    P = V[:, keep] / np.sqrt(w[keep])
    return Z, gp.kernel(U, Z) @ P, P


def mean_offdiag_corr(gp, U, seed, m=500):
    """Mean off-diagonal entry of the kernel normalised to unit diagonal, on a random subsample."""
    rng = np.random.default_rng(seed + 271)
    j = rng.choice(len(U), min(m, len(U)), replace=False)
    K = gp.kernel(U[j], U[j])
    dg = np.sqrt(np.diag(K))
    C = K / dg[:, None] / dg[None, :]
    n = len(j)
    return float((C.sum() - np.trace(C)) / (n * (n - 1)))


def gp_columns(base, X, y, task, seed, k):
    """Columns the GP sees. All of them unless k is set and d > k; then the k most important features of the base
    model (configuration 0, fitted on the inner split of the training rows only), in their original order. The forest
    kernel and its type-II ML cost O(d n^2) time, so round 11 caps d at 64 (docs/round11_plan.md, 2026-12-16 08:20)."""
    d = X.shape[1]
    if k is None or d <= k:
        return np.arange(d)
    Xf, Xe, yf, ye = inner_split(X, y, task, seed)
    m = fit_base(base, task, seed, GRIDS[base][0], Xf, yf, Xe, ye)
    imp = np.asarray(m.get_feature_importance() if base == "catboost" else m.feature_importances_, float)
    return np.sort(np.argsort(-imp, kind="stable")[:k])


# ---------------------------------------------------------------- the estimator
class GRAFTX(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None, base="catboost", kernel="forest", residuals="own", m_fit=1000,
                 geometry="ml2", backfit=0, laplace=False, mode="graft", approx="exact", nystrom_m=2000,
                 nystrom_threshold=0.5, n_folds=N_FOLDS, laplace_scales=None, gamma_max=1.0, gp_max_features=None):
        self.task, self.seed, self.cfg, self.base, self.kernel = task, seed, cfg, base, kernel
        self.residuals, self.m_fit, self.geometry, self.backfit, self.laplace, self.mode = (
            residuals, m_fit, geometry, backfit, laplace, mode)
        self.approx, self.nystrom_m, self.nystrom_threshold = approx, nystrom_m, nystrom_threshold
        self.n_folds, self.laplace_scales, self.gamma_max = n_folds, laplace_scales, gamma_max
        self.gp_max_features = gp_max_features

    # ---------------------------------------------------------------- setup: once per training set and variant
    def _setup(self, X, y):
        _clear_if_new(fingerprint(X, y, extra=f"{self.task}|{self.seed}"))
        key = ("setup", self.base, self.kernel, self.m_fit, self.geometry, self.mode, self.approx, self.nystrom_m,
               self.nystrom_threshold, self.n_folds, self.gp_max_features)
        if key in _CACHE:
            return _CACHE[key], True
        t0 = time.perf_counter()
        rm = RankMap().fit(X)
        cols = gp_columns(self.base, X, y, self.task, self.seed, self.gp_max_features)
        U = rm.transform(X)[:, cols]
        t = 2.0 * np.asarray(y, float) - 1.0 if self.task == "clf" else np.asarray(y, float)
        t = (t - t.mean()) / (t.std() or 1.0)
        if self.kernel == "forest":
            gp = InfiniteForestGP(R=8, m_fit=self.m_fit, maxiter=60, seed=self.seed).fit_hyper(U, t, np.ones(len(t)))
        else:
            gp = ARDKernelGP(self.kernel, m_fit=self.m_fit, seed=self.seed).fit_hyper(U, t, np.ones(len(t)))
        oof0 = cross_fit(self.base, X, y, self.task, self.seed, GRIDS[self.base][0], n_folds=self.n_folds)
        z0, d0 = working_response(y, oof0, self.task)
        scale = float(np.sqrt(np.mean(z0 ** 2 / d0))) or 1.0
        d0 = d0 / np.mean(d0)
        gp.select_ratio(U, z0 / scale, d0)
        geo = loo_geometry(gp, U, z0 / scale, d0, self.seed) if self.geometry == "loo" else None
        S = dict(rm=rm, cols=cols, U=U, gp=gp, scale=scale, geo=geo, sm={}, nys=None)
        if self.approx == "auto" and len(U) > self.nystrom_m and mean_offdiag_corr(gp, U, self.seed) >= self.nystrom_threshold:
            S["nys"] = nystrom_factor(gp, U, self.nystrom_m, self.seed)  # (Z, Q, P)
        else:
            S["K"] = gp.kernel(U, U)
        if self.mode in ("stack", "stack3"):
            # GP regression of the standardised response itself (the round-8 ROF-GP), closed-form LOO predictions
            L = cho_factor(S["K"] + gp.tau2_ml_ * np.eye(len(t)), lower=True)
            e, a = loo_residuals(L, t)
            S["stack_alpha"], S["stack_loo"] = a, t - e
        S["time"] = time.perf_counter() - t0
        _CACHE[key] = S
        return S, False

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y)
        S, cached = self._setup(X, y)
        self.setup_time_s_, self.setup_cached_ = S["time"], cached
        self.S_ = S
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        self.model_ = fit_base(self.base, self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        cfg_res = GRIDS[self.base][0] if self.residuals == "ref" else self.cfg
        oof = cross_fit(self.base, X, y, self.task, self.seed, cfg_res, n_folds=self.n_folds)
        self.info_ = {"nystrom": S["nys"] is not None}
        if S["geo"] is not None:
            self.info_.update(S["geo"])
        if self.mode == "stack":
            return self._fit_stack(y, oof)
        self._fit_correction(y, oof, S, cache_ok=not self.backfit)
        if self.mode == "stack3":
            return self._fit_stack(y, oof, extra=self._mu_loo)
        if self.backfit:
            self._backfit(X, y, S)
        return self

    def _smoother(self, S, dv, key):
        if key is not None and key in S["sm"]:
            return S["sm"][key]
        lam = S["gp"].lam_
        sm = NystromSmoother(S["nys"][1], lam, dv) if S["nys"] is not None else ResidualSmoother(S["K"], lam, dv)
        if key is not None:
            S["sm"][key] = sm
        return sm

    def _fit_correction(self, y, margin, S, cache_ok=True):
        sc = S["scale"]
        if self.task == "clf" and self.laplace:
            return self._fit_laplace(y, margin, S)
        z, dv = working_response(y, margin, self.task)
        dv = dv / np.mean(dv)
        # one factorisation serves every configuration when the noise variances do not depend on it
        key = "reg" if self.task == "reg" else ("ref" if self.residuals == "ref" and cache_ok else None)
        sm = self._smoother(S, dv, key).fit(z / sc)
        self.gamma_, self.loo_gain_ = sm.gamma, sm.loo_gain
        if self.gamma_max != 1.0:  # round 10, direction S: gate allowed above 1 (same LOO risk, wider interval)
            zz, mu = z / sc, z / sc - sm.a / sm.diag_inv
            a_, b_ = float(np.sum(zz * mu / sm.dvar)), float(np.sum(mu * mu / sm.dvar))
            self.gamma_ = float(np.clip(a_ / b_, 0.0, self.gamma_max)) if b_ > 0 else 0.0
            self.loo_gain_ = float(1 - np.sum((zz - self.gamma_ * mu) ** 2 / sm.dvar) / np.sum(zz ** 2 / sm.dvar))
        self._set_coef(S, sc * sm.a)
        self._raw_coef = self.coef_
        self.coef_ = self.gamma_ * self._raw_coef
        self._mu_loo = sc * (z / sc - sm.a / sm.diag_inv)
        self._loo_risk = float(np.sum((z / sc - self.gamma_ * (z / sc - sm.a / sm.diag_inv)) ** 2 / sm.dvar))
        if key is None:
            sm.release()

    def _set_coef(self, S, c):
        """c are weights on the training rows; with Nystrom they are mapped to weights on the landmarks."""
        self.coef_ = c if S["nys"] is None else S["nys"][2] @ (S["nys"][1].T @ c)

    def _fit_laplace(self, y, margin, S):
        """Direction 5. The GRAFT model z/sc = h + e, h ~ GP(0, K), e ~ N(0, lam * d / mean d) with d = 1/w the IRLS
        variances, has the same posterior mean as f = margin correction ~ GP(0, (mean d / lam) K) with the exact
        Bernoulli variances 1/w. Direction 5 keeps that prior and replaces the single IRLS step by the Laplace mode."""
        if S["nys"] is not None:
            raise ValueError("laplace with Nystrom is not part of the plan")
        _, d_b = working_response(y, margin, "clf")
        c = float(np.mean(d_b)) / S["gp"].lam_
        if self.laplace_scales:
            ev = {s_: laplace_log_evidence(s_ * c * S["K"], margin, y) for s_ in self.laplace_scales}
            s_best = max(ev, key=ev.get)
            self.info_["laplace_scale"] = float(s_best)
            c *= s_best
        Kf = c * S["K"]
        f, a_mode, zs, ds = laplace_correction(Kf, margin, y)
        sm = ResidualSmoother(Kf, 1.0, ds).fit(zs)  # LOO gate on the linearisation at the mode
        self.gamma_, self.loo_gain_ = sm.gamma, sm.loo_gain
        self.coef_ = self.gamma_ * c * sm.a  # sm.a = (Kf + diag(1/W))^-1 zs = y - p at the mode
        self.info_["laplace_f_rms"] = float(np.sqrt(np.mean(f ** 2)))
        self.info_["laplace_a_err"] = float(np.max(np.abs(sm.a - a_mode)))
        self._loo_risk = None
        sm.release()

    def _backfit(self, X, y, S):
        """Direction 3, one honest backfitting round: refit the base model with gamma * (leave-one-out GP correction)
        as a fixed offset, take its cross-fitted residuals (offset excluded), refit the GP and gate; keep the round
        only if its LOO risk on the training rows is lower than the first round's."""
        self.info_["backfit_used"] = False
        if self.gamma_ == 0.0:
            return
        first = (self._loo_risk, self.coef_, self.gamma_, self.loo_gain_, self.model_)
        off = self.gamma_ * self._mu_loo
        Xf, Xe, yf, ye, of, oe = _inner(X, y, off, self.task, self.seed)
        self.model_ = fit_base(self.base, self.task, self.seed, self.cfg, Xf, yf, Xe, ye, of, oe)
        oof2 = cross_fit(self.base, X, y, self.task, self.seed, self.cfg, offset=off)
        self._fit_correction(y, oof2, S, cache_ok=False)
        if self._loo_risk < first[0]:
            self.info_["backfit_used"] = True
            self.info_["backfit_risk_ratio"] = self._loo_risk / first[0]
        else:
            self._loo_risk, self.coef_, self.gamma_, self.loo_gain_, self.model_ = first

    def _fit_stack(self, y, oof, extra=None):
        """Stacking baseline (Breiman 1996): y ~ beta0 + beta1 b + beta2 s, b = out-of-fold base output, s = the
        leave-one-out GP prediction of the standardised response; least squares (reg) or logistic likelihood (clf)."""
        s = self.S_["stack_loo"]
        yf = np.asarray(y, float)
        F = np.c_[np.ones(len(s)), oof, s] if extra is None else np.c_[np.ones(len(s)), oof, s, extra]
        if self.task == "reg":
            beta = np.linalg.lstsq(F, yf, rcond=None)[0]
        else:
            def nll(bt):
                m = F @ bt
                return float(np.sum(np.logaddexp(0, m) - yf * m))
            beta = minimize(nll, np.r_[0.0, 1.0, np.zeros(F.shape[1] - 2)], method="L-BFGS-B").x
        self.stack_beta_ = beta
        self.gamma_, self.loo_gain_ = float(beta[2]), float("nan")
        return self

    # ---------------------------------------------------------------- prediction
    def _krow(self, X):
        V = self.S_["rm"].transform(X)[:, self.S_["cols"]]
        ref = self.S_["U"] if self.S_["nys"] is None else self.S_["nys"][0]
        return self.S_["gp"].kernel(V, ref)

    def margin(self, X):
        X = np.asarray(X, float)
        b = raw_base(self.base, self.model_, X)
        if self.mode in ("stack", "stack3"):
            bt, kr = self.stack_beta_, self._krow(X)
            out = bt[0] + bt[1] * b + bt[2] * (kr @ self.S_["stack_alpha"])
            if self.mode == "stack3":
                out = out + bt[3] * (kr @ self._raw_coef)
            return out
        if self.gamma_ == 0.0:
            return b
        return b + self._krow(X) @ self.coef_

    def predict(self, X):
        f = self.margin(X)
        return (f > 0).astype(int) if self.task == "clf" else f

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.margin(X)))
        return np.c_[1 - p, p]

    def extra_info(self):
        out = {"gamma": float(self.gamma_), "loo_gain": float(self.loo_gain_), "lam": float(self.S_["gp"].lam_)}
        for k, v in self.info_.items():
            out[k] = float(v) if isinstance(v, (np.floating, float, np.integer)) and not isinstance(v, bool) else v
        if self.mode in ("stack", "stack3"):
            out["stack_beta"] = [float(v) for v in self.stack_beta_]
        return out
