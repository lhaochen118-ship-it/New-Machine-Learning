"""Shared machinery for the five MCX upgrades (docs/mcx_upgrade_plan.md).

All of it uses only the training rows handed to fit(): the inner 15% early-stopping split (same as the CatBoost
baseline) and the remaining 85% "fit rows". The benchmark validation split only picks one of the 8 configurations.

Reference cross-fit (cached per dataset and seed, independent of the configuration being tried): the fit rows are
cut into 3 folds (stratified for classification); CatBoost with the default-like configuration
(lr 0.1, depth 6, l2 3) is fitted on two folds, and ICE curves of every feature are read on up to 300 rows of the
held-out fold, on a grid of 20 quantiles (2.5%..97.5%) of that feature on the fit rows, from the raw output.

Fix shared by every variant: CatBoost 1.2.10 silently sets model_shrink_rate = 0.01 whenever monotone_constraints has a
non-zero entry (checked with get_all_params). That shrinkage alone raised the inner loss of the free model by 10.9% on
houses and 4.4% on diamonds (seed 0), so every constrained fit here passes model_shrink_rate = 0.
"""
import time

import numpy as np
from scipy.stats import spearmanr, t as tdist
from sklearn.model_selection import KFold, StratifiedKFold

from benchmark.plugins._common import CATBOOST_GRID, fingerprint, fit_catboost, raw

N_FOLDS, N_ICE_ROWS, GRID_Q = 3, 300, np.linspace(0.025, 0.975, 20)
REF_CFG = CATBOOST_GRID[0]
RHO_MIN, RANGE_MIN, LOSS_TOL, MAX_CAND = 0.9, 0.01, 0.002, 6
P_TREND, P_VIOL = 0.01, 0.05
_CACHE = {}


def crossfit_ice(task, seed, Xf, yf, Xe, ye, tag=""):
    """Cached reference cross-fit. Returns dict(grids, ice=[fold][j] -> (len(grid), rows), scale=[fold], time)."""
    key = fingerprint(Xf, yf, extra=f"{task}|{seed}|{tag}")
    if key in _CACHE:
        return _CACHE[key], True
    t0 = time.perf_counter()
    p = Xf.shape[1]
    grids = [np.unique(np.quantile(Xf[:, j], GRID_Q)) for j in range(p)]
    cv = (StratifiedKFold if task == "clf" else KFold)(N_FOLDS, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    ice, scale = [], []
    for a, b in cv.split(Xf, yf):
        m, _, _ = fit_catboost(task, seed, REF_CFG, Xf[a], yf[a], Xe, ye)
        Xh = Xf[b][rng.permutation(len(b))[:N_ICE_ROWS]]
        scale.append(raw(m, Xh).std() + 1e-12)
        per = []
        for j in range(p):
            g = grids[j]
            Z = np.repeat(Xh[None], len(g), 0)
            Z[:, :, j] = g[:, None]
            per.append(raw(m, Z.reshape(-1, p)).reshape(len(g), len(Xh)))
        ice.append(per)
    out = dict(grids=grids, ice=ice, scale=np.array(scale), time=time.perf_counter() - t0)
    _CACHE[key] = out
    return out, False


def _pd(ref, f, j, lo=0, hi=None):
    return ref["ice"][f][j][lo:hi].mean(1)


def rule_a(ref, j, lo=0, hi=None):
    """MCX rule (a) on grid points lo..hi-1: Spearman >= 0.9 (or <= -0.9) in every fold with one sign and the PD
    moves by >= 1% of the sd of the raw output. Returns (sign, strength) with sign 0 if it fails."""
    g = ref["grids"][j][lo:hi]
    if len(g) < 3:
        return 0, 0.0
    rhos, rngs = [], []
    for f in range(N_FOLDS):
        pd_ = _pd(ref, f, j, lo, hi)
        if pd_.max() - pd_.min() < RANGE_MIN * ref["scale"][f]:
            return 0, 0.0
        rhos.append(spearmanr(g, pd_).statistic)
        rngs.append((pd_.max() - pd_.min()) / ref["scale"][f])
    rhos = np.nan_to_num(np.array(rhos))
    if np.all(rhos >= RHO_MIN):
        return 1, float(rhos.mean() + 1e-3 * np.mean(rngs))
    if np.all(rhos <= -RHO_MIN):
        return -1, float(-rhos.mean() + 1e-3 * np.mean(rngs))
    return 0, 0.0


def _p_less(d):
    """One-sided p-value of H0: E[d] >= 0 against E[d] < 0 (t test over rows)."""
    m, s, n = d.mean(), d.std(ddof=1), len(d)
    if s == 0:
        return 0.0 if m < 0 else 1.0
    return float(tdist.cdf(m / (s / np.sqrt(n)), n - 1))


def ice_test(ref, j):
    """Direction 4: monotonicity test with p-values on pooled cross-fitted ICE curves (rows = sampling units).
    Trend: H0 'no increase in direction s' rejected at P_TREND (one-sided t test of s*(ICE(last)-ICE(first))).
    Violations: for every grid segment k, H0 's*E[ICE(g_k+1)-ICE(g_k)] >= 0'; Holm over segments, the feature is
    kept only if no segment is rejected at P_VIOL. Returns (sign, strength, p_trend, p_viol)."""
    if len(ref["grids"][j]) < 3:
        return 0, 0.0, 1.0, 0.0
    C = np.hstack([ref["ice"][f][j] for f in range(N_FOLDS)])  # (G, rows)
    tot = C[-1] - C[0]
    s = 1 if tot.mean() >= 0 else -1
    p_trend = _p_less(-s * tot)
    D = s * np.diff(C, axis=0)  # (G-1, rows), should be >= 0
    ps = np.sort([_p_less(D[k]) for k in range(len(D))])
    p_viol = float(min(1.0, ps[0] * len(ps)))  # smallest Holm-adjusted p-value (= Bonferroni for the minimum)
    ok = p_trend < P_TREND and p_viol >= P_VIOL
    return (s if ok else 0), float(-np.log10(max(p_trend, 1e-300))), p_trend, p_viol


def shape_of(ref, j):
    """Direction 3: the shape kept for feature j. Order of preference: monotone on the whole grid (rule a);
    one peak / one valley (rule a on both sides of a mode, modes of the 3 folds within 2 grid points);
    monotone on the longest sub-range of >= 8 grid points (rule a on that range).
    Returns None or dict(kind='mono'|'peak'|'valley', sign, lo, hi or mode, strength)."""
    g = ref["grids"][j]
    G = len(g)
    s, st = rule_a(ref, j)
    if s:
        return dict(kind="mono", sign=s, lo=g[0], hi=g[-1], strength=st)
    if G < 8:
        return None
    best = None
    for kind, sgn in (("peak", 1), ("valley", -1)):
        modes = []
        for f in range(N_FOLDS):
            pd_ = _pd(ref, f, j)
            modes.append(int(np.argmax(sgn * pd_)))
        m = int(np.median(modes))
        if max(modes) - min(modes) > 2 or m < 3 or m > G - 4:
            continue
        s1, a1 = rule_a(ref, j, 0, m + 1)
        s2, a2 = rule_a(ref, j, m, G)
        if s1 == sgn and s2 == -sgn:
            cand = dict(kind=kind, sign=sgn, lo=g[0], mode=g[m], hi=g[-1], strength=min(a1, a2) - 0.05)
            if best is None or cand["strength"] > best["strength"]:
                best = cand
    if best:
        return best
    for L in range(G - 1, 7, -1):  # longest sub-range first
        for a in range(0, G - L + 1):
            s, st = rule_a(ref, j, a, a + L)
            if s:
                return dict(kind="mono", sign=s, lo=g[a], hi=g[a + L - 1], strength=st - 0.1 * (1 - L / G))
    return None


def transform(X, specs):
    """Apply shape specs: {j: spec}. A constrained feature x is replaced by clip pieces (constrained) plus the free
    tails min(x, lo) and max(x, hi), so the model is exactly monotone / unimodal in x on [lo, hi] and free outside.
    Unconstrained columns are kept. Returns (X_new, monotone_constraints list)."""
    cols, cons = [], []
    for j in range(X.shape[1]):
        x = X[:, j]
        sp = specs.get(j)
        if sp is None:
            cols.append(x); cons.append(0)
        elif sp["kind"] == "mono":
            cols += [np.clip(x, sp["lo"], sp["hi"]), np.minimum(x, sp["lo"]), np.maximum(x, sp["hi"])]
            cons += [sp["sign"], 0, 0]
        else:
            cols += [np.clip(x, sp["lo"], sp["mode"]), np.clip(x, sp["mode"], sp["hi"]),
                     np.minimum(x, sp["lo"]), np.maximum(x, sp["hi"])]
            cons += [sp["sign"], -sp["sign"], 0, 0]
    return np.column_stack(cols), cons


def greedy(task, seed, cfg, Xf, yf, Xe, ye, order, fit_with):
    """Direction 1: add constraints one at a time (strongest first, at most MAX_CAND tried). A constraint is kept
    only if the inner loss with it is at most LOSS_TOL above both the current loss and the unconstrained loss.
    fit_with(S) -> (model, loss, rounds) for the set S of accepted candidates."""
    m0, l0, r0 = fit_with([])
    best = (m0, l0, r0, [])
    tried = []
    for c in order[:MAX_CAND]:
        S = best[3] + [c]
        m, l, r = fit_with(S)
        tried.append((c, float(l)))
        if l <= best[1] * (1 + LOSS_TOL) and l <= l0 * (1 + LOSS_TOL):
            best = (m, l, r, S)
    return best, l0, tried
