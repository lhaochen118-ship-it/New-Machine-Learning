"""Round 3e: the same post-hoc split smoothing for other tree models.

Each fitted model is flattened into node arrays (feature, threshold, left, right, leaf value). Every
split is replaced by P(go left) = Phi((t - x_j) / sigma_j), with sigma_j = tau * s_j as in rounds
3c and 3d. Probability mass is pushed down all trees at once (vectorised frontier). Branches whose
path weight falls below `tol` are dropped; the dropped mass is reported, and the result is
renormalised by the mass that reached leaves. sigma = 0 gives the original model exactly.

Supported: sklearn DecisionTree / RandomForest / ExtraTrees (classifier and regressor),
sklearn HistGradientBoosting (numeric features, no missing values), XGBoost (hist trees).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr


class Flat:
    def __init__(self, feat, thr, left, right, val, roots, strict, agg, kind):
        self.feat, self.thr, self.left, self.right = feat, thr, left, right
        self.val, self.roots, self.strict, self.agg, self.kind = val, roots, strict, agg, kind
        self.offset = 0.0
        self.f32 = False


def _concat(trees, strict, agg, kind):
    F, Th, L, R, V, roots = [], [], [], [], [], []
    off = 0
    for feat, thr, left, right, val in trees:
        m = len(feat)
        F.append(feat)
        Th.append(thr)
        L.append(np.where(left >= 0, left + off, -1))
        R.append(np.where(right >= 0, right + off, -1))
        V.append(val)
        roots.append(off)
        off += m
    return Flat(np.concatenate(F).astype(np.int64), np.concatenate(Th).astype(float), np.concatenate(L),
                np.concatenate(R), np.vstack(V).astype(float), np.asarray(roots), strict, agg, kind)


def flatten_sklearn_trees(model):
    """DecisionTree, RandomForest or ExtraTrees. Output: mean over trees of the leaf value
    (class fractions for classifiers, the mean target for regressors)."""
    ests = getattr(model, "estimators_", [model])
    trees = []
    for e in ests:
        t = e.tree_
        v = t.value[:, 0, :] if t.value.shape[1] == 1 else t.value[:, :, 0]
        if hasattr(e, "classes_"):
            v = v / v.sum(1, keepdims=True)  # class fractions (sklearn >= 1.4 already stores them)
        trees.append((np.where(t.children_left >= 0, t.feature, -1), t.threshold, t.children_left,
                      t.children_right, v))
    F = _concat(trees, strict=False, agg="mean", kind="proba" if hasattr(model, "classes_") else "reg")
    F.f32 = True  # sklearn trees compare float32 inputs with float64 thresholds
    return F


def flatten_histgb(model):
    """sklearn HistGradientBoosting* (numeric only). Output: raw score (n, K); the baseline is
    recovered as an offset against the model's own raw prediction."""
    trees = []
    K = len(model._predictors[0])
    for it in model._predictors:
        for k, p in enumerate(it):
            nd = p.nodes
            if "is_categorical" in nd.dtype.names and nd["is_categorical"].any():
                raise ValueError("categorical splits are not supported")
            val = np.zeros((len(nd), K))
            val[:, k] = nd["value"]
            leaf = nd["is_leaf"].astype(bool)
            trees.append((np.where(leaf, -1, nd["feature_idx"].astype(np.int64)), nd["num_threshold"],
                          np.where(leaf, -1, nd["left"].astype(np.int64)),
                          np.where(leaf, -1, nd["right"].astype(np.int64)), val))
    return _concat(trees, strict=False, agg="sum", kind="raw")


def flatten_xgb(model):
    """XGBoost sklearn model, trees up to best_iteration, read exactly from the JSON model.
    Split: go left if x < t (XGBoost compares in float32)."""
    import json
    bst = model.get_booster()
    d = json.loads(bst.save_raw("json"))
    gb = d["learner"]["gradient_booster"]["model"]
    info = gb["tree_info"]
    K = max(info) + 1
    n_it = (model.best_iteration + 1) if getattr(model, "best_iteration", None) is not None else None
    trees = []
    for tid, tr in enumerate(gb["trees"]):
        if n_it is not None and tid >= n_it * K:
            break
        left = np.asarray(tr["left_children"], np.int64)
        right = np.asarray(tr["right_children"], np.int64)
        cond = np.asarray(tr["split_conditions"], np.float32).astype(float)
        leaf = left < 0
        val = np.zeros((len(left), K))
        val[:, info[tid]] = np.where(leaf, cond, 0.0)
        trees.append((np.where(leaf, -1, np.asarray(tr["split_indices"], np.int64)), cond, left, right, val))
    F = _concat(trees, strict=True, agg="sum", kind="raw")
    F.f32 = True
    return F


class BudgetExceeded(Exception):
    pass


def _push(F, Xc, sigma, tol, max_frontier, budget):
    m, T, K = len(Xc), len(F.roots), F.val.shape[1]
    s = np.repeat(np.arange(m), T)
    v = np.tile(F.roots, m)
    w = np.ones(len(s))
    oc, mc = np.zeros((m, K)), np.zeros(m)
    work = 0
    while len(s):
        work += len(s)
        if work > budget[0]:
            raise BudgetExceeded
        leaf = F.feat[v] < 0
        if leaf.any():
            sl, vl, wl = s[leaf], v[leaf], w[leaf]
            mc += np.bincount(sl, weights=wl, minlength=m)
            for k in range(K):
                oc[:, k] += np.bincount(sl, weights=wl * F.val[vl, k], minlength=m)
            s, v, w = s[~leaf], v[~leaf], w[~leaf]
            if not len(s):
                break
        j = F.feat[v]
        x, t, sg = Xc[s, j], F.thr[v], sigma[j]
        hard = (x < t) if F.strict else (x <= t)
        pl = np.where(sg > 0, ndtr((t - x) / np.where(sg > 0, sg, 1.0)), hard)
        s = np.concatenate([s, s])
        v = np.concatenate([F.left[v], F.right[v]])
        w = np.concatenate([w * pl, w * (1 - pl)])
        keep = w > tol
        s, v, w = s[keep], v[keep], w[keep]
        if len(s) > max_frontier:
            raise MemoryError
    budget[0] -= work
    return oc, mc


def soft_predict(F, X, sigma, tol=1e-6, max_frontier=3_000_000, work_budget=4e8):
    """Smoothed model output (n, K): probabilities ('proba'), targets ('reg') or raw scores ('raw').
    Returns (out, dropped), where dropped is the largest per-sample mass lost to the tol cut.
    Raises BudgetExceeded if more than work_budget (sample, node) visits would be needed."""
    X = np.asarray(X, float)
    if np.isnan(X).any():
        raise ValueError("missing values are not supported")
    if F.f32:
        X = X.astype(np.float32).astype(float)
    sigma = np.asarray(sigma, float)
    n, T, K = len(X), len(F.roots), F.val.shape[1]
    out = np.zeros((n, K))
    mass = np.zeros(n)
    budget = [work_budget]
    c = max(1, min(n, 200_000 // T))
    a = 0
    while a < n:
        try:
            oc, mc = _push(F, X[a:a + c], sigma, tol, max_frontier, budget)
        except MemoryError:
            if c == 1:
                raise BudgetExceeded
            c = max(1, c // 4)
            continue
        out[a:a + len(mc)] = oc / mc[:, None] * T  # renormalise by the mass that reached leaves
        mass[a:a + len(mc)] = mc / T
        a += len(mc)
    if F.agg == "mean":
        out /= T
    return out + F.offset, float(1 - mass.min())


def fit_offset(F, model, X):
    """For boosted models, set F.offset so that sigma = 0 reproduces the model's raw score."""
    ref = model_raw(model, X)
    hard, _ = soft_predict(F, X, np.zeros(X.shape[1]))
    d = ref - hard
    F.offset = d.mean(0)
    return float(np.abs(d - F.offset).max())


def model_raw(model, X):
    import xgboost as xgb
    if isinstance(model, (xgb.XGBClassifier, xgb.XGBRegressor)):
        r = model.predict(X, output_margin=True)
    else:  # HistGB
        r = model._raw_predict(X)
    r = np.asarray(r, float)
    return r[:, None] if r.ndim == 1 else r


def flatten(model):
    import xgboost as xgb
    if isinstance(model, (xgb.XGBClassifier, xgb.XGBRegressor)):
        return flatten_xgb(model)
    if hasattr(model, "_predictors"):
        return flatten_histgb(model)
    return flatten_sklearn_trees(model)
