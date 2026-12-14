"""Post-hoc split smoothing of a fitted LightGBM model (round 3c, the 'fix' direction).

Every split 1[x_j <= t] of every tree is replaced by Phi((t - x_j) / (tau * s_j)), where s_j is
a robust scale of feature j on the training rows (IQR / 1.349, falling back to the std).
tau = 0 gives the original hard model exactly.  Missing values follow the tree's default side.
Motivation: the sampling spread of a fitted cut point shrinks like n^(-1/3) (cube-root
asymptotics), far slower than the Bayesian cut posterior used by E1, which shrinks roughly like
1/n; see docs/evt_root_cause.md."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def robust_scale(X, min_unique=11):
    """Per-feature smoothing scale; 0 (no smoothing) for features with fewer than min_unique
    distinct training values (binary, ordinal or one-hot columns)."""
    X = np.asarray(X, float)
    q75, q25 = np.nanpercentile(X, 75, axis=0), np.nanpercentile(X, 25, axis=0)
    s = (q75 - q25) / 1.349
    sd = np.nanstd(X, axis=0)
    s = np.where(s > 0, s, sd)
    s = np.where(s > 0, s, 1.0)
    nu = np.array([len(np.unique(c[np.isfinite(c)])) for c in X.T])
    return np.where(nu >= min_unique, s, 0.0)


def _tree_soft(node, X, w, out, sig, tol):
    if "leaf_value" in node:
        out += w * node["leaf_value"]
        return
    j, t = node["split_feature"], node["threshold"]
    if node.get("decision_type", "<=") != "<=":
        raise ValueError("only numerical '<=' splits are supported")
    x = X[:, j]
    nan = np.isnan(x)
    if sig[j] > 0:
        pl = ndtr((t - np.where(nan, 0.0, x)) / sig[j])
    else:
        pl = (x <= t).astype(float)
    if nan.any():
        pl = np.where(nan, 1.0 if node.get("default_left", True) else 0.0, pl)
    wl, wr = w * pl, w * (1.0 - pl)
    if wl.max(initial=0) > tol:
        _tree_soft(node["left_child"], X, wl, out, sig, tol)
    if wr.max(initial=0) > tol:
        _tree_soft(node["right_child"], X, wr, out, sig, tol)


def soft_raw_lgbm(model, X, sigma, tol=1e-12):
    """Raw score (n, K) of a fitted LGBM sklearn model with per-feature smoothing widths sigma."""
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model(num_iteration=booster.best_iteration or -1)
    K = dump.get("num_tree_per_iteration", 1)
    X = np.asarray(X, float)
    out = np.zeros((len(X), K))
    for i, tr in enumerate(dump["tree_info"]):
        col = np.zeros(len(X))
        _tree_soft(tr["tree_structure"], X, np.ones(len(X)), col, np.asarray(sigma, float), tol)
        out[:, i % K] += col
    return out


def raw_to_output(raw, task):
    if task == "reg":
        return raw[:, 0]
    if raw.shape[1] == 1:
        p = 1 / (1 + np.exp(-raw[:, 0]))
        return np.column_stack([1 - p, p])
    z = raw - raw.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
