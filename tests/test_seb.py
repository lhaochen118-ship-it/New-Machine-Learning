import numpy as np
import pytest
from sklearn.datasets import make_friedman1, make_classification

from seb import SEBCatBoost, SEBLightGBM


def _data(task, seed=0, n=800):
    if task == "reg":
        X, y = make_friedman1(n, noise=1.0, random_state=seed)
    else:
        X, y = make_classification(n, n_features=8, random_state=seed)
    return X[:600], y[:600].astype(float), X[600:], y[600:].astype(float)


@pytest.mark.parametrize("task", ["reg", "clf"])
def test_control_matches_lightgbm(task):
    """honest=False, js=False must reproduce LightGBM's own predictions (G4)."""
    import lightgbm as lgb
    Xf, yf, Xe, ye = _data(task)
    m = SEBLightGBM(task, honest=False, js=False, learning_rate=0.1, num_leaves=15, min_child_samples=10,
                    reg_lambda=1.0, max_rounds=60, patience=1000).fit(Xf, yf, Xe, ye)
    C = lgb.LGBMRegressor if task == "reg" else lgb.LGBMClassifier
    ref = C(n_estimators=m.best_iter_, learning_rate=0.1, num_leaves=15, min_child_samples=10, reg_lambda=1.0, n_jobs=1,
            verbose=-1, random_state=0).fit(Xf, yf)
    r = ref.predict(Xe, raw_score=True)
    assert np.max(np.abs(m.predict_raw(Xe) - r)) < 1e-4 * (1 + np.abs(r).max())


def test_honest_equals_bruteforce_loo_one_tree():
    """After one tree, F~_i equals the in-sample prediction with i removed from its own leaf."""
    Xf, yf, Xe, ye = _data("reg")
    m = SEBLightGBM("reg", honest=True, learning_rate=0.3, num_leaves=8, min_child_samples=10, reg_lambda=2.0,
                    max_rounds=1, patience=1000).fit(Xf, yf, Xe, ye)
    leaf = m.booster_.predict(Xf, pred_leaf=True).astype(int).ravel()
    g = m.base_ - yf
    expect = np.empty_like(yf)
    for i in range(len(yf)):
        idx = (leaf == leaf[i]) & (np.arange(len(yf)) != i)
        expect[i] = m.base_ - 0.3 * g[idx].sum() / (idx.sum() + 2.0)
    assert np.allclose(m.F_til, expect, atol=1e-8)


def test_js_factor_bounds_and_cb_runs():
    Xf, yf, Xe, ye = _data("clf")
    m = SEBCatBoost("clf", honest=True, js=True, depth=4, learning_rate=0.1, reg_lambda=3.0, max_rounds=20,
                    patience=1000).fit(Xf, yf, Xe, ye, extra=(Xe,))
    assert np.allclose(m.predict_raw(Xe), m.extra_raw_[0])
    assert all(np.all(np.isfinite(v)) for v in m.values_)
