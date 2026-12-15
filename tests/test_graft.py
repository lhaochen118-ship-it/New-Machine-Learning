"""Unit tests for round 9 (GRAFT, OQB, SCD). Run: python -m pytest tests/test_graft.py -q"""
import numpy as np
import pytest
from scipy.optimize import approx_fprime

from graft.core import InfiniteForestGP, ResidualSmoother, loo_gate, loo_residuals, sure_gate, working_response
from rofgp.core import RankMap


def _toy(n=120, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=n)
    return X, y


def test_working_response_regression_and_logistic():
    y = np.array([0.0, 1.0, 1.0])
    m = np.array([0.0, 2.0, -1.0])
    z, d = working_response(y, m, "reg")
    assert np.allclose(z, y - m) and np.allclose(d, 1)
    z, d = working_response(y, m, "clf")
    p = 1 / (1 + np.exp(-m))
    w = p * (1 - p)
    assert np.allclose(z, (y - p) / w) and np.allclose(d, 1 / w)


def test_nll_gradient_matches_finite_differences():
    X, y = _toy()
    U = RankMap().fit(X).transform(X)
    gp = InfiniteForestGP(R=3, seed=0)
    gp.d, gp.R_ = 3, 3
    th = np.concatenate([np.log([2.0, 1.0, 0.5]), np.log([0.1, 1.0, 0.5, 0.2]), [np.log(0.1)]])
    dv = np.ones(len(y))
    f, g = gp._nll(th, U, y, dv)
    g_num = approx_fprime(th, lambda t: gp._nll(t, U, y, dv)[0], 1e-6)
    assert np.allclose(g, g_num, rtol=1e-4, atol=1e-4)


def test_loo_closed_form_matches_brute_force():
    X, y = _toy(n=60)
    U = RankMap().fit(X).transform(X)
    gp = InfiniteForestGP(R=3, seed=0)
    gp.d, gp.R_ = 3, 3
    gp.th_ = np.concatenate([np.log([2.0, 1.0, 0.5]), np.log([0.1, 1.0, 0.5, 0.2]), [np.log(0.1)]])
    K = gp.kernel(U, U)
    dv = np.linspace(0.5, 2.0, len(y))
    from scipy.linalg import cho_factor
    e, _ = loo_residuals(cho_factor(K + np.diag(0.3 * dv), lower=True), y)
    for i in [0, 7, 33]:
        m = np.arange(len(y)) != i
        A = K[np.ix_(m, m)] + np.diag(0.3 * dv[m])
        mu = K[i, m] @ np.linalg.solve(A, y[m])
        assert np.isclose(e[i], y[i] - mu)


def test_loo_gate_never_worse_than_zero_and_clipped():
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    dv = rng.uniform(0.5, 2, 200)
    for mu in [0.5 * z + 0.1 * rng.normal(size=200), -z, 3 * z, rng.normal(size=200)]:
        g, delta = loo_gate(z, mu, dv)
        assert 0.0 <= g <= 1.0
        assert delta <= 1e-12  # R(gamma*) - R(0) <= 0  (Proposition 5)
        r = lambda gg: np.sum((z - gg * mu) ** 2 / dv)
        grid = np.linspace(0, 1, 201)
        assert r(g) <= min(r(gg) for gg in grid) + 1e-9


def test_sure_gate_zero_for_pure_noise_identity_smoother():
    z = np.random.default_rng(2).normal(size=500)
    g, _ = sure_gate(z, z, np.ones(500), trS=500.0)  # S = I: SURE says never use it
    assert g < 0.1  # unbiased risk estimate: gamma* = (|z|^2 - n)/|z|^2 ~ 0 up to sampling noise


def test_residual_smoother_gamma_zero_on_noise():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 3))
    U = RankMap().fit(X).transform(X)
    gp = InfiniteForestGP(R=3, seed=0)
    gp.d, gp.R_ = 3, 3
    gp.th_ = np.concatenate([np.log([5.0, 5.0, 5.0]), np.log([0.0 + 1e-6, 1.0, 1.0, 1.0]), [0.0]])
    K = gp.kernel(U, U)
    sm = ResidualSmoother(K, 0.25, np.ones(300)).fit(rng.normal(size=300))
    assert sm.gamma < 0.5 and sm.loo_gain >= -1e-12


def test_graft_gamma_zero_reproduces_catboost():
    pytest.importorskip("catboost")
    from benchmark.plugins._common import CATBOOST_GRID, fit_catboost, inner_split
    from graft.model import GRAFTModel
    X, y = _toy(n=400)
    m = GRAFTModel(task="reg", seed=0, cfg=CATBOOST_GRID[2], gate="zero").fit(X, y)
    Xf, Xe, yf, ye = inner_split(X, y, "reg", 0)
    cb, _, _ = fit_catboost("reg", 0, CATBOOST_GRID[2], Xf, yf, Xe, ye)
    assert np.allclose(m.predict(X), cb.predict(X), atol=1e-12)


def test_oqb_density_concentrates_where_function_varies():
    from benchmark.plugins.oqb_plugin import oqb_borders

    class Step:  # raw output with a sharp change at x = 0 in feature 0, flat in feature 1
        def predict(self, X, prediction_type=None):
            return np.tanh(20 * X[:, 0])

    rng = np.random.default_rng(4)
    X = rng.normal(size=(3000, 2))
    b = oqb_borders(Step(), X)
    near = np.mean(np.abs(b[0]) < 0.25)
    assert near > 2 * np.mean(np.abs(b[1]) < 0.25)


def test_scd_recovers_single_index_direction():
    from benchmark.plugins.scd_plugin import stein_directions
    rng = np.random.default_rng(5)
    X = rng.normal(size=(4000, 4))
    beta = np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2)
    y = X @ beta + 0.1 * rng.normal(size=4000)
    v = stein_directions(X, y, "reg")["V"][:, 0]
    assert abs(v @ beta) > 0.95


def test_oqb_with_no_custom_feature_reproduces_catboost():
    """Regression test for the Wave 0 bug: a borders file must not change features OQB leaves alone."""
    pytest.importorskip("catboost")
    from benchmark.plugins._common import CATBOOST_GRID, fit_catboost, inner_split
    from benchmark.plugins.oqb_plugin import OQBModel
    rng = np.random.default_rng(6)
    X = rng.integers(0, 40, size=(1500, 4)).astype(float)  # <= 255 distinct values: OQB keeps the defaults
    y = (X[:, 0] + X[:, 1] * X[:, 2] / 40 + rng.normal(0, 3, 1500) > 30).astype(int)
    m = OQBModel(task="clf", seed=0, cfg=CATBOOST_GRID[0]).fit(X, y)
    assert m.n_custom_ == 0
    Xf, Xe, yf, ye = inner_split(X, y, "clf", 0)
    cb, _, _ = fit_catboost("clf", 0, CATBOOST_GRID[0], Xf, yf, Xe, ye)
    assert np.allclose(m.predict_proba(X), cb.predict_proba(X))
