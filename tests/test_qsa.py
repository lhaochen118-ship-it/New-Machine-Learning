"""Unit tests for the round-2 module qsa/ (gate G0.1 of docs/qsa_experiment_plan.md)."""
import numpy as np
import pytest
from scipy.optimize import approx_fprime

from csak.kernels import STUMP_SCALE, hinge_kernel, linear_kernel, stump_kernel
from qsa.features import QuantileSobolevMap, hinge_features, random_pair_features, stump_features
from qsa.laplace import _BinaryLaplaceCSAK
from qsa.models import QSGroupAdditiveClassifier, QSGroupAdditiveRegressor
from qsa.pairs import QSPairScreenClassifier, QSPairScreenRegressor
from qsa.solvers import fista, loss_grad

U = np.linspace(0.0, 1.0, 41)


# ---------------------------------------------------------------- Proposition Q1
@pytest.mark.parametrize("M", [16, 64, 256])
def test_stump_quadrature_error_is_order_1_over_M(M):
    F = stump_features(U, M)
    err = np.max(np.abs(F @ F.T - STUMP_SCALE * stump_kernel(U, U)))
    assert err <= 3.0 / M


@pytest.mark.parametrize("M", [16, 64, 256])
def test_hinge_quadrature_error_is_order_1_over_M2(M):
    F = hinge_features(U, M)
    err = np.max(np.abs(F @ F.T - hinge_kernel(U, U)))
    assert err <= 8.0 / M**2


def test_feature_map_columns_and_groups():
    fm = QuantileSobolevMap(8).fit(3)
    Phi = fm.transform(np.random.default_rng(0).random((5, 3)))
    assert Phi.shape == (5, 3 * (8 + 8 + 1))
    assert len(fm.groups_) == Phi.shape[1] and fm.groups_.max() + 1 == 9


def test_random_pair_features_unbiased():
    """Mean of z(u) z(v) over random (s, t, components) equals the product of the
    per-coordinate component-averaged kernels a(u_j, v_j) a(u_k, v_k)."""
    rng = np.random.default_rng(0)
    R = 400_000
    u = np.array([[0.2, 0.7]])
    v = np.array([[0.6, 0.1]])
    pairs = np.zeros((R, 2), int)
    pairs[:, 1] = 1
    s, t = rng.random(R), rng.random(R)
    comps = rng.integers(0, 3, (R, 2))
    zu = random_pair_features(u, pairs, s, t, comps)[0]
    zv = random_pair_features(v, pairs, s, t, comps)[0]
    a = lambda x, y: (STUMP_SCALE * stump_kernel([x], [y]) + hinge_kernel([x], [y])
                      + linear_kernel([x], [y]))[0, 0]
    target = a(0.2, 0.6) * a(0.7, 0.1)
    est = np.mean(zu * zv)
    se = np.std(zu * zv) / np.sqrt(R)
    assert abs(est - target) < 5 * se


# ---------------------------------------------------------------- Proposition Q2 (solver)
def _problem(seed=0, n=80, p=12, K=1):
    rng = np.random.default_rng(seed)
    Phi = rng.normal(size=(n, p))
    Y = Phi[:, :3] @ rng.normal(size=(3, K)) + 0.3 * rng.normal(size=(n, K))
    groups = np.repeat(np.arange(4), 3)
    return Phi, Y, groups


def test_fista_ridge_matches_closed_form():
    Phi, Y, groups = _problem()
    lam = 0.3
    B, b, _ = fista("squared", Phi, Y, groups, lam, alpha=0.0, max_iter=20000, tol=1e-14)
    Pc, Yc = Phi - Phi.mean(0), Y - Y.mean(0)
    n = len(Y)
    B_star = np.linalg.solve(Pc.T @ Pc / n + lam * np.eye(Phi.shape[1]), Pc.T @ Yc / n)
    assert np.allclose(B, B_star, atol=1e-6)


@pytest.mark.parametrize("kind", ["squared", "logistic"])
def test_fista_group_kkt_conditions(kind):
    Phi, Y, groups = _problem(1)
    if kind == "logistic":
        Y = (Y > 0).astype(float)
    lam, alpha = 0.05, 0.9
    B, b, _ = fista(kind, Phi, Y, groups, lam, alpha, max_iter=20000, tol=1e-15)
    _, G = loss_grad(kind, Phi @ B + b, Y)
    grad = Phi.T @ G + lam * (1 - alpha) * B
    assert abs(G.sum()) < 1e-5  # intercept stationarity
    for g in range(groups.max() + 1):
        idx = groups == g
        thr = lam * alpha * np.sqrt(idx.sum())
        nb = np.linalg.norm(B[idx])
        if nb == 0:
            assert np.linalg.norm(grad[idx]) <= thr * (1 + 1e-4)
        else:
            assert np.allclose(grad[idx] + thr * B[idx] / nb, 0, atol=1e-5)


# ---------------------------------------------------------------- D2 Laplace gradient
@pytest.mark.parametrize("order", [1, 2, None])
def test_laplace_gradient_matches_finite_differences(order):
    rng = np.random.default_rng(3)
    n, d = 30, 3
    Uin = rng.random((n, d))
    t = (Uin[:, 0] + 0.3 * rng.normal(size=n) > 0.5).astype(float)
    m = _BinaryLaplaceCSAK(max_order=order)
    from csak.kernels import bin_edges, n_parts
    m.d_, m.edges_ = d, bin_edges(m.n_bins)
    m.P_ = n_parts(m.components, m.n_bins)
    m._parts_cache, m.order_ = None, order
    p = np.concatenate([rng.normal(-1.5, 0.5, d * m.P_), [np.log(2.0)]])

    def f(q):
        m._f0 = np.zeros(n)
        return m._neg_logZ(q, Uin, t)[0]

    m._f0 = np.zeros(n)
    _, g = m._neg_logZ(p, Uin, t)
    g_fd = approx_fprime(p, f, 1e-6)
    assert np.max(np.abs(g - g_fd)) < 1e-4 * max(1.0, np.max(np.abs(g_fd)))


# ---------------------------------------------------------------- estimators
def _data(seed=0, n=240):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 5))
    y = 3 * np.sin(3 * X[:, 0] * X[:, 1]) + X[:, 2] ** 2 + 0.1 * rng.normal(size=n)
    return X, y


def test_pair_screen_finds_true_interaction_and_beats_additive():
    X, y = _data()
    add = QSGroupAdditiveRegressor(M=8, n_lambdas=8, random_state=0).fit(X[:180], y[:180])
    pr = QSPairScreenRegressor(M=8, n_lambdas=8, max_pairs=4, random_state=0).fit(X[:180], y[:180])
    assert tuple(pr.pairs_[0]) == (0, 1)
    rmse = lambda m: np.sqrt(np.mean((m.predict(X[180:]) - y[180:]) ** 2))
    assert rmse(pr) < rmse(add)


def test_pair_screen_with_no_pairs_equals_additive():
    X, y = _data(1, 150)
    a = QSGroupAdditiveRegressor(M=6, n_lambdas=6, random_state=0).fit(X, y)
    b = QSPairScreenRegressor(M=6, n_lambdas=6, max_pairs=0, random_state=0).fit(X, y)
    assert np.allclose(a.predict(X), b.predict(X), atol=1e-8)


@pytest.mark.parametrize("cls", [QSGroupAdditiveClassifier, QSPairScreenClassifier])
@pytest.mark.parametrize("K", [2, 3])
def test_classifier_api(cls, K):
    rng = np.random.default_rng(K)
    X = rng.normal(size=(150, 4))
    y = np.digitize(X[:, 0] + 0.5 * X[:, 1], np.quantile(X[:, 0], np.linspace(0, 1, K + 1)[1:-1]))
    m = cls(M=6, n_lambdas=6, random_state=0).fit(X, np.array(list("abc"))[y])
    P = m.predict_proba(X)
    assert P.shape == (150, K) and np.allclose(P.sum(1), 1)
    assert set(m.predict(X)) <= set(m.classes_)
    assert np.mean(m.predict(X) == np.array(list("abc"))[y]) > 0.7
