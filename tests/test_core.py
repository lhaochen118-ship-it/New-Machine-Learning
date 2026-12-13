"""Unit tests for the mathematical modules in cck.core."""
import numpy as np
import pytest

from cck import core


def _random_setup(n=60, d=4, n_bins=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    q = core.RankQuantizer(n_bins).fit(X)
    Z = q.transform(X)
    g = rng.uniform(0.0, 2.0, size=q.n_cuts_)
    return rng, X, q, Z, g


# ---------------------------------------------------------------- quantizer
def test_rank_coordinates_range_and_bins():
    _, X, q, Z, _ = _random_setup()
    assert np.all(q.bins_ == 5)
    assert Z.min() > 0.0 and Z.max() < 5.0


def test_rank_coordinates_invariant_to_monotone_transforms():
    _, X, q, Z, _ = _random_setup()
    T = np.column_stack([np.exp(X[:, 0]), X[:, 1] ** 3, 5 * X[:, 2] - 7, np.arctan(X[:, 3])])
    Z2 = core.RankQuantizer(5).fit(T).transform(T)
    np.testing.assert_allclose(Z, Z2)


def test_constant_and_binary_features():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(30), rng.integers(0, 2, 30), rng.normal(size=30)])
    q = core.RankQuantizer(8).fit(X)
    assert list(q.bins_) == [0, 1, 8]
    assert q.n_cuts_ == 9


# ------------------------------------------------- crossing features, metric
def test_crossing_features_are_nonnegative_and_sum_to_rank_gap():
    rng, X, q, Z, _ = _random_setup()
    i, j = rng.integers(0, 60, 200), rng.integers(0, 60, 200)
    A = core.crossing_features(Z[i], Z[j], q.bins_)
    assert A.min() >= 0.0 and A.max() <= 1.0 + 1e-12
    per_feature = A.reshape(200, 4, 5).sum(axis=2)
    np.testing.assert_allclose(per_feature, np.abs(Z[i] - Z[j]), atol=1e-12)


def test_cut_distance_equals_weighted_crossing_sum():
    """D_g(x, x') = sum_c g_c a_c(x, x') = || u(x) - u(x') ||_1."""
    rng, X, q, Z, g = _random_setup()
    i, j = rng.integers(0, 60, 200), rng.integers(0, 60, 200)
    A = core.crossing_features(Z[i], Z[j], q.bins_)
    U = core.warp(Z, g, q.bins_)
    np.testing.assert_allclose(A @ g, np.abs(U[i] - U[j]).sum(axis=1), atol=1e-10)


def test_cut_distance_is_a_pseudo_metric():
    _, X, q, Z, g = _random_setup()
    U = core.warp(Z, g, q.bins_)
    D = core.cut_distance(U, U)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0.0)
    assert np.all(D[:, :, None] <= D[:, None, :] + D[None, :, :] + 1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_kernel_is_positive_semidefinite(seed):
    _, X, q, Z, g = _random_setup(n=80, seed=seed)
    g[::3] = 0.0  # zero weights are allowed
    U = core.warp(Z, g, q.bins_)
    D = core.cut_distance(U, U)
    for ell in (0.1, 1.0, 10.0):
        w = np.linalg.eigvalsh(core.kernel_matrix(D, ell))
        assert w.min() > -1e-9


# ------------------------------------------------------- increment regression
def _normal_equations(Z, Y, bins, I, J):
    A = core.crossing_features(Z[I], Z[J], bins)
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    t = 0.5 * np.sum((Y[I] - Y[J]) ** 2, axis=1)
    return A1.T @ A1 / I.size, A1.T @ t / I.size


def test_nnls_solution_satisfies_kkt_conditions():
    rng, X, q, Z, _ = _random_setup(n=300, d=4, n_bins=4)
    Y = (np.sin(2 * X[:, 0]) + (X[:, 1] > 0.3) + 0.1 * rng.normal(size=300))[:, None]
    I, J = core.near_pairs(Z, 10)
    g, nu = core.fit_cut_measure(Z, Y, q.bins_, I, J, ridge=0.0)
    theta = np.append(g, nu)
    G, h = _normal_equations(Z, Y, q.bins_, I, J)
    grad = G @ theta - h
    scale = np.abs(h).max()
    assert theta.min() >= 0.0
    assert np.all(grad >= -1e-8 * scale)  # dual feasibility
    assert np.all(np.abs(grad[theta > 0]) <= 1e-8 * scale)  # complementary slackness


def test_irrelevant_feature_gets_negligible_weight():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(1500, 3))
    y = 3.0 * (X[:, 0] > 0.5) + np.sin(6 * X[:, 1]) + 0.1 * rng.normal(size=1500)
    q = core.RankQuantizer(6).fit(X)
    Z = q.transform(X)
    g, info = core.learn_cut_measure(Z, y[:, None], q.bins_)
    mass = g.reshape(3, 6).sum(axis=1)
    assert info["learned"]
    assert mass[2] < 0.05 * min(mass[0], mass[1])


def test_step_function_mass_concentrates_at_the_threshold():
    rng = np.random.default_rng(2)
    X = rng.uniform(size=(2000, 2))
    y = 2.0 * (X[:, 0] > 0.8125) + 0.05 * rng.normal(size=2000)  # jump inside rank cell 6 of 8
    q = core.RankQuantizer(8).fit(X)
    g, _ = core.learn_cut_measure(q.transform(X), y[:, None], q.bins_)
    g0 = g[:8]
    assert np.argmax(g0) == 6
    assert g0[6] > 0.8 * g0.sum()


def test_learning_is_equivariant_to_label_scale():
    rng, X, q, Z, _ = _random_setup(n=200, d=3, n_bins=4)
    Y = (X[:, 0] ** 2 + X[:, 1] + 0.1 * rng.normal(size=200))[:, None]
    g1, _ = core.learn_cut_measure(Z, Y, q.bins_)
    g2, _ = core.learn_cut_measure(Z, 3.0 * Y + 5.0, q.bins_)
    np.testing.assert_allclose(g2, 9.0 * g1, rtol=1e-6, atol=1e-9)


def test_pure_noise_does_not_crash():
    rng, X, q, Z, _ = _random_setup(n=100)
    g, info = core.learn_cut_measure(Z, np.zeros((100, 1)), q.bins_)
    assert np.isfinite(g).all() and not info["learned"]


# ------------------------------------------------------------------- kriging
def _brute_force_loo(D, Y, ell, nugget):
    n = D.shape[0]
    res = np.empty_like(Y)
    for i in range(n):
        keep = np.arange(n) != i
        mu, alpha = core.kriging_fit(D[np.ix_(keep, keep)], Y[keep], ell, nugget)
        res[i] = Y[i] - core.kriging_predict(D[i : i + 1, keep], ell, mu, alpha)[0]
    return float(np.mean(res**2))


def test_closed_form_loo_matches_brute_force():
    rng, X, q, Z, g = _random_setup(n=40)
    U = core.warp(Z, g, q.bins_)
    D = core.cut_distance(U, U)
    Y = rng.normal(size=(40, 2)) + X[:, :2]
    for ell, nugget in [(0.5, 0.01), (3.0, 0.3), (20.0, 1.0)]:
        table = core.kriging_loo_table(D, Y, [ell], [nugget])
        assert table[(ell, nugget)] == pytest.approx(_brute_force_loo(D, Y, ell, nugget), rel=1e-8)


def test_kriging_reproduces_constants_and_interpolates():
    rng, X, q, Z, g = _random_setup(n=50)
    U = core.warp(Z, g, q.bins_)
    D = core.cut_distance(U, U)
    Unew = core.warp(q.transform(rng.normal(size=(7, 4))), g, q.bins_)
    Dx = core.cut_distance(Unew, U)
    mu, alpha = core.kriging_fit(D, np.full((50, 1), 4.2), 1.0, 0.1)
    np.testing.assert_allclose(core.kriging_predict(Dx, 1.0, mu, alpha), 4.2, atol=1e-10)  # unbiasedness
    Y = rng.normal(size=(50, 1))
    mu, alpha = core.kriging_fit(D, Y, 1.0, 1e-10)
    np.testing.assert_allclose(core.kriging_predict(D, 1.0, mu, alpha), Y, atol=1e-6)  # exact interpolation


def test_kriging_is_blup_weights_sum_to_one():
    """Ordinary kriging weights w(x) solve the constrained problem with 1^T w = 1."""
    rng, X, q, Z, g = _random_setup(n=30)
    U = core.warp(Z, g, q.bins_)
    D = core.cut_distance(U, U)
    Dx = core.cut_distance(U[:1] + 0.3, U)
    ell, nugget = 2.0, 0.2
    # the predictor is linear in Y: recover the weight vector by feeding unit vectors
    W = np.empty(30)
    for i in range(30):
        e = np.zeros((30, 1))
        e[i] = 1.0
        mu, alpha = core.kriging_fit(D, e, ell, nugget)
        W[i] = core.kriging_predict(Dx, ell, mu, alpha)[0, 0]
    assert W.sum() == pytest.approx(1.0, abs=1e-10)
    # optimality: the kriging variance is not larger than that of perturbed unbiased weights
    C = core.kernel_matrix(D, ell) + nugget * np.eye(30)
    k = core.kernel_matrix(Dx, ell)[0]
    var = lambda w: w @ C @ w - 2 * w @ k
    for _ in range(20):
        delta = rng.normal(size=30)
        delta -= delta.mean()
        assert var(W) <= var(W + 0.1 * delta) + 1e-12


def test_additive_limit_of_long_range_kriging():
    """As ell grows (nugget * ell fixed) the mixed second difference of the
    predictor vanishes at rate 1 / ell: the limit is an additive model."""
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(80, 2))
    Y = (np.sin(4 * X[:, 0]) * np.cos(3 * X[:, 1]))[:, None]
    grid = np.array([[a, b] for a in (0.2, 0.7) for b in (0.3, 0.8)])
    D, Dx = core.cut_distance(X, X), core.cut_distance(grid, X)
    mixed = []
    for ell in (1.0, 1e3, 1e4, 1e5):
        mu, alpha = core.kriging_fit(D, Y, ell, 0.05 / ell)
        f = core.kriging_predict(Dx, ell, mu, alpha)[:, 0]
        mixed.append(abs(f[3] - f[2] - f[1] + f[0]))
    assert mixed[0] > 0.1  # a genuine interaction is fitted at short range
    assert mixed[2] / mixed[1] == pytest.approx(0.1, rel=0.2)
    assert mixed[3] / mixed[2] == pytest.approx(0.1, rel=0.2)
