import numpy as np
import pytest
from scipy.optimize import approx_fprime
from sklearn.base import clone
from sklearn.datasets import load_iris, make_friedman1

from csak import CSAKClassifier, CSAKRegressor, CopulaTransform
from csak.kernels import (bin_kernel, coord_gram_integral, hinge_kernel, linear_kernel,
                          stump_gram_integral, stump_kernel)

S = (np.arange(200_000) + 0.5) / 200_000  # fine midpoint grid on [0,1]
PTS = [(0.1, 0.8), (0.5, 0.5), (0.0, 1.0), (0.33, 0.34), (0.9, 0.2)]


def test_lemma1_stump_identity():
    phi = lambda u: (u > S) - (1 - S)
    for u, v in PTS:
        assert abs(stump_kernel([u], [v])[0, 0] - np.mean(phi(u) * phi(v))) < 1e-8


def test_lemma2_hinge_identity():
    psi = lambda u: np.maximum(u - S, 0) - (1 - S) * u + S * (1 - S) / 2
    for u, v in PTS:
        assert abs(hinge_kernel([u], [v])[0, 0] - 360 * np.mean(psi(u) * psi(v))) < 1e-7


@pytest.mark.parametrize("k", [stump_kernel, linear_kernel, hinge_kernel,
                               lambda u, v: bin_kernel(u, v, 0.25, 0.6)])
def test_zero_mean_in_each_argument(k):
    u = np.array([0.0, 0.13, 0.5, 0.77, 1.0])
    assert np.max(np.abs(k(u, S).mean(axis=1))) < 1e-8


def test_bins_partition_sum():
    u = np.random.default_rng(0).random(30)
    e = np.linspace(0, 1, 6)
    tot = sum(bin_kernel(u, u, e[b], e[b + 1]) for b in range(5))
    assert np.allclose(tot, stump_kernel(u, u), atol=1e-12)


def test_gram_integral_exact_vs_quadrature():
    u = np.random.default_rng(1).random(20)
    q = stump_kernel(u, S) @ stump_kernel(u, S).T / S.size
    assert np.allclose(stump_gram_integral(u, u), q, atol=1e-9)
    w = np.array([0.7, 0.2, 1.3])
    G = coord_gram_integral(u, w, ("stump", "linear", "hinge"), np.array([0.0, 1.0]), n_quad=4096)
    A = (0.7 * 6 * stump_kernel(u, S) + 0.2 * linear_kernel(u, S) + 1.3 * hinge_kernel(u, S))
    assert np.allclose(G, A @ A.T / S.size, atol=1e-5)


def test_kernel_psd():
    X, y = make_friedman1(80, random_state=0)
    for order in (None, 1, 2):
        m = CSAKRegressor(max_order=order, max_iter=5).fit(X, y)
        K = m._cross_kernel(m.U_train_, m.U_train_, m.weights_)
        assert np.linalg.eigvalsh(K).min() > -1e-8


@pytest.mark.parametrize("order,comps", [(None, ("stump", "linear", "hinge")), (2, ("stump",)), (1, ("hinge",))])
def test_gradient(order, comps):
    X, y = make_friedman1(60, random_state=2)
    m = CSAKRegressor(max_order=order, components=comps, max_iter=3).fit(X, y)
    Y = ((y - y.mean()) / y.std())[:, None]
    p = m.params_ + 0.1
    num = approx_fprime(p, lambda q: m._nlml(q, m.U_train_, Y)[0], 1e-6)
    assert np.max(np.abs(num - m._nlml(p, m.U_train_, Y)[1])) < 1e-3 * max(1, np.max(np.abs(num)))


@pytest.mark.parametrize("order", [None, 2, 1])
def test_theorem1_hoeffding_closed_form_matches_monte_carlo(order):
    X, y = make_friedman1(150, noise=0.5, random_state=3)
    m = CSAKRegressor(max_order=order, max_iter=40).fit(X, y)
    si = m.sobol_indices()
    rng = np.random.default_rng(0)
    N, d = 40_000, X.shape[1]
    A, B = rng.random((N, d)), rng.random((N, d))
    fA = m.decision_from_copula(A)[:, 0]
    # closed-form mean of f is sum(dual_coef) (every non-constant ANOVA term integrates to 0)
    assert abs(fA.mean() - m.dual_coef_.sum()) < 4 * fA.std() / np.sqrt(N)
    assert abs(fA.var() - si["variance"]) / si["variance"] < 0.05
    for j in (0, 3, 7):  # Jansen pick-freeze estimator of the total index
        ABj = A.copy(); ABj[:, j] = B[:, j]
        Tj = 0.5 * np.mean((fA - m.decision_from_copula(ABj)[:, 0]) ** 2) / fA.var()
        assert abs(Tj - si["total"][j]) < 0.02
    if order == 1:
        assert np.allclose(si["total"], si["first_order"])
    assert abs(si["first_order"].sum() - 1) < 1e-9 or si["first_order"].sum() < 1


def test_proposition3_monotone_invariance_step_mode():
    X, y = make_friedman1(120, random_state=4)
    Xt, _ = make_friedman1(50, random_state=5)
    g = lambda Z: np.column_stack([np.exp(8 * Z[:, 0]), Z[:, 1] ** 3, np.log(Z[:, 2] + 1e-3),
                                   *[np.sinh(4 * Z[:, j]) for j in range(3, Z.shape[1])]])
    a = CSAKRegressor(copula_mode="step", max_iter=30).fit(X, y).predict(Xt)
    b = CSAKRegressor(copula_mode="step", max_iter=30).fit(g(X), y).predict(g(Xt))
    assert np.allclose(a, b, atol=1e-8)


def test_copula_training_points_uniform_grid():
    x = np.random.default_rng(6).lognormal(size=(101, 1))
    u = np.sort(CopulaTransform().fit_transform(x)[:, 0])
    assert np.allclose(u, (np.arange(101) + 0.5) / 101)


def test_classifier_api():
    X, y = load_iris(return_X_y=True)
    m = clone(CSAKClassifier(max_iter=30)).fit(X, y)
    P = m.predict_proba(X)
    assert P.shape == (150, 3) and np.allclose(P.sum(1), 1)
    assert (m.predict(X) == y).mean() > 0.9
    assert m.temperature_ > 0


def test_irrelevant_features_get_tiny_total_index():
    X, y = make_friedman1(300, noise=1.0, random_state=7)
    T = CSAKRegressor(max_iter=60).fit(X, y).sobol_indices()["total"]
    assert T[:5].min() > 0.05 and T[5:].max() < 0.01


def test_auto_order_picks_max_evidence():
    from sklearn.datasets import make_friedman1
    X, y = make_friedman1(n_samples=120, n_features=5, random_state=0)
    m = CSAKRegressor(max_order="auto", max_iter=40).fit(X, y)
    assert set(m.order_lml_) == {1, 2, None}
    assert m.log_marginal_likelihood_ == max(m.order_lml_.values())
    assert m.order_ in (1, 2, None)
    assert np.isfinite(m.predict(X[:5])).all()
    s = m.sobol_indices()
    assert np.all(s["total"] >= -1e-9)
