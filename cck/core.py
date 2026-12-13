"""Numerical core of Cut-Cone Kriging (CCK).

Notation (see docs/REPORT.md for the derivations and proofs):

* ``z_j(x) in [0, B_j]`` is the rank coordinate of feature ``j`` (mid-rank
  empirical CDF times the number of bins ``B_j``).
* A *cut* is a pair ``c = (j, b)``, the unit cell ``[b, b + 1]`` of the rank
  axis of feature ``j``.  Its crossing length for a pair of points is
  ``a_c(x, x') = | [min z_j, max z_j]  intersect  [b, b + 1] |``.
* A cut measure is a non-negative vector ``g = (g_c)``.  It defines the cut
  distance ``D_g(x, x') = sum_c g_c a_c(x, x')``, which equals the l1
  distance between the warped coordinates ``u_j(x) = Gamma_j(z_j(x))`` with
  ``Gamma_j`` the piecewise-linear function of slope ``g_(j, b)`` on cell
  ``b``.
* The kernel is ``k(x, x') = exp(-D_g(x, x') / ell)``; prediction is ordinary
  kriging (best linear unbiased prediction with an unknown constant mean)
  with a nugget ``rho`` on the diagonal.

Only NumPy and SciPy are used.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import nnls
from scipy.spatial.distance import cdist

__all__ = [
    "RankQuantizer",
    "crossing_features",
    "warp",
    "cut_distance",
    "near_pairs",
    "random_pairs",
    "fit_cut_measure",
    "learn_cut_measure",
    "kernel_matrix",
    "kriging_fit",
    "kriging_predict",
    "kriging_loo_table",
    "kriging_holdout_table",
    "median_distance",
    "calibrate_loo",
    "DEFAULT_NUGGETS",
    "DEFAULT_ELL_COARSE",
]

DEFAULT_NUGGETS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0)
DEFAULT_ELL_COARSE = (0.125, 0.5, 2.0, 8.0, 32.0)
_TIE_BREAK = 1e-6


# --------------------------------------------------------------------------
# Rank coordinates
# --------------------------------------------------------------------------
class RankQuantizer:
    """Map each feature to its mid-rank coordinate ``z_j(x) in [0, B_j]``.

    ``B_j = min(n_bins, number of distinct training values - 1)``, so a
    constant feature gets ``B_j = 0`` (it is ignored) and a binary feature
    gets a single cut.  The map depends on the training sample only through
    the order of the values, hence it commutes with every strictly
    increasing transformation of a feature; a strictly decreasing
    transformation mirrors it (``z -> B_j - z``).
    """

    def __init__(self, n_bins: int = 8):
        if n_bins < 1:
            raise ValueError("n_bins must be at least 1")
        self.n_bins = int(n_bins)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.n_ = n
        self.sorted_ = [np.sort(X[:, j]) for j in range(d)]
        n_unique = np.array([np.unique(s).size for s in self.sorted_])
        self.bins_ = np.minimum(self.n_bins, np.maximum(n_unique - 1, 0)).astype(int)
        self.offsets_ = np.concatenate([[0], np.cumsum(self.bins_)])
        self.n_cuts_ = int(self.offsets_[-1])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Z = np.empty_like(X)
        for j, s in enumerate(self.sorted_):
            lo = np.searchsorted(s, X[:, j], side="left")
            hi = np.searchsorted(s, X[:, j], side="right")
            Z[:, j] = self.bins_[j] * (lo + hi) / (2.0 * self.n_)
        return Z


def crossing_features(Zi, Zj, bins):
    """Crossing lengths ``a_c`` for the pairs ``(Zi[r], Zj[r])``.

    Returns an array of shape ``(n_pairs, sum(bins))``.  Each row is
    non-negative and the entries of feature ``j`` sum to ``|z_j - z_j'|``.
    """
    lo = np.minimum(Zi, Zj)
    hi = np.maximum(Zi, Zj)
    cols = []
    for j, B in enumerate(bins):
        if B == 0:
            continue
        b = np.arange(B)[None, :]
        cols.append(np.clip(hi[:, j : j + 1] - b, 0.0, 1.0) - np.clip(lo[:, j : j + 1] - b, 0.0, 1.0))
    if not cols:
        return np.zeros((Zi.shape[0], 0))
    return np.hstack(cols)


def warp(Z, g, bins):
    """Warped coordinates ``u_j = Gamma_j(z_j)`` (monotone, piecewise linear)."""
    U = np.zeros_like(Z)
    off = 0
    for j, B in enumerate(bins):
        if B == 0:
            continue
        cum = np.concatenate([[0.0], np.cumsum(g[off : off + B])])
        U[:, j] = np.interp(Z[:, j], np.arange(B + 1), cum)
        off += B
    return U


def cut_distance(Ua, Ub):
    """Cut distance ``D_g`` = l1 distance between warped coordinates."""
    return cdist(Ua, Ub, metric="cityblock")


# --------------------------------------------------------------------------
# Pairs
# --------------------------------------------------------------------------
def near_pairs(U, n_neighbors, anchors=None, chunk=512):
    """Pairs ``(i, j)`` with ``j`` among the nearest neighbours of ``i`` in l1.

    Candidates at exactly the same distance are taken in index order.  The
    distances are first rounded to a relative precision of ``1e-9`` so that
    this choice does not depend on floating point noise; rank coordinates
    live on a grid, so exact ties are common.  With this rule the selected
    pairs, and hence the whole fit, are unchanged when a feature is replaced
    by a strictly monotone (increasing or decreasing) function of itself.
    """
    n = U.shape[0]
    k = min(int(n_neighbors), n - 1)
    if anchors is None:
        anchors = np.arange(n)
    scale = float(np.sum(U.max(axis=0) - U.min(axis=0)))  # upper bound on every distance
    quantum = 1e9 / scale if scale > 0.0 else 1.0
    I, J = [], []
    for start in range(0, anchors.size, chunk):
        a = anchors[start : start + chunk]
        D = np.rint(cdist(U[a], U, metric="cityblock") * quantum)
        D[np.arange(a.size), a] = np.inf
        nb = np.argsort(D, axis=1, kind="stable")[:, :k]
        I.append(np.repeat(a, k))
        J.append(nb.ravel())
    return np.concatenate(I), np.concatenate(J)


def random_pairs(n, n_neighbors, rng, anchors=None):
    """Uniformly random partners (used only in ablations)."""
    if anchors is None:
        anchors = np.arange(n)
    k = min(int(n_neighbors), n - 1)
    I = np.repeat(anchors, k)
    J = rng.integers(0, n - 1, size=I.size)
    J = J + (J >= I)  # never pair a point with itself
    return I, J


# --------------------------------------------------------------------------
# Increment regression (the learning step)
# --------------------------------------------------------------------------
def fit_cut_measure(Z, Y, bins, I, J, ridge=1e-8, chunk=20000):
    """Non-negative least squares fit of the variogram slope.

    Solves::

        min_{g >= 0, nu >= 0}  sum_pairs ( t - nu - sum_c g_c a_c )^2

    with ``t = 0.5 * ||y_i - y_j||^2`` and ``a_c`` the crossing lengths.
    Returns ``(g, nu)``.  The problem is convex; it is solved on the
    ``(p + 1) x (p + 1)`` normal equations with Lawson-Hanson NNLS.
    """
    p = int(np.sum(bins))
    G = np.zeros((p + 1, p + 1))
    h = np.zeros(p + 1)
    for start in range(0, I.size, chunk):
        i = I[start : start + chunk]
        j = J[start : start + chunk]
        A = crossing_features(Z[i], Z[j], bins)
        A1 = np.hstack([A, np.ones((A.shape[0], 1))])
        t = 0.5 * np.sum((Y[i] - Y[j]) ** 2, axis=1)
        G += A1.T @ A1
        h += A1.T @ t
    G /= I.size
    h /= I.size
    G[np.diag_indices_from(G)] += ridge * (np.trace(G) / (p + 1) + 1e-300)
    R = np.linalg.cholesky(G).T  # G = R^T R, so the problem is || R theta - R^-T h ||^2
    rhs = np.linalg.solve(R.T, h)
    theta, _ = nnls(R, rhs, maxiter=50 * (p + 1))
    return theta[:p], float(theta[p])


def learn_cut_measure(Z, Y, bins, n_neighbors=12, n_rounds=4, damping=True, pairs="near", rng=None, max_anchors=4000):
    """Damped fixed-point iteration for the cut measure.

    Round ``r`` draws the near pairs in the current cut metric, refits the
    non-negative variogram slope ``g_hat`` and sets ``g <- (g + g_hat) / 2``
    (``g <- g_hat`` in the first round, or in every round when
    ``damping=False``).  Returns ``(g, info)``.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    n = Z.shape[0]
    p = int(np.sum(bins))
    g = np.concatenate([np.full(B, 1.0 / B) for B in bins if B > 0]) if p else np.zeros(0)
    info = {"history": [], "nugget": 0.0, "learned": False}
    if p == 0 or n < 3:
        return g, info
    anchors = np.arange(n) if n <= max_anchors else np.sort(rng.choice(n, size=max_anchors, replace=False))
    g_flat = g.copy()  # the uniform measure: every feature has total mass 1
    for r in range(int(n_rounds)):
        if pairs == "near":
            # a vanishing multiple of the uniform measure breaks the exact ties
            # created by cells of zero weight (points collapsed by the warp)
            g_select = g + _TIE_BREAK * g.mean() * p * g_flat / g_flat.sum()
            I, J = near_pairs(warp(Z, g_select, bins), n_neighbors, anchors)
        elif pairs == "random":
            I, J = random_pairs(n, n_neighbors, rng, anchors)
        else:
            raise ValueError("pairs must be 'near' or 'random'")
        g_hat, nu = fit_cut_measure(Z, Y, bins, I, J)
        if not np.isfinite(g_hat).all() or g_hat.sum() <= 0.0:
            break  # no detectable structure: keep the current measure
        g = g_hat if (r == 0 or not damping) else 0.5 * (g + g_hat)
        info["history"].append(g.copy())
        info["nugget"] = nu
        info["learned"] = True
    return g, info


# --------------------------------------------------------------------------
# Ordinary kriging
# --------------------------------------------------------------------------
def kernel_matrix(D, ell):
    return np.exp(-D / ell)


def kriging_fit(D, Y, ell, nugget):
    """Ordinary kriging weights for ``C = exp(-D / ell) + nugget * I``.

    Returns ``(mu, alpha)`` with ``mu`` the generalised-least-squares mean
    and ``alpha = C^{-1} (Y - 1 mu^T)``, so that the predictor is
    ``mu + k(x)^T alpha``.
    """
    n = D.shape[0]
    C = kernel_matrix(D, ell)
    C[np.diag_indices(n)] += nugget
    chol = cho_factor(C, lower=True, overwrite_a=True, check_finite=False)
    ones = np.ones(n)
    Ci1 = cho_solve(chol, ones, check_finite=False)
    CiY = cho_solve(chol, Y, check_finite=False)
    mu = (ones @ CiY) / (ones @ Ci1)
    alpha = CiY - np.outer(Ci1, mu)
    return mu, alpha


def kriging_predict(Dx, ell, mu, alpha):
    return mu[None, :] + kernel_matrix(Dx, ell) @ alpha


def _eig_solutions(w, V, VtY, Vt1, nugget):
    inv = 1.0 / (w + nugget)
    Ci1 = V @ (inv * Vt1)
    CiY = V @ (inv[:, None] * VtY)
    mu = (Vt1 @ (inv[:, None] * VtY)) / (Vt1 @ (inv * Vt1))
    alpha = CiY - np.outer(Ci1, mu)
    return inv, mu, alpha


def kriging_loo_table(D, Y, ells, nuggets):
    """Exact leave-one-out mean squared error for a grid of ``(ell, nugget)``.

    The leave-one-out residual of ordinary kriging has the closed form
    ``[P y]_i / P_ii`` with ``P = C^{-1} - C^{-1} 1 1^T C^{-1} / (1^T C^{-1} 1)``
    (Dubrule, 1983).  One symmetric eigendecomposition per ``ell`` serves all
    nuggets.
    """
    n = D.shape[0]
    ones = np.ones(n)
    table = {}
    for ell in ells:
        w, V = eigh(kernel_matrix(D, ell), overwrite_a=True, check_finite=False)
        w = np.maximum(w, 0.0)
        VtY = V.T @ Y
        Vt1 = V.T @ ones
        V2 = V * V
        for nugget in nuggets:
            inv, _, alpha = _eig_solutions(w, V, VtY, Vt1, nugget)
            Ci1 = V @ (inv * Vt1)
            diag = V2 @ inv - Ci1**2 / (Vt1 @ (inv * Vt1))
            table[(float(ell), float(nugget))] = float(np.mean((alpha / diag[:, None]) ** 2))
    return table


def kriging_holdout_table(D_tr, Y_tr, D_te, Y_te, ells, nuggets):
    """Held-out squared error (summed over rows) for a grid of ``(ell, nugget)``."""
    n = D_tr.shape[0]
    ones = np.ones(n)
    table = {}
    for ell in ells:
        w, V = eigh(kernel_matrix(D_tr, ell), overwrite_a=True, check_finite=False)
        w = np.maximum(w, 0.0)
        VtY = V.T @ Y_tr
        Vt1 = V.T @ ones
        Kx = kernel_matrix(D_te, ell)
        for nugget in nuggets:
            _, mu, alpha = _eig_solutions(w, V, VtY, Vt1, nugget)
            pred = mu[None, :] + Kx @ alpha
            table[(float(ell), float(nugget))] = float(np.sum((pred - Y_te) ** 2))
    return table


def median_distance(D):
    n = D.shape[0]
    med = float(np.median(D[np.triu_indices(n, 1)])) if n > 1 else 1.0
    return med if med > 0 else 1.0


def calibrate_loo(D, Y, nuggets=DEFAULT_NUGGETS, coarse=DEFAULT_ELL_COARSE, refine=True):
    """Choose ``(ell, nugget)`` by exact leave-one-out error.

    ``ell`` is searched on ``median(D) * coarse`` and then, if ``refine``, at
    half and twice the best coarse value.  Returns ``(ell, nugget, loo_mse)``.
    """
    med = median_distance(D)
    table = kriging_loo_table(D, Y, [med * m for m in coarse], nuggets)
    if refine:
        best_ell = min(table, key=table.get)[0]
        extra = [e for e in (best_ell / 2.0, best_ell * 2.0) if all(abs(e - k[0]) > 1e-12 * e for k in table)]
        table.update(kriging_loo_table(D, Y, extra, nuggets))
    (ell, nugget), mse = min(table.items(), key=lambda kv: kv[1])
    return ell, nugget, mse
