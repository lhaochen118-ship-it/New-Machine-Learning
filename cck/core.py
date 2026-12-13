"""Numerical core of Cut-Cone Kriging (CCK).

Three small mathematical modules live here:

1. ``RankQuantizer``   : monotone-invariant rank coordinates z_j(x) in [0, B_j].
2. increment NNLS      : learns a non-negative *cut measure* g (one weight per
                         feature and bin) from half squared label increments.
3. ordinary kriging    : best linear unbiased prediction with the kernel
                         K = s2 * exp(-D_g / s2), D_g an element of the cut cone.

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
    "sample_pairs",
    "fit_cut_measure",
    "cut_distance",
    "OrdinaryKriging",
]


# --------------------------------------------------------------------------
# 1. Rank quantisation
# --------------------------------------------------------------------------
class RankQuantizer:
    """Map every feature to a rank coordinate ``z_j(x) = B_j * F_j(x)``.

    ``F_j`` is the mid-rank empirical distribution function of feature ``j``
    on the training sample.  ``z_j`` depends on ``x_j`` only through its order
    relative to the training values, so the whole method is invariant under
    strictly increasing transformations of each feature.

    ``B_j = min(n_bins, n_unique_j - 1)`` is the number of unit bins (and of
    cut weights) allotted to feature ``j``; a constant feature gets none.
    """

    def __init__(self, n_bins: int = 8):
        self.n_bins = int(n_bins)

    def fit(self, X: np.ndarray) -> "RankQuantizer":
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        self.n_ = n
        self.sorted_ = [np.sort(X[:, j]) for j in range(d)]
        n_unique = np.array([np.unique(s).size for s in self.sorted_])
        self.bins_ = np.minimum(self.n_bins, np.maximum(n_unique - 1, 0)).astype(int)
        self.offsets_ = np.concatenate([[0], np.cumsum(self.bins_)])
        self.n_cuts_ = int(self.offsets_[-1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Z = np.empty_like(X)
        for j, s in enumerate(self.sorted_):
            lo = np.searchsorted(s, X[:, j], side="left")
            hi = np.searchsorted(s, X[:, j], side="right")
            Z[:, j] = self.bins_[j] * (lo + hi) / (2.0 * self.n_)
        return Z


def crossing_features(Zi: np.ndarray, Zj: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Soft threshold-crossing design matrix for pairs.

    For a pair with rank coordinates ``z`` and ``z'`` on feature ``j`` the
    entry for bin ``b`` is the length of ``[min(z,z'), max(z,z')] ∩ [b, b+1]``,
    i.e. the fraction of unit bin ``b`` that separates the two points.
    Returns an array of shape ``(n_pairs, sum(bins))`` with entries in [0, 1].
    """
    lo = np.minimum(Zi, Zj)
    hi = np.maximum(Zi, Zj)
    cols = []
    for j, B in enumerate(bins):
        if B == 0:
            continue
        b = np.arange(B)[None, :]
        cols.append(
            np.clip(hi[:, j : j + 1] - b, 0.0, 1.0) - np.clip(lo[:, j : j + 1] - b, 0.0, 1.0)
        )
    if not cols:
        return np.zeros((Zi.shape[0], 0))
    return np.hstack(cols)


def warp(Z: np.ndarray, g: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Monotone piecewise-linear warp ``U_j = Gamma_j(z_j)``.

    ``Gamma_j(z) = sum_b g_{j,b} * clip(z - b, 0, 1)`` so that the L1 distance
    between warped points equals ``crossing_features(...) @ g``.
    """
    U = np.zeros_like(Z)
    off = 0
    for j, B in enumerate(bins):
        if B == 0:
            continue
        cum = np.concatenate([[0.0], np.cumsum(g[off : off + B])])
        U[:, j] = np.interp(Z[:, j], np.arange(B + 1), cum)
        off += B
    return U


def cut_distance(Ua: np.ndarray, Ub: np.ndarray) -> np.ndarray:
    """Cut-cone distance D_g = L1 distance between warped coordinates."""
    return cdist(Ua, Ub, metric="cityblock")


# --------------------------------------------------------------------------
# 2. Increment NNLS
# --------------------------------------------------------------------------
def sample_pairs(U: np.ndarray, n_neighbors: int, anchors: np.ndarray, chunk: int = 512):
    """Near pairs: each anchor with its ``n_neighbors`` nearest points in the
    current cut metric (L1 distance between rows of ``U``)."""
    n = U.shape[0]
    k = min(n_neighbors, n - 1)
    I, J = [], []
    for start in range(0, anchors.size, chunk):
        a = anchors[start : start + chunk]
        D = cdist(U[a], U, metric="cityblock")
        D[np.arange(a.size), a] = np.inf
        nb = np.argpartition(D, k - 1, axis=1)[:, :k]
        I.append(np.repeat(a, k))
        J.append(nb.ravel())
    return np.concatenate(I), np.concatenate(J)


def fit_cut_measure(
    Z: np.ndarray,
    Y: np.ndarray,
    bins: np.ndarray,
    I: np.ndarray,
    J: np.ndarray,
    ridge: float = 1e-8,
    chunk: int = 20000,
):
    """Non-negative least squares for the variogram slope at the origin.

    Solves ``min_{g>=0, nugget>=0}  sum_p ( t_p - nugget - a_p . g )^2`` with
    ``t_p = 0.5 * ||Y_i - Y_j||^2`` and ``a_p`` the soft crossing features.
    Returns ``(g, nugget)``.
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
    # NNLS on the Cholesky-reduced system: ||R theta - R^{-T} h||^2 has the
    # same minimiser over the cone as the original least-squares problem.
    G[np.diag_indices_from(G)] += ridge * (np.trace(G) / (p + 1) + 1e-300)
    R = np.linalg.cholesky(G).T
    rhs = np.linalg.solve(R.T, h)
    theta, _ = nnls(R, rhs, maxiter=20 * (p + 1))
    return theta[:p], float(theta[p])


# --------------------------------------------------------------------------
# 3. Ordinary kriging with closed-form leave-one-out
# --------------------------------------------------------------------------
class OrdinaryKriging:
    """Best linear unbiased predictor for ``K = s2 * exp(-tau * D / s2)``.

    ``Y`` may have several columns (multi-output / one-hot classes); all
    columns share the kernel, so a single factorisation serves them all.
    """

    def __init__(self, s2: float, nugget: float, tau: float = 1.0):
        self.s2 = float(s2)
        self.nugget = float(nugget)
        self.tau = float(tau)

    def kernel(self, D: np.ndarray) -> np.ndarray:
        return self.s2 * np.exp(-self.tau * D / self.s2)

    def fit(self, D: np.ndarray, Y: np.ndarray) -> "OrdinaryKriging":
        n = D.shape[0]
        C = self.kernel(D)
        C[np.diag_indices(n)] += self.nugget
        self.chol_ = cho_factor(C, lower=True, overwrite_a=True, check_finite=False)
        ones = np.ones(n)
        Ci1 = cho_solve(self.chol_, ones, check_finite=False)
        CiY = cho_solve(self.chol_, Y, check_finite=False)
        self.mu_ = (ones @ CiY) / (ones @ Ci1)  # GLS mean, one per column
        self.alpha_ = CiY - np.outer(Ci1, self.mu_)
        return self

    def predict(self, Dx: np.ndarray) -> np.ndarray:
        return self.mu_[None, :] + self.kernel(Dx) @ self.alpha_

    # ---- closed-form leave-one-out over a grid of (tau, nugget) ----------
    @staticmethod
    def loo_grid(D, Y, s2, taus, nuggets):
        """Leave-one-out predictions for every (tau, nugget) on the grid.

        One symmetric eigendecomposition per ``tau`` yields the LOO residuals
        for *all* nuggets:  r_i = [C^{-1}(y-mu)]_i / [C^{-1}]_{ii}.
        Returns a dict ``{(tau, nugget): loo_predictions}``.
        """
        n = D.shape[0]
        out = {}
        ones = np.ones(n)
        for tau in taus:
            K = s2 * np.exp(-tau * D / s2)
            w, V = eigh(K, overwrite_a=True, check_finite=False)
            w = np.maximum(w, 0.0)
            VtY = V.T @ Y
            Vt1 = V.T @ ones
            V2 = V * V
            for lam in nuggets:
                inv = 1.0 / (w + lam)
                Ci1 = V @ (inv * Vt1)
                CiY = V @ (inv[:, None] * VtY)
                mu = (ones @ CiY) / (ones @ Ci1)
                alpha = CiY - np.outer(Ci1, mu)
                diag = V2 @ inv
                out[(tau, lam)] = Y - alpha / diag[:, None]
        return out
