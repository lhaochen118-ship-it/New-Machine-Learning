"""Centered-stump kernels on the unit interval (copula space).

All functions here act on points u, v in [0, 1] (empirical-copula coordinates).

Key identity (Lemma 1 of the report)::

    R(u, v) = E_{s ~ U[0,1]} [ phi_s(u) phi_s(v) ],   phi_s(u) = 1[u > s] - (1 - s)

i.e. R is the covariance kernel of a *centered decision stump* with a threshold
drawn uniformly in quantile space, and it equals Wahba's first-order Sobolev
kernel of zero-mean functions::

    R(u, v) = k1(u) k1(v) + k2(|u - v|),  k1(t) = t - 1/2,  k2(t) = (t^2 - t + 1/6) / 2.

Restricting the threshold to a bin [a, c] gives the *bin kernel* R_[a,c]; the
bin kernels of a partition of [0, 1] sum to R.  A non-negative mixture of bin
kernels is the covariance of a stump whose threshold has a learnable
piecewise-constant density ("split density").
"""
from __future__ import annotations

import numpy as np

R_MIN = -1.0 / 6.0  # min of R over [0,1]^2, attained at (0,1)
R_DIAG_MAX = 1.0 / 3.0  # max of R(u,u), attained at u in {0,1}


def stump_kernel(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Zero-mean first-order Sobolev kernel R(u_i, v_j) for 1-d arrays u (n,), v (m,)."""
    u = np.asarray(u, dtype=float)[:, None]
    v = np.asarray(v, dtype=float)[None, :]
    d = np.abs(u - v)
    return (u - 0.5) * (v - 0.5) + 0.5 * (d * d - d + 1.0 / 6.0)


def _P(x):
    return x - 0.5 * x * x


def _Q(x):
    return -((1.0 - x) ** 3) / 3.0


def bin_kernel(u: np.ndarray, v: np.ndarray, a: float, c: float) -> np.ndarray:
    """Covariance of centered stumps with threshold uniform on [a, c] (unnormalised).

    R_[a,c](u,v) = int_a^c phi_s(u) phi_s(v) ds.  Sum over a partition equals R.
    """
    mu = np.clip(np.asarray(u, dtype=float), a, c)[:, None]
    mv = np.clip(np.asarray(v, dtype=float), a, c)[None, :]
    return (np.minimum(mu, mv) - a) - (_P(mu) - _P(a)) - (_P(mv) - _P(a)) + (_Q(c) - _Q(a))


def stump_gram_integral(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """G(u_i, v_j) = int_0^1 R(u_i, t) R(v_j, t) dt  (exact, piecewise quartic).

    Derived symbolically (see docs/derivations.md) and checked by quadrature in tests.
    """
    u = np.asarray(u, dtype=float)[:, None]
    v = np.asarray(v, dtype=float)[None, :]
    x = np.minimum(u, v)
    y = np.maximum(u, v)
    return (
        -x**4 / 24 - x**2 * y**2 / 4 + x**2 * y / 2 - x**2 / 6
        - y**4 / 24 + y**3 / 6 - y**2 / 6 + 1.0 / 45
    )


def linear_kernel(u, v):
    """Centered linear feature: L(u,v) = 12 (u-1/2)(v-1/2); mean diagonal 1."""
    u = np.asarray(u, dtype=float)[:, None]
    v = np.asarray(v, dtype=float)[None, :]
    return 12.0 * (u - 0.5) * (v - 0.5)


def hinge_kernel(u, v):
    """Second-order zero-mean Sobolev kernel, scaled to mean diagonal 1.

    H(u,v) = 360 [k2(u) k2(v) - k4(|u-v|)] = 360 E_{s~U}[psi_s(u) psi_s(v)],
    psi_s(u) = (u-s)_+ - (1-s) u + s(1-s)/2  (centered, detrended hinge; Lemma 2).
    """
    u = np.asarray(u, dtype=float)[:, None]
    v = np.asarray(v, dtype=float)[None, :]
    k2 = lambda t: 0.5 * ((t - 0.5) ** 2 - 1.0 / 12.0)
    d = np.abs(u - v)
    k4 = (d**4 - 2 * d**3 + d**2 - 1.0 / 30.0) / 24.0
    return 360.0 * (k2(u) * k2(v) - k4)


STUMP_SCALE = 6.0  # makes the mean diagonal of the stump kernel equal to 1


def bin_edges(n_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_bins + 1)


def coord_kernel_parts(u, v, components, edges):
    """Base kernels of one coordinate (all zero-mean in each argument).

    components: tuple from {"stump", "linear", "hinge"}.  "stump" contributes
    one bin kernel per bin (or the full stump kernel if there is one bin).
    All parts are scaled to have mean diagonal ~1 under U[0,1].
    """
    parts = []
    for c in components:
        if c == "stump":
            if len(edges) == 2:
                parts.append(STUMP_SCALE * stump_kernel(u, v))
            else:
                B = len(edges) - 1
                parts += [STUMP_SCALE * B * bin_kernel(u, v, edges[b], edges[b + 1])
                          for b in range(B)]
        elif c == "linear":
            parts.append(linear_kernel(u, v))
        elif c == "hinge":
            parts.append(hinge_kernel(u, v))
        else:
            raise ValueError(f"unknown component {c!r}")
    return parts


def n_parts(components, n_bins):
    return sum(n_bins if c == "stump" else 1 for c in components)


def coord_kernel(u, v, w, components, edges):
    """a(u,v) = sum_p w_p part_p(u,v)."""
    return sum(wp * P for wp, P in zip(w, coord_kernel_parts(u, v, components, edges)))


def coord_gram_integral(u, w, components, edges, n_quad: int = 1024):
    """G[i,l] = int_0^1 a(u_i, t) a(u_l, t) dt for the per-coordinate kernel a.

    Exact closed form when a is a multiple of the single-bin stump kernel,
    composite midpoint quadrature otherwise (integrand piecewise polynomial,
    error O(n_quad^-2); checked against the exact formula in the tests).
    """
    if tuple(components) == ("stump",) and len(edges) == 2:
        return (w[0] * STUMP_SCALE) ** 2 * stump_gram_integral(u, u)
    t = (np.arange(n_quad) + 0.5) / n_quad
    A = coord_kernel(u, t, w, components, edges)
    return A @ A.T / n_quad
