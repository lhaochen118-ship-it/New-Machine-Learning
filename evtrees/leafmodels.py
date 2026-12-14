"""Leaf models with closed-form marginal likelihood (evidence).

Each model works on per-row statistics S (n, m); a node is summarised by the column
sums A (..., m).  ``score(A, ctx)`` is the log evidence of the rows in the node under the
leaf model, ``value(A, ctx)`` the posterior-mean prediction, ``child_ctx`` the prior used
by the children (hierarchical shrinkage to the parent).

TaylorGaussian  (boosting) pseudo-likelihood exp(-beta (G f + H f^2 / 2)), f ~ N(0, 1/lam):
    log Z = beta^2 G^2 / (2 (beta H + lam)) - 1/2 log(1 + beta H / lam)
    E[f]  = -beta G / (beta H + lam)
  (the first term is XGBoost's structure score; the second is the Occam factor).
Dirichlet       (forest classification) counts n_k, prior Dir(a):
    log Z = sum_k lgamma(a_k + n_k) - lgamma(a. + n.) - sum_k lgamma(a_k) + lgamma(a.)
NormalInvGamma  (forest regression) stats (1, y, y^2), prior NIG(mu0, kappa0, a0, b0):
    log Z = lgamma(a_n) - lgamma(a0) + a0 log b0 - a_n log b_n + 1/2 log(kappa0/kappa_n) - n/2 log(2 pi)
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln

LOG2PI = np.log(2 * np.pi)


class TaylorGaussian:
    m = 2

    def __init__(self, lam=1.0, beta=1.0):
        self.lam, self.beta = lam, beta

    def root_ctx(self):
        return None

    def score(self, A, ctx):
        G, H = A[..., 0], A[..., 1]
        b, lam = self.beta, self.lam
        return 0.5 * b * b * G * G / (b * H + lam) - 0.5 * np.log1p(b * H / lam)

    def value(self, A, ctx):
        return np.atleast_1d(-self.beta * A[..., 0] / (self.beta * A[..., 1] + self.lam))

    def child_ctx(self, A, ctx):
        return None


class Dirichlet:
    def __init__(self, K, strength=None):
        self.K = K
        self.m = K
        self.strength = float(K if strength is None else strength)

    def root_ctx(self):
        return np.full(self.K, self.strength / self.K)

    def score(self, A, a):
        n = A.sum(-1)
        return (gammaln(a + A).sum(-1) - gammaln(a.sum() + n) - gammaln(a).sum() + gammaln(a.sum()))

    def value(self, A, a):
        return (a + A) / (a.sum() + A.sum(-1, keepdims=True))

    def child_ctx(self, A, a):
        return self.strength * self.value(A, a)


class NormalInvGamma:
    m = 3

    def __init__(self, kappa0=1.0, a0=1.0, b0=1.0):
        self.kappa0, self.a0, self.b0 = kappa0, a0, b0

    def root_ctx(self):
        return (0.0, self.kappa0, self.a0, self.b0)

    def _post(self, A, ctx):
        mu0, k0, a0, b0 = ctx
        n, s1, s2 = A[..., 0], A[..., 1], A[..., 2]
        kn = k0 + n
        mun = (k0 * mu0 + s1) / kn
        an = a0 + 0.5 * n
        bn = b0 + 0.5 * (s2 + k0 * mu0 * mu0 - kn * mun * mun)
        return n, kn, mun, an, np.maximum(bn, 1e-12)

    def score(self, A, ctx):
        mu0, k0, a0, b0 = ctx
        n, kn, mun, an, bn = self._post(A, ctx)
        return (gammaln(an) - gammaln(a0) + a0 * np.log(b0) - an * np.log(bn)
                + 0.5 * np.log(k0 / kn) - 0.5 * n * LOG2PI)

    def value(self, A, ctx):
        return np.atleast_1d(self._post(A, ctx)[2])

    def child_ctx(self, A, ctx):
        n, kn, mun, an, bn = self._post(A, ctx)
        return (float(mun), self.kappa0, self.a0, float(self.a0 * bn / an))
