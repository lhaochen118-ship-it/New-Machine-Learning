"""Core numerics of GRAFT (docs/graft_theory.md).

* Kernel: k(u, v) = sum_{r=0..R} s2_r e_r(z) / C(d, r), z_j = exp(-alpha_j |u_j - v_j|), u = mid-rank ECDF.
  Round 8 (docs/round8_plan.md, Props 2-3) proved this is the covariance of an infinite random oblivious forest in
  rank space with Gaussian leaf values, hence PSD for every alpha_j > 0, s2_r >= 0.
* Likelihood: z_i = h(x_i) + eps_i, eps ~ N(0, tau2 * d_i) with known relative variances d_i (d_i = 1 for
  regression, d_i = 1 / (p_i (1 - p_i)) for the IRLS working response of classification).
* Kernel geometry (alpha, s2) by type-II maximum likelihood with analytic gradients on a subsample of the
  standardised response; the noise-to-signal ratio lam of the residual process by closed-form leave-one-out.
* Gate: gamma* minimises the closed-form LOO risk of gamma * mu_-i (Proposition 5); SURE kept as an ablation.
"""
from __future__ import annotations

from math import comb

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

from rofgp.core import RankMap, _esp  # the round-8 kernel recursion (tested in tests/test_rofgp*.py)

BLOCK = 1000


def working_response(y, margin, task, w_min=1e-3):
    """Return (z, d): the target and relative noise variances of the residual regression.

    reg: z = y - b(x), d = 1.
    clf: one IRLS / Fisher-scoring step of the logistic likelihood at the offset margin m = b(x):
         p = sigmoid(m), w = p (1 - p), z = (y - p) / w, d = 1 / w.
    """
    y = np.asarray(y, float)
    margin = np.asarray(margin, float)
    if task == "reg":
        return y - margin, np.ones_like(y)
    p = 1.0 / (1.0 + np.exp(-margin))
    w = np.clip(p * (1.0 - p), w_min, None)
    return (y - p) / w, 1.0 / w


def loo_gate(z, mu_loo, dv):
    """gamma in [0, 1] minimising the weighted leave-one-out risk sum_i (z_i - gamma mu_-i)^2 / d_i
    (cross-validated shrinkage of the correction; docs/graft_theory.md, Proposition 4)."""
    a = float(np.sum(z * mu_loo / dv))
    b = float(np.sum(mu_loo * mu_loo / dv))
    if b <= 0:
        return 0.0, 0.0
    g = float(np.clip(a / b, 0.0, 1.0))
    return g, g * g * b - 2 * g * a


def loo_residuals(L, z):
    """Closed-form LOO residuals z_i - mu_-i = [A^-1 z]_i / [A^-1]_ii for A = K + Sigma (Cholesky factor L)."""
    a = cho_solve(L, z)
    Ainv = cho_solve(L, np.eye(len(z)))
    return a / np.diag(Ainv), a


def sure_gate(z, Sz, dvar, trS):
    """gamma* in [0, 1] minimising SURE(gamma) = ||z - gamma S z||^2_{Sigma^-1} - n + 2 gamma tr(S),
    Sigma = diag(dvar) (absolute noise variances). Returns (gamma, sure(gamma) - sure(0))."""
    a = float(np.sum(z * Sz / dvar))
    b = float(np.sum(Sz * Sz / dvar))
    if b <= 0:
        return 0.0, 0.0
    g = float(np.clip((a - trS) / b, 0.0, 1.0))
    return g, g * g * b - 2 * g * a + 2 * g * trS


class InfiniteForestGP:
    """GP regression with the infinite random oblivious forest kernel and heteroscedastic diagonal noise."""

    def __init__(self, R=8, m_fit=1000, maxiter=60, seed=0, alpha_max=np.exp(7), tau2_min=np.exp(-12)):
        self.R, self.m_fit, self.maxiter, self.seed = R, m_fit, maxiter, seed
        self.alpha_max, self.tau2_min = alpha_max, tau2_min

    # ------------------------------------------------------------------ kernel
    def _coef(self, s2):
        return np.array([s2[r] / comb(self.d, r) for r in range(self.R_ + 1)])

    def unpack(self, th):
        d, R = self.d, self.R_
        return np.exp(th[:d]), np.exp(th[d:d + R + 1]), np.exp(th[-1])

    def kernel(self, U, V, th=None):
        alpha, s2, _ = self.unpack(self.th_ if th is None else th)
        c = self._coef(s2)
        out = np.empty((U.shape[0], V.shape[0]))
        for a in range(0, U.shape[0], BLOCK):
            out[a:a + BLOCK] = np.tensordot(c, _esp(U[a:a + BLOCK], V, alpha, self.R_), 1)
        return out

    # ------------------------------------------------------------------ type-II ML
    def _nll(self, th, U, z, dv):
        n = len(z)
        alpha, s2, tau2 = self.unpack(th)
        c = self._coef(s2)
        # Memory: keeping z_j and |u_j - v_j| for every feature costs 2 d n^2 floats (about 7 GB for d = 435,
        # n = 1000), so they are recomputed per feature in the gradient loop below; the numbers are the same.
        E = _esp(U, U, alpha, self.R_)
        K0 = np.tensordot(c, E, 1)
        K = K0 + np.diag(tau2 * dv)
        try:
            L = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(th)
        a = cho_solve(L, z)
        nll = 0.5 * z @ a + np.log(np.diag(L[0])).sum() + 0.5 * n * np.log(2 * np.pi)
        W = cho_solve(L, np.eye(n)) - np.outer(a, a)  # d nll = 0.5 tr(W dK)
        g = np.zeros_like(th)
        for r in range(self.R_ + 1):
            g[self.d + r] = 0.5 * np.sum(W * E[r]) * c[r]
        for j in range(self.d):
            Dj = np.abs(U[:, j, None] - U[None, :, j])
            Zj = np.exp(-alpha[j] * Dj)
            Gj = np.zeros((n, n))
            prev = np.ones((n, n))
            Gj += c[1] * prev
            for q in range(1, self.R_):
                cur = E[q] - Zj * prev
                Gj += c[q + 1] * cur
                prev = cur
            g[j] = 0.5 * np.sum(W * (Gj * Zj * (-alpha[j] * Dj)))
        g[-1] = 0.5 * np.sum(np.diag(W) * dv) * tau2
        return nll, g

    def fit_hyper(self, U, z, dv):
        """Type-II ML on a random subsample (z is assumed roughly unit scale)."""
        self.d = U.shape[1]
        self.R_ = min(self.R, self.d)
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(z), min(self.m_fit, len(z)), replace=False)
        th0 = np.r_[np.log(min(2.0, self.alpha_max)) * np.ones(self.d), np.log(np.full(self.R_ + 1, 0.1 / (self.R_ + 1))), np.log(0.9)]
        # GRAFT fits this on the (standardised) response, where the signal is strong and type-II ML is stable;
        # on residuals it drives alpha up until the kernel imitates white noise (docs/graft_theory.md, section 1.6).
        bounds = [(-7, np.log(self.alpha_max))] * self.d + [(-14, 5)] * (self.R_ + 1) + [(np.log(self.tau2_min), 3)]
        res = minimize(self._nll, th0, args=(U[idx], z[idx], dv[idx]), jac=True, method="L-BFGS-B",
                       bounds=bounds, options={"maxiter": self.maxiter})
        self.th_, self.nll_, self.nit_ = res.x, float(res.fun), int(res.nit)
        self.tau2_ml_ = float(np.exp(self.th_[-1]))
        return self

    def select_ratio(self, U, z, dv, grid=tuple(2.0 ** np.arange(-6, 11))):
        """Noise-to-signal ratio lam of the residual GP  z = h + eps,  h ~ GP(0, K / lam),  eps ~ N(0, diag(dv)),
        by closed-form LOO on a subsample (the kernel shape is kept from fit_hyper). Returns self; sets
        self.lam_ and self.loo_risk_ / self.loo_risk_zero_ (relative LOO risk of the correction and of h = 0)."""
        rng = np.random.default_rng(self.seed + 7919)
        j = rng.choice(len(z), min(self.m_fit, len(z)), replace=False)
        Kj = self.kernel(U[j], U[j])
        best = None
        for lam in grid:
            try:
                L = cho_factor(Kj + np.diag(lam * dv[j]), lower=True)
            except np.linalg.LinAlgError:
                continue
            e, _ = loo_residuals(L, z[j])
            risk = float(np.mean(e ** 2 / dv[j]))
            if best is None or risk < best[0]:
                best = (risk, lam)
        self.loo_risk_, self.lam_ = best
        self.loo_risk_zero_ = float(np.mean(z[j] ** 2 / dv[j]))
        return self

    def hyper(self):
        alpha, s2, tau2 = self.unpack(self.th_)
        return {"alpha": alpha.round(4).tolist(), "s2": s2.round(6).tolist(), "tau2_y": float(tau2),
                "lam": getattr(self, "lam_", None), "loo_risk": getattr(self, "loo_risk_", None),
                "loo_risk_zero": getattr(self, "loo_risk_zero_", None)}


class ResidualSmoother:
    """Posterior mean of h given z = h + eps on fixed training inputs, with fixed hyperparameters.

    K is passed in (it does not depend on z or on the noise), so one kernel matrix serves every configuration.
    """

    def __init__(self, K, lam, dv):
        n = K.shape[0]
        self.dvar = lam * np.asarray(dv, float)
        A = K + np.diag(self.dvar)
        self.L = cho_factor(A, lower=True)
        Linv = solve_triangular(self.L[0], np.eye(n), lower=True)
        diag_inv = np.einsum("ij,ij->j", Linv, Linv)  # diag of A^-1
        self.trS = float(n - np.sum(self.dvar * diag_inv))  # tr(K A^-1) = n - tr(Sigma A^-1)
        self.K = K
        self.diag_inv = diag_inv

    def fit(self, z, gate="loo"):
        self.a = cho_solve(self.L, z)
        mu_loo = z - self.a / self.diag_inv
        dv = self.dvar
        if gate == "sure":
            self.gamma, self.dgate = sure_gate(z, self.K @ self.a, dv, self.trS)
        else:
            self.gamma, self.dgate = loo_gate(z, mu_loo, dv)
        self.loo_gain = float(1 - np.sum((z - self.gamma * mu_loo) ** 2 / dv) / np.sum(z ** 2 / dv))
        return self

    def release(self):
        """Drop the n x n Cholesky factor once no other configuration will reuse it."""
        self.L = None
        return self
