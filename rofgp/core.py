"""Round 8: ROF-GP, the exact Gaussian-process limit of an infinite random oblivious forest in copula (rank) space.

Kernel (docs/round8_plan.md, Prop 2):
    z_j(u, v) = exp(-alpha_j |u_j - v_j|)                         (no Poisson(alpha_j) uniform split between u_j, v_j)
    k(u, v)   = sum_{r=0..R} s2_r * e_r(z_1..z_d) / C(d, r)        (e_r = elementary symmetric polynomial)
u = mid-rank empirical CDF of each feature, fitted on the training rows only (Prop 1: invariant to strictly increasing
per-feature transforms). Hyperparameters (alpha, s2, noise) by type-II maximum likelihood with analytic gradients on a
random subsample of the training rows; the final posterior mean uses every training row.

Controls (same machinery): space="raw" (min-max scaled raw features instead of ranks), R=1 (additive), and
kind="rbf" (ARD squared-exponential kernel on standardised raw features).
"""
import numpy as np
from math import comb
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


class RankMap:
    """u_j(x) = (#{X_ij < x} + #{X_ij <= x}) / (2n): mid-rank ECDF in (0, 1)."""

    def fit(self, X):
        self.S = [np.sort(X[:, j]) for j in range(X.shape[1])]
        self.n = X.shape[0]
        return self

    def transform(self, X):
        U = np.empty_like(X, dtype=float)
        for j, s in enumerate(self.S):
            U[:, j] = (np.searchsorted(s, X[:, j], "left") + np.searchsorted(s, X[:, j], "right")) / (2.0 * self.n)
        return U


class MinMaxMap:
    def fit(self, X):
        self.lo, self.hi = X.min(0), X.max(0)
        self.sc = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return self

    def transform(self, X):
        return np.clip((X - self.lo) / self.sc, -0.5, 1.5)


class StdMap:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


def _esp(U, V, alpha, R, keep=False):
    """Elementary symmetric polynomials e_0..e_R of z_j = exp(-alpha_j|u_j - v_j|), shape (R+1, n, m).
    With keep=True also returns the list of z_j and |u_j - v_j| (for gradients)."""
    n, m, d = U.shape[0], V.shape[0], U.shape[1]
    E = np.zeros((R + 1, n, m))
    E[0] = 1.0
    Z, D = [], []
    for j in range(d):
        dj = np.abs(U[:, j, None] - V[None, :, j])
        zj = np.exp(-alpha[j] * dj)
        for r in range(min(j + 1, R), 0, -1):
            E[r] += zj * E[r - 1]
        if keep:
            Z.append(zj)
            D.append(dj)
    return (E, Z, D) if keep else E


class ROFGP:
    def __init__(self, task="reg", kind="rof", space="rank", R=8, m_fit=1500, maxiter=80, seed=0):
        self.task, self.kind, self.space, self.R, self.m_fit, self.maxiter, self.seed = task, kind, space, R, m_fit, maxiter, seed

    # ---------------------------------------------------------------- kernels
    def _coef(self, s2):
        return np.array([s2[r] / comb(self.d, r) for r in range(self.R_ + 1)])

    def _K(self, U, V, th):
        if self.kind == "rbf":
            ell, s2 = np.exp(th[:self.d]), np.exp(th[self.d])
            A, B = U / ell, V / ell
            sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
            return s2 * np.exp(-0.5 * np.maximum(sq, 0))
        alpha, s2 = np.exp(th[:self.d]), np.exp(th[self.d:self.d + self.R_ + 1])
        c = self._coef(s2)
        out = np.zeros((U.shape[0], V.shape[0]))
        for a in range(0, U.shape[0], 1000):  # row blocks keep memory bounded
            E = _esp(U[a:a + 1000], V, alpha, self.R_)
            out[a:a + 1000] = np.tensordot(c, E, 1)
        return out

    def _nll(self, th, U, y):
        n = len(y)
        noise = np.exp(th[-1])
        g = np.zeros_like(th)
        if self.kind == "rbf":
            ell, s2 = np.exp(th[:self.d]), np.exp(th[self.d])
            K0 = self._K(U, U, th)
            K = K0 + noise * np.eye(n)
        else:
            alpha, s2 = np.exp(th[:self.d]), np.exp(th[self.d:self.d + self.R_ + 1])
            c = self._coef(s2)
            E, Z, D = _esp(U, U, alpha, self.R_, keep=True)
            K0 = np.tensordot(c, E, 1)
            K = K0 + noise * np.eye(n)
        try:
            L = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(th)
        a = cho_solve(L, y)
        nll = 0.5 * y @ a + np.log(np.diag(L[0])).sum() + 0.5 * n * np.log(2 * np.pi)
        W = cho_solve(L, np.eye(n)) - np.outer(a, a)  # d nll = 0.5 tr(W dK)
        if self.kind == "rbf":
            for j in range(self.d):
                dj2 = (U[:, j, None] - U[None, :, j]) ** 2
                g[j] = 0.5 * np.sum(W * K0 * dj2) / ell[j] ** 2
            g[self.d] = 0.5 * np.sum(W * K0)
        else:
            for r in range(self.R_ + 1):
                g[self.d + r] = 0.5 * np.sum(W * E[r]) * c[r]
            for j in range(self.d):
                # e_{q}^{(-j)} by the downward recursion e_q^{(-j)} = e_q - z_j e_{q-1}^{(-j)}
                Gj = np.zeros((n, n))
                prev = np.ones((n, n))  # e_0^{(-j)}
                Gj += c[1] * prev
                for q in range(1, self.R_):
                    cur = E[q] - Z[j] * prev
                    Gj += c[q + 1] * cur
                    prev = cur
                dK = Gj * Z[j] * (-alpha[j] * D[j])
                g[j] = 0.5 * np.sum(W * dK)
        g[-1] = 0.5 * np.trace(W) * noise
        return nll, g

    # ---------------------------------------------------------------- fit / predict
    def fit(self, X, y):
        self.map_ = (StdMap() if self.kind == "rbf" else RankMap() if self.space == "rank" else MinMaxMap()).fit(X)
        U = self.map_.transform(X)
        self.d = U.shape[1]
        self.R_ = min(self.R, self.d)
        if self.task == "clf":
            t = 2.0 * y - 1.0
        else:
            t = np.asarray(y, float)
        self.mu_, self.sd_ = t.mean(), t.std() if t.std() > 0 else 1.0
        t = (t - self.mu_) / self.sd_
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(t), min(self.m_fit, len(t)), replace=False)
        if self.kind == "rbf":
            th0 = np.r_[np.log(np.sqrt(self.d)) * np.ones(self.d), 0.0, np.log(0.1)]
            bounds = [(-5, 7)] * self.d + [(-7, 5), (-12, 2)]
        else:
            th0 = np.r_[np.log(2.0) * np.ones(self.d), np.log(np.full(self.R_ + 1, 1.0 / (self.R_ + 1))), np.log(0.1)]
            bounds = [(-7, 7)] * self.d + [(-14, 5)] * (self.R_ + 1) + [(-12, 2)]
        res = minimize(self._nll, th0, args=(U[idx], t[idx]), jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": self.maxiter})
        self.th_ = res.x
        self.nll_ = float(res.fun)
        K = self._K(U, U, self.th_) + np.exp(self.th_[-1]) * np.eye(len(t))
        self.alpha_vec_ = cho_solve(cho_factor(K, lower=True), t)
        self.U_ = U
        return self

    def decision(self, X):
        V = self.map_.transform(X)
        out = np.empty(V.shape[0])
        for a in range(0, V.shape[0], 1000):
            out[a:a + 1000] = self._K(V[a:a + 1000], self.U_, self.th_) @ self.alpha_vec_
        return out * self.sd_ + self.mu_

    def predict(self, X):
        f = self.decision(X)
        return (f > 0).astype(int) if self.task == "clf" else f

    def hyper(self):
        th = self.th_
        if self.kind == "rbf":
            return {"ell": np.exp(th[:self.d]).round(4).tolist(), "s2": float(np.exp(th[self.d])), "noise": float(np.exp(th[-1]))}
        return {"alpha": np.exp(th[:self.d]).round(4).tolist(),
                "s2": np.exp(th[self.d:self.d + self.R_ + 1]).round(5).tolist(), "noise": float(np.exp(th[-1]))}
