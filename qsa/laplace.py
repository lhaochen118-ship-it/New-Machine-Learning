"""D2: CSAK kernel with the *correct* (Bernoulli) likelihood.

Binary GP classification with the Laplace approximation (Rasmussen & Williams 2006,
Alg. 3.1/3.2/5.1).  Kernel hyper-parameters (per-feature component weights and the
signal variance) maximise the Laplace approximation of the evidence; the ANOVA order
is chosen in {1, 2, full} by the same evidence.  Multi-class: one-vs-rest, renormalised.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from csak.kernels import bin_edges, coord_kernel_parts, n_parts
from csak.model import _CSAKBase


class _BinaryLaplaceCSAK(_CSAKBase):
    def _mode(self, K, t, f0):
        """Newton iterations for the posterior mode (R&W Alg. 3.1), labels t in {0,1}."""
        n = len(t)
        f = f0.copy()
        obj_old = -np.inf
        for _ in range(100):
            pi = expit(f)
            W = pi * (1 - pi)
            sW = np.sqrt(W)
            B = np.eye(n) + sW[:, None] * K * sW[None, :]
            L = np.linalg.cholesky(B)
            g = t - pi
            b = W * f + g
            v = solve_triangular(L, sW * (K @ b), lower=True)
            a = b - sW * solve_triangular(L.T, v, lower=False)
            f_new = K @ a
            obj = -0.5 * a @ f_new + np.sum(t * f_new - np.logaddexp(0, f_new))
            if obj < obj_old:  # damped step
                f_new = 0.5 * (f + f_new)
                a = np.linalg.lstsq(K + 1e-8 * np.eye(n), f_new, rcond=None)[0]
            f = f_new
            if abs(obj - obj_old) < 1e-8 * max(1, abs(obj)):
                break
            obj_old = obj
        pi = expit(f)
        W = pi * (1 - pi)
        sW = np.sqrt(W)
        L = np.linalg.cholesky(np.eye(n) + sW[:, None] * K * sW[None, :])
        g = t - pi
        a = g  # at the mode, a = grad log p(y|f)
        logZ = -0.5 * a @ f + np.sum(t * f - np.logaddexp(0, f)) - np.sum(np.log(np.diag(L)))
        return f, a, L, sW, pi, logZ

    def _neg_logZ(self, p, U, t):
        W, s = self._unpack_l(p)
        Kb, grad_parts = self._stump_kernel_and_grad(U, W)
        K = s * Kb + 1e-8 * np.eye(len(t))
        try:
            f, a, L, sW, pi, logZ = self._mode(K, t, self._f0)
        except np.linalg.LinAlgError:
            return 1e25, np.zeros_like(p)
        self._f0 = f
        n = len(t)
        R = sW[:, None] * cho_solve((L, True), np.diag(sW))
        C = solve_triangular(L, sW[:, None] * K, lower=True)
        d3 = -pi * (1 - pi) * (1 - 2 * pi)
        s2 = 0.5 * (np.diag(K) - np.sum(C * C, 0)) * d3  # sign checked against finite differences (test_laplace_gradient)
        tvec = s2 - R @ (K @ s2)
        M = 0.5 * np.outer(a, a) - 0.5 * R + 0.5 * (np.outer(tvec, a) + np.outer(a, tvec))
        g = np.zeros_like(p)
        k = self.d_ * self.P_
        g[:k] = s * grad_parts(M) * W.ravel()
        g[k] = s * np.sum(M * Kb)
        return -logZ, -g

    def _unpack_l(self, p):
        k = self.d_ * self.P_
        return np.exp(p[:k]).reshape(self.d_, self.P_), np.exp(p[k])

    def fit_binary(self, U, t):
        n, self.d_ = U.shape
        self.edges_ = bin_edges(self.n_bins)
        self.P_ = n_parts(self.components, self.n_bins)
        k = self.d_ * self.P_
        p0 = np.concatenate([np.full(k, np.log(1.0 / (self.P_ * self.d_))), [np.log(4.0)]])
        bounds = [(np.log(1e-8), np.log(self.weight_max))] * k + [(np.log(1e-2), np.log(1e3))]
        self._parts_cache = [coord_kernel_parts(U[:, j], U[:, j], self.components, self.edges_)
                             for j in range(self.d_)] if n * n * k * 8 < self.cache_gb * 1e9 else None
        best = None
        for q in ((1, 2, None) if self.max_order == "auto" else (self.max_order,)):
            self.order_ = q
            self._f0 = np.zeros(n)
            res = minimize(self._neg_logZ, p0, args=(U, t), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": self.max_iter})
            if best is None or res.fun < best[0].fun:
                best = (res, q)
        res, self.order_ = best
        self._parts_cache = None
        W, s = self._unpack_l(res.x)
        self.weights_, self.signal_var_ = W, s
        K = s * self._cross_kernel(U, U, W) + 1e-8 * np.eye(n)
        f, a, L, sW, pi, logZ = self._mode(K, t, np.zeros(n))
        self.U_train_, self.a_, self.L_, self.sW_, self.log_evidence_ = U, a, L, sW, logZ
        return self

    def proba(self, U):
        Ks = self.signal_var_ * self._cross_kernel(U, self.U_train_, self.weights_)
        mu = Ks @ self.a_
        v = solve_triangular(self.L_, self.sW_[:, None] * Ks.T, lower=True)
        kss = self.signal_var_ * np.array([self._cross_kernel(U[i:i + 1], U[i:i + 1], self.weights_)[0, 0]
                                            for i in range(len(U))])
        var = np.maximum(kss - np.sum(v * v, 0), 0)
        return expit(mu / np.sqrt(1 + np.pi * var / 8))  # probit-style moderation


class LaplaceCSAKClassifier(ClassifierMixin, _CSAKBase):
    """CSAK kernel + Bernoulli likelihood (Laplace), one-vs-rest for K > 2."""

    def __init__(self, components=("stump", "linear", "hinge"), max_order="auto", weight_max=100.0,
                 max_iter=100, cache_gb=0.4, copula_mode="linear", random_state=None):
        super().__init__(components=components, max_order=max_order, weight_max=weight_max,
                         max_iter=max_iter, cache_gb=cache_gb, copula_mode=copula_mode,
                         random_state=random_state)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        yi = self.le_.transform(y)
        U = self._fit_input_map(X)
        K = len(self.classes_)
        targets = [yi.astype(float)] if K == 2 else [(yi == k).astype(float) for k in range(K)]
        self.models_ = []
        for t in targets:
            m = _BinaryLaplaceCSAK(components=self.components, max_order=self.max_order,
                                   weight_max=self.weight_max, max_iter=self.max_iter, cache_gb=self.cache_gb)
            self.models_.append(m.fit_binary(U, t))
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "models_")
        U = self._map(check_array(X))
        P = np.column_stack([m.proba(U) for m in self.models_])
        if P.shape[1] == 1:
            return np.column_stack([1 - P[:, 0], P[:, 0]])
        P = np.clip(P, 1e-12, None)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]
