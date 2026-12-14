"""Centered-Stump ANOVA Kernel machine (CSAK).

Model (Section 4 of the report)::

    u = empirical copula of x                       (rank transform, per feature)
    K(u, u') = sum_{|S| <= q} prod_{j in S} a_j(u_j, u'_j)      (ANOVA kernel)
    a_j(u, u') = sum_b w_jb R_[bin b](u, u')        (centered-stump kernel of feature j)
    f ~ GP(0, s * K),  y = f + eps,  eps ~ N(0, sigma^2)

Hyper-parameters (w, s, sigma^2) are fitted by maximising the exact log marginal
likelihood with analytic gradients (L-BFGS-B).  Because every a_j integrates to
zero in each argument under U[0,1], the fitted posterior mean has an exact,
closed-form Hoeffding (functional-ANOVA) decomposition with respect to the
product of the empirical marginals, and all d total Sobol indices cost O(n^2 d).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .copula import CopulaTransform
from .kernels import (bin_edges, coord_gram_integral, coord_kernel,
                      coord_kernel_parts, n_parts)


# ----------------------------------------------------------------------------
# ANOVA combination of per-coordinate kernels and its derivatives
# ----------------------------------------------------------------------------

def anova_combine(A, max_order):
    """Return K = sum_{|S|<=q} prod_{j in S} A_j and the matrices dK/dA_j.

    A: list of d (n, m) arrays.  max_order None means the full product
    prod_j (1 + A_j).  For q = 1, 2 the elementary symmetric polynomials are
    used (Newton's identity), so the cost is O(n m d) in every case.
    """
    d = len(A)
    if max_order is None or max_order >= d:
        F = [1.0 + a for a in A]
        K = np.ones_like(A[0])
        for f in F:
            K = K * f
        dK = []
        for j in range(d):
            if np.min(F[j]) > 1e-6:
                dK.append(K / F[j])
            else:  # explicit product, never hit when theta respects the bound
                P = np.ones_like(K)
                for l in range(d):
                    if l != j:
                        P = P * F[l]
                dK.append(P)
        return K, dK
    if max_order == 1:
        K = 1.0 + sum(A)
        return K, [np.ones_like(K) for _ in range(d)]
    if max_order == 2:
        e1 = sum(A)
        p2 = sum(a * a for a in A)
        K = 1.0 + e1 + 0.5 * (e1 * e1 - p2)
        return K, [1.0 + e1 - a for a in A]
    raise ValueError("max_order must be None, 1 or 2")


def anova_gram_moments(G, max_order):
    """Second moments used by the Hoeffding decomposition.

    G: list of per-coordinate Gram integrals G_j[i,l] = int a_j(u_i,t) a_j(u_l,t) dt.
    Returns (M_total, [M_Tj]) with  E f^2 - (E f)^2 = c^T M_total c  and the
    total-effect variance of feature j = c^T M_Tj c.
    """
    d = len(G)
    one = np.ones_like(G[0])
    if max_order is None or max_order >= d:
        F = [one + g for g in G]
        P = one.copy()
        for f in F:
            P = P * f
        return P - one, [G[j] * (P / F[j]) for j in range(d)]
    if max_order == 1:
        return sum(G), [g for g in G]
    if max_order == 2:
        e1 = sum(G)
        p2 = sum(g * g for g in G)
        return e1 + 0.5 * (e1 * e1 - p2), [g * (one + e1 - g) for g in G]
    raise ValueError("max_order must be None, 1 or 2")


# ----------------------------------------------------------------------------
# RBF kernel (only used for ablations / as an in-package baseline)
# ----------------------------------------------------------------------------

def _rbf_parts(U, V, ell):
    D = [(U[:, j][:, None] - V[:, j][None, :]) ** 2 for j in range(U.shape[1])]
    E = np.exp(-0.5 * sum(Dj / l**2 for Dj, l in zip(D, ell)))
    return E, D


class _CSAKBase(BaseEstimator):
    def __init__(self, kernel="stump", components=("stump", "linear", "hinge"),
                 copula=True, copula_mode="linear", max_order=None, n_bins=1,
                 weight_max=100.0, max_iter=200, n_restarts=0, cache_gb=0.4,
                 random_state=None):
        self.kernel = kernel
        self.components = components
        self.copula = copula
        self.copula_mode = copula_mode
        self.max_order = max_order
        self.n_bins = n_bins
        self.weight_max = weight_max
        self.max_iter = max_iter
        self.n_restarts = n_restarts
        self.cache_gb = cache_gb
        self.random_state = random_state

    # ---------------- input map ----------------
    def _fit_input_map(self, X):
        X = np.asarray(X, dtype=float)
        self.keep_ = np.ptp(X, axis=0) > 0
        if not np.any(self.keep_):
            self.keep_[:] = True
        X = X[:, self.keep_]
        if self.kernel == "stump":
            if self.copula:
                self.map_ = CopulaTransform(self.copula_mode).fit(X)
            else:  # min-max to [0,1] (ablation: stump kernel without copula)
                self.lo_, self.hi_ = X.min(0), X.max(0)
                self.map_ = None
        else:  # rbf
            if self.copula:
                self.map_ = CopulaTransform(self.copula_mode).fit(X)
            else:
                self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
                self.map_ = None
        return self._map(X, fitted_cols=True)

    def _map(self, X, fitted_cols=False):
        X = np.asarray(X, dtype=float)
        if not fitted_cols:
            X = X[:, self.keep_]
        if self.map_ is not None:
            return self.map_.transform(X)
        if self.kernel == "stump":
            return np.clip((X - self.lo_) / (self.hi_ - self.lo_), 0.0, 1.0)
        return (X - self.mu_) / self.sd_

    # ---------------- kernel with hyper-parameters ----------------
    def _unpack(self, p):
        d = self.d_
        if self.kernel == "stump":
            k = d * self.P_
            W = np.exp(p[:k]).reshape(d, self.P_)
        else:
            W = np.exp(p[:d])  # length-scales
            k = d
        return W, np.exp(p[k]), np.exp(p[k + 1])

    def _cross_kernel(self, U, V, W):
        if self.kernel == "stump":
            A = [coord_kernel(U[:, j], V[:, j], W[j], self.components, self.edges_)
                 for j in range(self.d_)]
            return anova_combine(A, self.order_)[0]
        E, _ = _rbf_parts(U, V, W)
        return 1.0 + E

    def _feature_parts(self, U, j):
        if self._parts_cache is not None:
            return self._parts_cache[j]
        return coord_kernel_parts(U[:, j], U[:, j], self.components, self.edges_)

    def _stump_kernel_and_grad(self, U, W):
        """K and a closure g(Wm) -> [sum(Wm * dK/dw_jb)]_jb using O(n^2) memory.

        Per-feature base kernels are streamed (recomputed in a second pass when
        they are not cached) instead of being held all at once.
        """
        d, q = self.d_, self.order_
        A = lambda j: sum(w * P for w, P in zip(W[j], self._feature_parts(U, j)))
        full = q is None or q >= d
        if full:
            K = np.ones((U.shape[0],) * 2)
            for j in range(d):
                K *= 1.0 + A(j)
        else:
            e1 = np.zeros((U.shape[0],) * 2)
            p2 = np.zeros_like(e1)
            for j in range(d):
                a = A(j)
                e1 += a
                if q == 2:
                    p2 += a * a
            K = 1.0 + e1 + (0.5 * (e1 * e1 - p2) if q == 2 else 0.0)

        def grad(Wm):
            out = np.zeros((d, self.P_))
            for j in range(d):
                parts = self._feature_parts(U, j)
                a = sum(w * P for w, P in zip(W[j], parts))
                if full:
                    F = 1.0 + a
                    bad = np.abs(F) < 1e-8
                    T = Wm * (K / np.where(bad, 1.0, F))
                    if bad.any():  # rare: product of the other factors at those entries only
                        ii, ll = np.nonzero(bad)
                        prod = np.ones(ii.size)
                        for r in range(d):
                            if r != j:
                                pr = coord_kernel_parts(U[ii, r], U[ll, r], self.components, self.edges_)
                                prod *= 1.0 + sum(w * np.diag(P) for w, P in zip(W[r], pr))
                        T[ii, ll] = Wm[ii, ll] * prod
                elif q == 1:
                    T = Wm
                else:
                    T = Wm * (1.0 + e1 - a)
                for b, P in enumerate(parts):
                    out[j, b] = np.sum(T * P)
            return out.ravel()
        return K, grad

    def _nlml(self, p, U, Y):
        """Negative log marginal likelihood (summed over output columns) and gradient."""
        n, m = Y.shape
        W, s, s2 = self._unpack(p)
        if self.kernel == "stump":
            K, grad_parts = self._stump_kernel_and_grad(U, W)
        else:
            E, D = _rbf_parts(U, U, W)
            K = 1.0 + E
        C = s * K + s2 * np.eye(n)
        try:
            cf = cho_factor(C, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e25, np.zeros_like(p)
        Alpha = cho_solve(cf, Y, check_finite=False)
        logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
        f = 0.5 * np.sum(Y * Alpha) + 0.5 * m * logdet + 0.5 * n * m * np.log(2 * np.pi)
        Cinv = cho_solve(cf, np.eye(n), check_finite=False)
        Wm = Alpha @ Alpha.T - m * Cinv  # dNLML/dC = -W/2
        g = np.zeros_like(p)
        if self.kernel == "stump":
            k = self.d_ * self.P_
            g[:k] = -0.5 * s * grad_parts(Wm) * W.ravel()
        else:
            k = self.d_
            for j in range(self.d_):
                g[j] = -0.5 * s * np.sum(Wm * E * D[j]) / W[j] ** 2
        g[k] = -0.5 * s * np.sum(Wm * K)
        g[k + 1] = -0.5 * s2 * np.trace(Wm)
        return f, g

    _STATE = ("opt_result_", "log_marginal_likelihood_", "params_", "weights_", "signal_var_",
              "noise_var_", "U_train_", "dual_coef_", "loo_mean_", "order_")

    def _fit_gp(self, X, Y):
        """Fit the GP. max_order="auto" fits orders 1, 2 and the full product and keeps
        the one with the largest log marginal likelihood (Bayesian model selection)."""
        if self.max_order != "auto":
            self.order_ = self.max_order
            return self._fit_gp_once(X, Y)
        best, self.order_lml_ = None, {}
        for q in (1, 2, None):
            self.order_ = q
            self._fit_gp_once(X, Y)
            self.order_lml_[q] = self.log_marginal_likelihood_
            if best is None or self.log_marginal_likelihood_ > best["log_marginal_likelihood_"]:
                best = {k: getattr(self, k) for k in self._STATE}
        for k, v in best.items():
            setattr(self, k, v)
        return self

    def _fit_gp_once(self, X, Y):
        U = self._fit_input_map(X)
        n, self.d_ = U.shape
        self.edges_ = bin_edges(self.n_bins)
        self.P_ = n_parts(self.components, self.n_bins)
        var_y = float(np.mean(np.var(Y, axis=0))) + 1e-12
        if self.kernel == "stump":
            k = self.d_ * self.P_
            # each feature starts with total weight 1/d split evenly over its parts
            p0 = np.concatenate([np.full(k, np.log(1.0 / (self.P_ * self.d_))),
                                 [np.log(var_y), np.log(0.1 * var_y)]])
            bounds = [(np.log(1e-8), np.log(self.weight_max))] * k
        else:
            k = self.d_
            p0 = np.concatenate([np.full(k, np.log(np.sqrt(self.d_) * (0.3 if self.copula else 1.0))),
                                 [np.log(var_y), np.log(0.1 * var_y)]])
            bounds = [(np.log(1e-2), np.log(1e3))] * k
        bounds += [(np.log(1e-4 * var_y), np.log(1e3 * var_y)),
                   (np.log(1e-6 * var_y), np.log(10 * var_y))]
        # cache the n x n base kernels when they fit in ~1.5 GB (they do not change)
        self._parts_cache = None
        if self.kernel == "stump" and n * n * self.d_ * self.P_ * 8 < self.cache_gb * 1e9:
            self._parts_cache = [coord_kernel_parts(U[:, j], U[:, j], self.components, self.edges_)
                                 for j in range(self.d_)]
        rng = np.random.default_rng(self.random_state)
        best = None
        for r in range(1 + self.n_restarts):
            start = p0 if r == 0 else p0 + rng.normal(0, 1.0, size=p0.shape)
            start = np.clip(start, [b[0] for b in bounds], [b[1] for b in bounds])
            res = minimize(self._nlml, start, args=(U, Y), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": self.max_iter})
            if best is None or res.fun < best.fun:
                best = res
        self._parts_cache = None
        self.opt_result_ = best
        self.log_marginal_likelihood_ = -best.fun
        self.params_ = best.x
        W, s, s2 = self._unpack(best.x)
        self.weights_, self.signal_var_, self.noise_var_ = W, s, s2
        K = self._cross_kernel(U, U, W)
        C = s * K + s2 * np.eye(n)
        cf = cho_factor(C, lower=True)
        self.U_train_ = U
        self.dual_coef_ = s * cho_solve(cf, Y)            # f(x) = K(x, X) @ dual_coef_
        Cinv_diag = np.diag(cho_solve(cf, np.eye(n)))
        CinvY = cho_solve(cf, Y)
        self.loo_mean_ = Y - CinvY / Cinv_diag[:, None]  # exact GP leave-one-out means
        return self

    def _decision(self, X):
        check_is_fitted(self, "dual_coef_")
        X = check_array(X)
        return self.decision_from_copula(self._map(X))

    def decision_from_copula(self, U):
        """Raw model output (standardised scale) at points already in copula space."""
        return self._cross_kernel(np.asarray(U, float), self.U_train_, self.weights_) @ self.dual_coef_

    # ---------------- Hoeffding / Sobol decomposition ----------------
    def sobol_indices(self):
        """Exact Hoeffding decomposition of the fitted posterior mean.

        Variances are w.r.t. U[0,1]^d in copula space, i.e. the product of the
        (training) empirical marginals.  Returns a dict with the total variance,
        first-order indices S_j and total indices T_j (each of length d over the
        *original* features; constant features get 0).
        """
        check_is_fitted(self, "dual_coef_")
        if self.kernel != "stump":
            raise ValueError("Sobol indices are available only for kernel='stump'")
        # with copula=False the decomposition is exact w.r.t. the uniform law on
        # the min-max box of the training data instead of the empirical marginals
        U, W, c = self.U_train_, self.weights_, self.dual_coef_
        G = [coord_gram_integral(U[:, j], W[j], self.components, self.edges_)
             for j in range(self.d_)]
        M, MT = anova_gram_moments(G, self.order_)
        quad = lambda Mx: float(np.sum(c * (Mx @ c)))
        var = quad(M)
        S = np.array([quad(g) for g in G]) / var
        T = np.array([quad(mt) for mt in MT]) / var
        Sf, Tf = np.zeros(self.keep_.size), np.zeros(self.keep_.size)
        Sf[self.keep_], Tf[self.keep_] = S, T
        return {"variance": var, "first_order": Sf, "total": Tf}

    def component_weights(self):
        """Learned weight of every (feature, base kernel) pair, as a dict of arrays."""
        check_is_fitted(self, "weights_")
        names = []
        for c in self.components:
            names += [f"stump[{b}]" for b in range(self.n_bins)] if (c == "stump" and self.n_bins > 1) else [c]
        W = np.zeros((self.keep_.size, len(names)))
        W[self.keep_] = self.weights_
        return {nm: W[:, i] for i, nm in enumerate(names)}


class CSAKRegressor(RegressorMixin, _CSAKBase):
    """CSAK for regression. Predicts the GP posterior mean."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True)
        self.y_mean_, self.y_std_ = float(np.mean(y)), float(np.std(y)) + 1e-12
        Y = ((y - self.y_mean_) / self.y_std_)[:, None]
        return self._fit_gp(X, Y)

    def predict(self, X):
        return self._decision(X)[:, 0] * self.y_std_ + self.y_mean_


class CSAKClassifier(ClassifierMixin, _CSAKBase):
    """CSAK for classification (multi-output GP on centred one-hot targets).

    Class scores are posterior means; probabilities are softmax(T * score) with
    the temperature T fitted on the exact leave-one-out scores, so no held-out
    data and no extra fits are needed.
    """

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        yi = self.le_.transform(y)
        Y = np.eye(len(self.classes_))[yi]
        self.y_mean_ = Y.mean(0)
        self._fit_gp(X, Y - self.y_mean_)
        L = self.loo_mean_ + self.y_mean_

        def loo_logloss(logT):
            Z = np.exp(logT) * L
            return -np.mean(Z[np.arange(len(yi)), yi] - logsumexp(Z, axis=1))

        r = minimize_scalar(loo_logloss, bounds=(np.log(0.1), np.log(1e3)), method="bounded")
        self.temperature_ = float(np.exp(r.x))
        return self

    def decision_function(self, X):
        D = self._decision(X) + self.y_mean_
        return D[:, 1] - D[:, 0] if len(self.classes_) == 2 else D

    def predict_proba(self, X):
        return softmax(self.temperature_ * (self._decision(X) + self.y_mean_), axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self._decision(X), axis=1)]
