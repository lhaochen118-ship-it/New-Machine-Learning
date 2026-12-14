"""Oblivious Newton boosting with a Walsh (interaction-order) prior on the leaf values.

A depth-d oblivious tree is a function of d split bits, i.e. a function v on the hypercube {0,1}^d. Write it in
the Walsh basis, v(s) = sum_S a_S chi_S(s), chi_S(s) = (-1)^{|S & s|}; a_S with |S| = k is the k-way interaction
of the d splits. The usual leaf penalty lam * sum_s v_s^2 = lam * 2^d * sum_S a_S^2 treats every order alike.
Here the penalty is lam * 2^d * sum_S rho^{-|S|} a_S^2, i.e. the Gaussian prior a_S ~ N(0, tau^2 rho^|S|), whose
covariance on the leaves is the Hamming kernel K(s, s') prop. to (1 + rho)^{d - h} (1 - rho)^h, h = Hamming(s, s').
rho = 1 is the ordinary penalty (identical to the engine's leaves); rho < 1 shrinks high-order interactions more
and lets neighbouring leaves (one split apart) share data. The penalty does not depend on the order of the splits.
Leaf values solve (diag(H) + P) v = -G, P = lam * W diag(rho^{-|S|}) W / 2^d, W the Sylvester-Hadamard matrix.

Tree structure (split choice) is exactly the engine's oblivious tree (pst.boost.build_tree with c = inf); only
the leaf values change. So rho = 1 is the matched control.
"""
from __future__ import annotations

import numpy as np

from pst.boost import PSTClassifier, PSTRegressor, apply_tree, build_tree


def walsh_penalty(depth, lam, rho):
    L = 2 ** depth
    s = np.arange(L)
    W = np.array([[(-1) ** bin(a & b).count("1") for b in s] for a in s], float)
    order = np.array([bin(a).count("1") for a in s])
    return lam * (W * rho ** (-order.astype(float))[None, :]) @ W / L


class _WalshMixin:
    rho = 1.0

    def _fit(self, X, y, X_es=None, y_es=None):
        X = np.asarray(X, float)
        self.binner = type(self)._binner_cls(self.max_bins).fit(X)
        Xb = self.binner.transform(X)
        B = self.max_bins + 1
        L = 2 ** self.depth
        P = walsh_penalty(self.depth, self.l2_leaf_reg, self.rho)
        self.f0 = self._init(y)
        F = np.full(len(y), self.f0)
        Fe = np.full(len(y_es), self.f0) if X_es is not None else None
        Xbe = self.binner.transform(np.asarray(X_es, float)) if X_es is not None else None
        self.trees, self.n_dev, best, best_it, wait = [], 0, np.inf, 0, 0
        for it in range(self.max_rounds):
            g, h = self._grad(y, F)
            feats, bins, leaf0, _ = build_tree(Xb, g, h, B, self.depth, self.l2_leaf_reg, np.inf, self.min_data)
            node = apply_tree(Xb, feats, bins)
            if self.rho == 1.0:
                leaf = leaf0
            else:
                G = np.bincount(node, weights=g, minlength=L)
                H = np.bincount(node, weights=h, minlength=L)
                leaf = -np.linalg.solve(np.diag(H) + P, G)
            leaf = self.learning_rate * leaf
            self.trees.append((feats, bins, leaf))
            F += leaf[node]
            if Fe is not None:
                Fe += leaf[apply_tree(Xbe, feats, bins)]
                v = self._loss(y_es, Fe)
                if v < best - 1e-12:
                    best, best_it, wait = v, it, 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
        if Fe is not None:
            self.trees = self.trees[:best_it + 1]
        return self


from pst.boost import Binner  # noqa: E402


class WalshRegressor(_WalshMixin, PSTRegressor):
    _binner_cls = Binner

    def __init__(self, rho=1.0, **kw):
        super().__init__(c=np.inf, **kw)
        self.rho = rho


class WalshClassifier(_WalshMixin, PSTClassifier):
    _binner_cls = Binner

    def __init__(self, rho=1.0, **kw):
        super().__init__(c=np.inf, **kw)
        self.rho = rho
