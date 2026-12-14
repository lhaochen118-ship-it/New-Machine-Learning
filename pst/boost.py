"""Newton gradient boosting with partially shared-split trees (PST).

Every level of a depth-d tree picks one shared split (feature, bin) by the gain summed over all
nodes of that level, exactly as an oblivious (symmetric) tree does. A node may replace the shared
split by its own best split only if

    gain_own - gain_shared  >  c * sigma2_node * 2 * log(K_node),

where sigma2_node = Var(g) / mean(h) over the node's rows is the null scale of a Newton gain
(a fixed split's gain is about sigma2 * chi2_1 under no signal), K_node is the number of valid
candidate splits at the node and 2 log K is the approximate expected maximum of K chi2_1 draws.
So a node deviates only when its own split beats the shared one by more than the optimism of
taking the best of K candidates.

c = 1 is PST (the derived, untuned penalty); c = inf gives an oblivious tree; c = 0 gives a free
depth-wise tree. All three variants share the same engine, binning, leaves and regularisation.
"""
from __future__ import annotations

import numpy as np


class Binner:
    def __init__(self, max_bins=128):
        self.max_bins = max_bins

    def fit(self, X):
        self.edges = []
        for x in X.T:
            q = np.unique(np.quantile(x, np.linspace(0, 1, self.max_bins + 1)[1:-1]))
            self.edges.append(q)
        return self

    def transform(self, X):
        return np.column_stack([np.searchsorted(e, x, side="left") for e, x in zip(self.edges, X.T)]).astype(np.int32)


def build_tree(Xb, g, h, B, depth, lam, c, min_data):
    """Returns (feat[levels][nodes], bin[levels][nodes], leaf_value[2**depth], n_deviations)."""
    n, F = Xb.shape
    node = np.zeros(n, dtype=np.int64)
    feats, bins = [], []
    n_dev = 0
    base = (np.arange(F, dtype=np.int64) * B)[None, :]
    for lvl in range(depth):
        m = 2 ** lvl
        key = ((node[:, None] * F * B) + base + Xb).ravel()
        size = m * F * B
        Gh = np.bincount(key, weights=np.repeat(g, F), minlength=size).reshape(m, F, B)
        Hh = np.bincount(key, weights=np.repeat(h, F), minlength=size).reshape(m, F, B)
        Ch = np.bincount(key, minlength=size).reshape(m, F, B)
        GL, HL, CL = Gh.cumsum(2)[:, :, :-1], Hh.cumsum(2)[:, :, :-1], Ch.cumsum(2)[:, :, :-1]
        G, H, C = Gh[:, 0].sum(1), Hh[:, 0].sum(1), Ch[:, 0].sum(1)  # per node totals
        GR, HR, CR = G[:, None, None] - GL, H[:, None, None] - HL, C[:, None, None] - CL
        gain = GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - (G ** 2 / (H + lam))[:, None, None]
        pooled = gain.sum(0)
        js, bs = np.unravel_index(int(np.argmax(pooled)), pooled.shape)
        fj = np.full(m, js, dtype=np.int64)
        fb = np.full(m, bs, dtype=np.int64)
        if c != np.inf:
            valid = (CL >= min_data) & (CR >= min_data)
            own = np.where(valid, gain, -np.inf).reshape(m, -1)
            k_valid = valid.reshape(m, -1).sum(1)
            best = own.argmax(1)
            g_own = own[np.arange(m), best]
            g_sh = gain[:, js, bs]
            # null scale of a Newton gain at each node
            s1 = np.bincount(node, weights=g, minlength=m)
            s2 = np.bincount(node, weights=g * g, minlength=m)
            cnt = np.maximum(C, 1)
            var_g = np.maximum(s2 / cnt - (s1 / cnt) ** 2, 0.0)
            sigma2 = var_g / np.maximum(H / cnt, 1e-12)
            pen = c * sigma2 * 2.0 * np.log(np.maximum(k_valid, 2))
            dev = (k_valid > 0) & (g_own - g_sh > pen)
            if dev.any():
                bj, bb = np.unravel_index(best[dev], (F, B - 1))
                fj[dev], fb[dev] = bj, bb
                n_dev += int(dev.sum())
        feats.append(fj)
        bins.append(fb)
        node = 2 * node + (Xb[np.arange(n), fj[node]] > fb[node])
    L = 2 ** depth
    G = np.bincount(node, weights=g, minlength=L)
    H = np.bincount(node, weights=h, minlength=L)
    return feats, bins, -G / (H + lam), n_dev


def apply_tree(Xb, feats, bins):
    node = np.zeros(len(Xb), dtype=np.int64)
    r = np.arange(len(Xb))
    for fj, fb in zip(feats, bins):
        node = 2 * node + (Xb[r, fj[node]] > fb[node])
    return node


class _PST:
    def __init__(self, learning_rate=0.1, depth=6, l2_leaf_reg=3.0, c=1.0, min_data=20, max_bins=128,
                 max_rounds=1000, patience=30, validation_fraction=0.15, random_state=0):
        self.learning_rate, self.depth, self.l2_leaf_reg, self.c = learning_rate, depth, l2_leaf_reg, c
        self.min_data, self.max_bins, self.max_rounds, self.patience = min_data, max_bins, max_rounds, patience
        self.validation_fraction, self.random_state = validation_fraction, random_state

    def _fit(self, X, y, X_es=None, y_es=None):
        X = np.asarray(X, float)
        self.binner = Binner(self.max_bins).fit(X)
        Xb = self.binner.transform(X)
        B = self.max_bins + 1
        self.f0 = self._init(y)
        F = np.full(len(y), self.f0)
        Fe = np.full(len(y_es), self.f0) if X_es is not None else None
        Xbe = self.binner.transform(np.asarray(X_es, float)) if X_es is not None else None
        self.trees, self.n_dev, best, best_it, wait = [], 0, np.inf, 0, 0
        for it in range(self.max_rounds):
            g, h = self._grad(y, F)
            feats, bins, leaf, nd = build_tree(Xb, g, h, B, self.depth, self.l2_leaf_reg, self.c, self.min_data)
            leaf = self.learning_rate * leaf
            self.trees.append((feats, bins, leaf))
            self.n_dev += nd
            F += leaf[apply_tree(Xb, feats, bins)]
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
        self.deviation_rate = self.n_dev / max(1, len(self.trees) * (2 ** self.depth - 1))
        return self

    def raw(self, X):
        Xb = self.binner.transform(np.asarray(X, float))
        F = np.full(len(Xb), self.f0)
        for feats, bins, leaf in self.trees:
            F += leaf[apply_tree(Xb, feats, bins)]
        return F

    def fit(self, X, y):
        from sklearn.model_selection import train_test_split
        y = np.asarray(y)
        strat = y if self._clf else None
        Xf, Xe, yf, ye = train_test_split(X, y, test_size=self.validation_fraction, random_state=self.random_state,
                                          stratify=strat)
        return self._fit(Xf, yf.astype(float), Xe, ye.astype(float))


class PSTRegressor(_PST):
    _clf = False

    def _init(self, y):
        return float(np.mean(y))

    def _grad(self, y, F):
        return F - y, np.ones_like(F)

    def _loss(self, y, F):
        return float(np.mean((y - F) ** 2))

    def predict(self, X):
        return self.raw(X)


class PSTClassifier(_PST):
    """Binary classification with log loss."""
    _clf = True

    def _init(self, y):
        p = np.clip(np.mean(y), 1e-6, 1 - 1e-6)
        return float(np.log(p / (1 - p)))

    def _grad(self, y, F):
        p = 1 / (1 + np.exp(-F))
        return p - y, np.maximum(p * (1 - p), 1e-16)

    def _loss(self, y, F):
        p = np.clip(1 / (1 + np.exp(-F)), 1e-15, 1 - 1e-15)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("binary classification only")
        return super().fit(X, (np.asarray(y) == self.classes_[1]).astype(float))

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.raw(X)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.raw(X) > 0).astype(int)]
