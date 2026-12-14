"""Evidence-averaged Newton boosting (directions E1 = soft, E2 = prune; hard = ablation)."""
from __future__ import annotations

import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .binning import Binner
from .leafmodels import TaylorGaussian
from .tree import EvidenceTree


def _loss_grad_hess(kind, F, Y):
    if kind == "squared":
        R = F - Y
        return 0.5 * np.mean(R ** 2), R, np.ones_like(R)
    if kind == "logistic":
        p = expit(F)
        loss = np.mean(np.logaddexp(0.0, F) - Y * F)
        return loss, p - Y, np.maximum(p * (1 - p), 1e-6)
    P = softmax(F, axis=1)
    loss = -np.mean(np.sum(Y * np.log(np.clip(P, 1e-15, 1)), 1))
    return loss, P - Y, np.maximum(P * (1 - P), 1e-6)


class _EvidenceBoost(BaseEstimator):
    def __init__(self, mode="soft", learning_rate=0.1, max_rounds=1000, patience=30, max_depth=6, min_leaf=5,
                 lam=1.0, max_bins=64, validation_fraction=0.15, split_rule="bf", temperature="val",
                 refit_soft=True, soft_scope="cut", random_state=None):
        self.mode = mode
        self.learning_rate = learning_rate
        self.max_rounds = max_rounds
        self.patience = patience
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.lam = lam
        self.max_bins = max_bins
        self.validation_fraction = validation_fraction
        self.split_rule = split_rule
        self.temperature = temperature
        self.refit_soft = refit_soft
        self.soft_scope = soft_scope
        self.random_state = random_state

    def _fit(self, X, Y, kind, strat):
        tr, va = train_test_split(np.arange(len(X)), test_size=self.validation_fraction,
                                  random_state=self.random_state, stratify=strat)
        self.binner_ = Binner(self.max_bins).fit(X[tr])
        Xb = self.binner_.transform(X)
        nb = self.binner_.n_bins_
        K = Y.shape[1]
        if kind == "squared":
            f0 = Y[tr].mean(0)
        elif kind == "logistic":
            m = np.clip(Y[tr].mean(0), 1e-6, 1 - 1e-6)
            f0 = np.log(m / (1 - m))
        else:
            f0 = np.log(np.clip(Y[tr].mean(0), 1e-6, None))
        F = np.tile(f0, (len(X), 1))
        self.f0_, self.kind_ = f0, kind
        trees, best, best_t, hist = [], np.inf, 0, []
        beta = 1.0
        for t in range(self.max_rounds):
            _, G, Hs = _loss_grad_hess(kind, F[tr], Y[tr])
            if kind == "squared" and self.temperature == "val":  # temperature = 1 / noise variance, estimated on the validation rows
                beta = 1.0 / max(np.mean((F[va] - Y[va]) ** 2), 1e-3)
            round_trees = []
            for k in range(K):
                S = np.column_stack([G[:, k], Hs[:, k]])
                tree = EvidenceTree(TaylorGaussian(self.lam, beta), self.max_depth, self.min_leaf,
                                    split_rule=self.split_rule, soft_scope=self.soft_scope)
                tree.fit(Xb[tr], S, nb)
                if self.mode == "soft" and self.refit_soft:
                    tree.refit_leaves(Xb[tr], S)
                F[:, k] += self.learning_rate * tree.predict(Xb, self.mode)[:, 0]
                round_trees.append(tree)
            trees.append(round_trees)
            vl = _loss_grad_hess(kind, F[va], Y[va])[0]
            hist.append(vl)
            if vl < best - 1e-12:
                best, best_t = vl, t + 1
            elif t + 1 - best_t >= self.patience:
                break
        self.trees_ = trees[:best_t]
        self.n_rounds_ = best_t
        self.val_curve_ = np.array(hist)
        return self

    def _raw(self, X):
        check_is_fitted(self, "trees_")
        Xb = self.binner_.transform(check_array(X, ensure_all_finite="allow-nan"))
        F = np.tile(self.f0_, (len(Xb), 1))
        for rt in self.trees_:
            for k, tree in enumerate(rt):
                F[:, k] += self.learning_rate * tree.predict(Xb, self.mode)[:, 0]
        return F


class EvidenceBoostRegressor(RegressorMixin, _EvidenceBoost):
    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True, ensure_all_finite="allow-nan")
        self.mu_, self.sd_ = float(np.mean(y)), float(np.std(y)) + 1e-12
        return self._fit(X, ((y - self.mu_) / self.sd_)[:, None], "squared", None)

    def predict(self, X):
        return self._raw(X)[:, 0] * self.sd_ + self.mu_


class EvidenceBoostClassifier(ClassifierMixin, _EvidenceBoost):
    def fit(self, X, y):
        X, y = check_X_y(X, y, ensure_all_finite="allow-nan")
        self.le_ = LabelEncoder().fit(y)
        yi = self.le_.transform(y)
        self.classes_ = self.le_.classes_
        K = len(self.classes_)
        if K == 2:
            return self._fit(X, yi[:, None].astype(float), "logistic", yi)
        return self._fit(X, np.eye(K)[yi], "multinomial", yi)

    def predict_proba(self, X):
        F = self._raw(X)
        if self.kind_ == "logistic":
            p = expit(F[:, 0])
            return np.column_stack([1 - p, p])
        return softmax(F, axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]
