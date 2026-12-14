"""Evidence forest (direction E3): bagged evidence trees with conjugate leaves
(Dirichlet for classes, Normal-Inverse-Gamma for regression), split posterior averaging
at prediction ("soft"), or MAP routing ("hard", the ablation)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from .binning import Binner
from .leafmodels import Dirichlet, NormalInvGamma
from .tree import EvidenceTree


class _EvidenceForest(BaseEstimator):
    def __init__(self, mode="soft", n_estimators=200, max_depth=16, min_leaf=2, max_features="auto",
                 max_bins=64, split_rule="always", random_state=None):
        self.mode = mode
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.max_features = max_features
        self.max_bins = max_bins
        self.split_rule = split_rule
        self.random_state = random_state

    def _grow(self, X, S, model, mtry):
        rng = np.random.default_rng(self.random_state)
        self.binner_ = Binner(self.max_bins).fit(X)
        Xb = self.binner_.transform(X)
        nb = self.binner_.n_bins_
        n = len(X)
        self.trees_ = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, n, n)
            t = EvidenceTree(model, self.max_depth, self.min_leaf, n_features=mtry, rng=rng,
                             split_rule=self.split_rule)
            self.trees_.append(t.fit(Xb, S, nb, rows=rows))
        return self

    def _avg(self, X):
        check_is_fitted(self, "trees_")
        Xb = self.binner_.transform(check_array(X, ensure_all_finite="allow-nan"))
        return np.mean([t.predict(Xb, self.mode) for t in self.trees_], axis=0)


class EvidenceForestClassifier(ClassifierMixin, _EvidenceForest):
    def fit(self, X, y):
        X, y = check_X_y(X, y, ensure_all_finite="allow-nan")
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        K = len(self.classes_)
        S = np.eye(K)[self.le_.transform(y)]
        d = X.shape[1]
        mtry = max(1, int(np.sqrt(d))) if self.max_features == "auto" else self.max_features
        return self._grow(X, S, Dirichlet(K), mtry)

    def predict_proba(self, X):
        P = self._avg(X)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]


class EvidenceForestRegressor(RegressorMixin, _EvidenceForest):
    def fit(self, X, y):
        X, y = check_X_y(X, y, y_numeric=True, ensure_all_finite="allow-nan")
        self.mu_, self.sd_ = float(np.mean(y)), float(np.std(y)) + 1e-12
        z = (y - self.mu_) / self.sd_
        S = np.column_stack([np.ones_like(z), z, z * z])
        d = X.shape[1]
        mtry = max(1, d // 3) if self.max_features == "auto" else self.max_features
        return self._grow(X, S, NormalInvGamma(), mtry)

    def predict(self, X):
        return self._avg(X)[:, 0] * self.sd_ + self.mu_
