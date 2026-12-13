"""scikit-learn compatible estimators for Cut-Cone Kriging (CCK)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from . import core

__all__ = ["CCKRegressor", "CCKClassifier"]

_METRICS = ("uniform", "feature", "cut")


class _BaseCCK(BaseEstimator):
    """Shared fitting logic.

    Parameters
    ----------
    metric : {"cut", "feature", "uniform", "auto"}, default="cut"
        Family of the learned cut measure.

        * ``"cut"``: one non-negative weight per (feature, rank cell), i.e. a
          monotone piecewise-linear warp of every feature (the full method).
        * ``"feature"``: one non-negative weight per feature (``n_bins = 1``).
        * ``"uniform"``: no learning; l1 distance between rank coordinates.
        * ``"auto"``: choose among the three by K-fold cross-validation in
          which the measure is re-learned inside every fold.
    n_bins : int, default=8
        Number of rank cells per feature for ``metric="cut"``.
    n_neighbors : int, default=12
        Neighbours per point used to form the near pairs.
    n_rounds : int, default=4
        Rounds of the damped fixed-point iteration.
    damping : bool, default=True
        Average the new and the previous measure in every round after the first.
    pairs : {"near", "random"}, default="near"
        ``"random"`` is only meant for ablations.
    cv : int, default=3
        Folds used by ``metric="auto"``.
    calibration_points : int, default=1500
        Leave-one-out calibration of ``(ell, nugget)`` uses at most this many
        training points (a random subset beyond it).
    max_points : int, default=4000
        Kriging uses at most this many training points (random subset beyond).
    random_state : int, default=0
    """

    def __init__(
        self,
        metric="cut",
        n_bins=8,
        n_neighbors=12,
        n_rounds=4,
        damping=True,
        pairs="near",
        cv=3,
        calibration_points=1500,
        max_points=4000,
        random_state=0,
    ):
        self.metric = metric
        self.n_bins = n_bins
        self.n_neighbors = n_neighbors
        self.n_rounds = n_rounds
        self.damping = damping
        self.pairs = pairs
        self.cv = cv
        self.calibration_points = calibration_points
        self.max_points = max_points
        self.random_state = random_state

    # ------------------------------------------------------------ internals
    def _learn(self, X, Y, metric, rng):
        """Return ``(quantizer, g, info)`` for one metric family."""
        if metric not in _METRICS:
            raise ValueError(f"unknown metric {metric!r}")
        q = core.RankQuantizer(self.n_bins if metric == "cut" else 1).fit(X)
        bins = q.bins_
        if metric == "uniform" or q.n_cuts_ == 0:
            g = np.concatenate([np.full(B, 1.0 / B) for B in bins if B > 0]) if q.n_cuts_ else np.zeros(0)
            return q, g, {"history": [], "nugget": 0.0, "learned": False}
        g, info = core.learn_cut_measure(
            q.transform(X),
            Y,
            bins,
            n_neighbors=self.n_neighbors,
            n_rounds=self.n_rounds,
            damping=self.damping,
            pairs=self.pairs,
            rng=rng,
        )
        return q, g, info

    def _choose_metric(self, X, Y, rng):
        """K-fold cross-validation over the metric families (honest: the
        measure is re-learned on the training part of every fold)."""
        n = X.shape[0]
        if n > self.calibration_points:
            idx = rng.choice(n, size=self.calibration_points, replace=False)
            X, Y = X[idx], Y[idx]
            n = X.shape[0]
        folds = np.array_split(rng.permutation(n), int(self.cv))
        scores = {m: {} for m in _METRICS}
        for fold in folds:
            mask = np.ones(n, dtype=bool)
            mask[fold] = False
            Xtr, Ytr, Xte, Yte = X[mask], Y[mask], X[fold], Y[fold]
            for m in _METRICS:
                q, g, _ = self._learn(Xtr, Ytr, m, rng)
                Utr = core.warp(q.transform(Xtr), g, q.bins_)
                Ute = core.warp(q.transform(Xte), g, q.bins_)
                Dtr = core.cut_distance(Utr, Utr)
                med = core.median_distance(Dtr)
                table = core.kriging_holdout_table(
                    Dtr, Ytr, core.cut_distance(Ute, Utr), Yte, [med * c for c in core.DEFAULT_ELL_COARSE], core.DEFAULT_NUGGETS
                )
                for (ell, nugget), sse in table.items():
                    key = (round(ell / med, 6), nugget)
                    scores[m][key] = scores[m].get(key, 0.0) + sse
        cv_mse = {m: min(scores[m].values()) / (n * Y.shape[1]) for m in _METRICS}
        # ties and near-ties go to the simpler family (listed first)
        best = min(_METRICS, key=lambda m: (round(cv_mse[m], 12), _METRICS.index(m)))
        return best, cv_mse

    def _fit(self, X, Y):
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        if n > self.max_points:
            keep = np.sort(rng.choice(n, size=self.max_points, replace=False))
            X, Y = X[keep], Y[keep]
            n = X.shape[0]
        self.cv_scores_ = None
        metric = self.metric
        if metric == "auto":
            metric, self.cv_scores_ = self._choose_metric(X, Y, rng)
        self.metric_ = metric
        q, g, info = self._learn(X, Y, metric, rng)
        self.quantizer_ = q
        self.cut_weights_ = g
        self.learn_info_ = info
        U = core.warp(q.transform(X), g, q.bins_)
        D = core.cut_distance(U, U)
        if n > self.calibration_points:
            sub = np.sort(rng.choice(n, size=self.calibration_points, replace=False))
            ell, nugget, mse = core.calibrate_loo(D[np.ix_(sub, sub)], Y[sub])
        else:
            ell, nugget, mse = core.calibrate_loo(D, Y)
        self.ell_, self.nugget_, self.loo_mse_ = ell, nugget, mse
        self.mu_, self.alpha_ = core.kriging_fit(D, Y, ell, nugget)
        self.U_train_ = U
        mass = np.array([g[q.offsets_[j] : q.offsets_[j + 1]].sum() for j in range(X.shape[1])])
        self.feature_importances_ = mass / mass.sum() if mass.sum() > 0 else mass
        self.n_features_in_ = X.shape[1]
        return self

    def _raw_predict(self, X):
        check_is_fitted(self, "alpha_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        out = np.empty((X.shape[0], self.alpha_.shape[1]))
        for start in range(0, X.shape[0], 2048):
            sl = slice(start, start + 2048)
            Dx = core.cut_distance(self.transform(X[sl]), self.U_train_)
            out[sl] = core.kriging_predict(Dx, self.ell_, self.mu_, self.alpha_)
        return out

    # --------------------------------------------------------------- public
    def transform(self, X):
        """Warped coordinates ``u(x)``; the cut distance is their l1 distance."""
        check_is_fitted(self, "quantizer_")
        X = np.asarray(X, dtype=float)
        return core.warp(self.quantizer_.transform(X), self.cut_weights_, self.quantizer_.bins_)


class CCKRegressor(RegressorMixin, _BaseCCK):
    """Cut-Cone Kriging regressor (single or multi-output)."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float, multi_output=True, y_numeric=True)
        self._y_1d = y.ndim == 1
        Y = y[:, None] if self._y_1d else y
        self._y_scale = float(Y.std()) or 1.0  # only for conditioning; the predictor is equivariant
        return self._fit(X, Y / self._y_scale)

    def predict(self, X):
        out = self._raw_predict(X) * self._y_scale
        return out[:, 0] if self._y_1d else out


class CCKClassifier(ClassifierMixin, _BaseCCK):
    """Cut-Cone Kriging classifier: kriging of the one-hot label vector."""

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float)
        self.classes_, codes = np.unique(y, return_inverse=True)
        Y = np.zeros((X.shape[0], self.classes_.size))
        Y[np.arange(X.shape[0]), codes] = 1.0
        return self._fit(X, Y)

    def decision_function(self, X):
        return self._raw_predict(X)

    def predict_proba(self, X):
        P = np.clip(self._raw_predict(X), 0.0, None)
        s = P.sum(axis=1, keepdims=True)
        return np.where(s > 0, P / np.where(s > 0, s, 1.0), 1.0 / P.shape[1])

    def predict(self, X):
        return self.classes_[np.argmax(self._raw_predict(X), axis=1)]
