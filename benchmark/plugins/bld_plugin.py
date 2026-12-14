"""BLD: convex blend of CatBoost and MLP (round 5 fallback baseline). Plan: docs/cbx_plan.md, section BLD.

    python -m benchmark.evaluate --algo benchmark.plugins.bld_plugin:BLD

fit(X, y) uses the training rows only:
  1. hold out 15% of the training rows (stratified for classification, seeded);
  2. fit the benchmark's CatBoost (inner early stopping) and the benchmark's MLP (quantile-normal features,
     sklearn early stopping) on the other 85%;
  3. pick the weight a in {0, 0.05, ..., 1} of  a * CatBoost + (1 - a) * MLP  on the held-out 15%
     (log loss of blended probabilities for classification, MSE for regression);
  4. refit both models on all training rows and keep a.
The 8 configurations pair 4 CatBoost settings from its benchmark grid with 2 MLP settings from its grid.
"""
import numpy as np
from sklearn.model_selection import train_test_split

from benchmark.baselines import ES_FRAC, _ESBoost, make_mlp
from benchmark.registry import Algorithm

A_GRID = np.linspace(0, 1, 21)


class Blend:
    def __init__(self, task, seed, cb=None, mlp=None):
        self.task, self.seed, self.cb, self.mlp = task, seed, dict(cb), dict(mlp)

    def _models(self):
        return (_ESBoost(lib="catboost", task=self.task, seed=self.seed, cfg=self.cb),
                make_mlp(self.mlp, self.task, self.seed))

    def _out(self, m, X):
        return m.predict_proba(X)[:, 1] if self.task == "clf" else np.asarray(m.predict(X), float)

    def fit(self, X, y):
        clf = self.task == "clf"
        Xf, Xh, yf, yh = train_test_split(X, y, test_size=ES_FRAC, random_state=self.seed,
                                          stratify=y if clf else None)
        c, m = self._models()
        pc, pm = self._out(c.fit(Xf, yf), Xh), self._out(m.fit(Xf, yf), Xh)

        def loss(a):
            p = a * pc + (1 - a) * pm
            if clf:
                p = np.clip(p, 1e-15, 1 - 1e-15)
                return -np.mean(yh * np.log(p) + (1 - yh) * np.log(1 - p))
            return np.mean((p - yh) ** 2)

        self.a_ = float(min(A_GRID, key=loss))
        self.cb_, self.mlp_ = self._models()
        self.cb_.fit(X, y)
        self.mlp_.fit(X, y)
        return self

    def _blend(self, X):
        return self.a_ * self._out(self.cb_, X) + (1 - self.a_) * self._out(self.mlp_, X)

    def predict(self, X):
        p = self._blend(X)
        return (p > 0.5).astype(int) if self.task == "clf" else p

    def predict_proba(self, X):
        p = np.clip(self._blend(X), 0, 1)
        return np.column_stack([1 - p, p])


def make(cfg, task, seed):
    return Blend(task, seed, **cfg)


_CB = [dict(learning_rate=a, depth=b, l2_leaf_reg=c) for a, b, c in [(0.1, 6, 3), (0.05, 6, 3), (0.1, 8, 3), (0.1, 6, 10)]]
_MLP = [dict(hidden_layer_sizes=(256, 256), alpha=1e-4), dict(hidden_layer_sizes=(128, 128), alpha=1e-3)]

BLD = Algorithm(
    name="BLD", family="Ensemble (blend)", make=make,
    description="Trộn lồi CatBoost + MLP, trọng số chọn trên 15% giữ lại của tập train, rồi huấn luyện lại trên toàn bộ train.",
    grid=[dict(cb=c, mlp=m) for c in _CB for m in _MLP])
