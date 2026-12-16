"""Backbones are fitted on B0 only, on the B0-standardized target t. Interface: fit(X, t, mu, sigma), predict(X)
returning the standardized scale."""
import numpy as np
from sklearn.linear_model import Ridge


class RidgeBackbone:
    """The reference backbone, Ridge(alpha=1)."""
    name = "ridge"

    def fit(self, X, t, mu=0.0, sigma=1.0):
        self.m_ = Ridge(alpha=1.0).fit(X, t)
        return self

    def predict(self, X):
        return self.m_.predict(X)


class OracleBackbone:
    """Known base function b(x) in original units (mechanism tests: fixed b so the residual family is controlled)."""
    name = "oracle"

    def __init__(self, fn):
        self.fn = fn

    def fit(self, X, t, mu=0.0, sigma=1.0):
        self.mu_, self.sigma_ = float(mu), float(sigma)
        return self

    def predict(self, X):
        return (self.fn(np.asarray(X, float)) - self.mu_) / self.sigma_


class CatBoostBackbone:
    """CatBoost regressor with one of the benchmark configurations and the benchmark's inner early-stopping split
    (15% of the rows it is given, random_state=seed)."""
    name = "catboost"

    def __init__(self, cfg, seed):
        self.cfg, self.seed = dict(cfg), seed

    def fit(self, X, t, mu=0.0, sigma=1.0):
        from benchmark.plugins._common import fit_catboost, inner_split
        Xf, Xe, yf, ye = inner_split(X, t, "reg", self.seed)
        self.m_, _, self.rounds_ = fit_catboost("reg", self.seed, self.cfg, Xf, yf, Xe, ye)
        return self

    def predict(self, X):
        return np.asarray(self.m_.predict(X), float).ravel()
