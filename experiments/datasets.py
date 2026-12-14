"""Datasets used in the smoke tests.

OpenML / UCI hosts were not reachable from the environment where these
experiments were run, so we use the real datasets bundled with scikit-learn
plus three synthetic problems whose ground truth is known.
"""
import numpy as np
from scipy import stats
from sklearn.datasets import (load_breast_cancer, load_diabetes, load_digits,
                              load_wine, make_friedman1)


def friedman1(seed, n=500):
    X, y = make_friedman1(n, n_features=10, noise=1.0, random_state=10_000 + seed)
    return X, y


def mixed_smoothness(seed, n=600):
    """Target mixing a jump, a smooth periodic effect, a jump x slope interaction and a
    linear trend, defined on the quantile scale of features with very different
    (heavy-tailed, skewed, discrete) marginals; 3 irrelevant features.

    Designed to test the hypothesis that per-feature learned smoothness + copula
    coordinates help on such targets.  It is NOT evidence of general superiority.
    """
    rng = np.random.default_rng(20_000 + seed)
    Z = rng.random((n, 8))  # latent quantiles
    X = np.column_stack([
        stats.lognorm(s=1.5).ppf(Z[:, 0]),        # skewed
        Z[:, 1],                                   # uniform
        stats.expon().ppf(Z[:, 2]),                # skewed
        stats.norm().ppf(Z[:, 3]),                 # normal
        stats.t(df=2).ppf(Z[:, 4]),                # very heavy tails
        stats.norm().ppf(Z[:, 5]),                 # irrelevant
        stats.lognorm(s=1.0).ppf(Z[:, 6]),         # irrelevant
        (Z[:, 7] > 0.5).astype(float),             # irrelevant, binary
    ])
    f = (1.5 * (Z[:, 0] > 0.5) + 2.0 * np.sin(2 * np.pi * Z[:, 1])
         + 3.0 * Z[:, 2] * (Z[:, 3] > 0.7) + 1.0 * Z[:, 4])
    return X, f + 0.5 * rng.standard_normal(n)


def _load(loader):
    def f(seed):
        return loader(return_X_y=True)
    return f


DATASETS = {
    # name: (task, loader(seed) -> X, y)
    "breast_cancer": ("clf", _load(load_breast_cancer)),
    "wine": ("clf", _load(load_wine)),
    "digits": ("clf", _load(load_digits)),
    "diabetes": ("reg", _load(load_diabetes)),
    "friedman1": ("reg", friedman1),
    "mixed_smoothness": ("reg", mixed_smoothness),
}
