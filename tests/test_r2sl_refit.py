import numpy as np

from r2sl.refit import cv_gamma


def test_cv_gamma_picks_zero_on_noise_and_positive_on_signal():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(600, 4))
    folds = [(np.setdiff1d(np.arange(600), te), te) for te in np.array_split(np.arange(600), 5)]
    g0, _, _ = cv_gamma(Z, rng.normal(size=600), folds)
    g1, l1, l0 = cv_gamma(Z, Z @ np.array([1., -1, .5, 0]) + .3 * rng.normal(size=600), folds)
    assert g0 == 0.0 and g1 == 1.0 and l1 < l0
