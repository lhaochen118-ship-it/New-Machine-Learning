"""Template for a new algorithm. Copy this file, fill in make() and the 8 configurations, then run

    python -m benchmark.evaluate --algo benchmark.plugins.my_algo:ALGORITHM

Rules that keep the comparison fair with the stored baselines:
  - exactly 8 configurations (the same tuning budget as every baseline), fixed before looking at test scores;
  - everything learned from data (scalers, encoders, early-stopping splits) must be fitted inside fit(X, y),
    i.e. on the training rows only; never read the validation or test rows;
  - use `seed` for all randomness; run single-threaded if you want train/predict times comparable;
  - classifiers: predict() returns 0/1 labels; provide predict_proba() (preferred) or decision_function()
    for ROC-AUC. Regressors: predict() returns floats.
"""
from benchmark.registry import Algorithm


class MyEstimator:
    def __init__(self, task, seed, **cfg):
        self.task, self.seed, self.cfg = task, seed, cfg

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):  # classification only
        raise NotImplementedError


def make(cfg, task, seed):
    return MyEstimator(task, seed, **cfg)


ALGORITHM = Algorithm(
    name="MyAlgo", family="...", make=make, description="...",
    grid=[dict(param=v) for v in (1, 2, 3, 4, 5, 6, 7, 8)])
