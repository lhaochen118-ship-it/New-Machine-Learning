"""Plug-in example: PST (Partially Shared-split Trees, pst/boost.py) on the benchmark.

    python -m benchmark.evaluate --algo benchmark.plugins.pst_plugin:PST

The grid is the CatBoost grid (8 configurations), as in the earlier PST rounds, so PST gets the same tuning
budget as every baseline. PST does its own early stopping on 15% of the training rows.
"""
from benchmark.baselines import BASELINES  # noqa: F401  (keeps the registry import order simple)
from benchmark.registry import Algorithm


def make_pst(cfg, task, seed):
    from pst import PSTClassifier, PSTRegressor
    return (PSTClassifier if task == "clf" else PSTRegressor)(c=1.0, random_state=seed, **cfg)


PST = Algorithm(
    name="PST", family="Gradient boosting (mới)",
    grid=[dict(learning_rate=a, depth=b, l2_leaf_reg=c) for a, b, c in
          [(0.1, 6, 3), (0.05, 6, 3), (0.1, 4, 3), (0.1, 8, 3), (0.1, 6, 1), (0.1, 6, 10), (0.05, 8, 10), (0.03, 6, 3)]],
    make=make_pst, description="Newton boosting, cây chia sẻ một phần phép tách (c = 1).",
    fixed_params={"c": 1.0, "max_bins": 128, "max_rounds": 1000, "patience": 30, "validation_fraction": 0.15})
