"""Methods compared in the smoke tests.

Baselines get a small 3-fold grid search over the hyper-parameters that matter
most (chosen before seeing test results, identical for every dataset).  CSAK and
the GP baseline set their hyper-parameters by maximising the marginal
likelihood on the training data only.  No method sees the test split.
"""
import os
import warnings

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from csak import CSAKClassifier, CSAKRegressor

warnings.filterwarnings("ignore")


def _cv(task, seed):
    return (StratifiedKFold(3, shuffle=True, random_state=seed) if task == "clf"
            else KFold(3, shuffle=True, random_state=seed))


def make_method(name, task, seed, d):
    clf = task == "clf"
    cv = _cv(task, seed)
    if name.startswith("CSAK") or name.startswith("GP-RBF"):
        kw = dict(CSAK_VARIANTS[name])
        kw.setdefault("max_iter", 150)
        kw.setdefault("cache_gb", float(os.environ.get("CSAK_CACHE_GB", "0.4")))
        return (CSAKClassifier if clf else CSAKRegressor)(random_state=seed, **kw)
    if name == "SVM":
        g = 1.0 / d  # 'scale' on standardised data
        grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.1 * g, g, 10 * g]}
        if clf:
            est = make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed))
            return GridSearchCV(est, grid, cv=cv, n_jobs=1)
        grid = {k.replace("svc", "svr"): v for k, v in grid.items()}
        est = TransformedTargetRegressor(make_pipeline(StandardScaler(), SVR(epsilon=0.1)),
                                         transformer=StandardScaler())
        return GridSearchCV(est, {"regressor__" + k: v for k, v in grid.items()}, cv=cv, n_jobs=1)
    if name == "XGBoost":
        base = dict(n_estimators=400, subsample=0.8, colsample_bytree=0.8, n_jobs=1,
                    random_state=seed, verbosity=0)
        grid = {"learning_rate": [0.03, 0.1], "max_depth": [2, 4, 6]}
        est = XGBClassifier(**base) if clf else XGBRegressor(**base)
        return GridSearchCV(est, grid, cv=cv, n_jobs=1)
    if name == "LightGBM":
        base = dict(n_estimators=400, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    min_child_samples=5, n_jobs=1, random_state=seed, verbose=-1)
        grid = {"learning_rate": [0.03, 0.1], "num_leaves": [7, 15, 31]}
        est = LGBMClassifier(**base) if clf else LGBMRegressor(**base)
        return GridSearchCV(est, grid, cv=cv, n_jobs=1)
    if name == "RandomForest":
        est = (RandomForestClassifier if clf else RandomForestRegressor)(
            n_estimators=500, n_jobs=1, random_state=seed)
        return GridSearchCV(est, {"max_features": ["sqrt", 0.5, 1.0]}, cv=cv, n_jobs=1)
    raise KeyError(name)


CSAK_VARIANTS = {
    # main method (defaults)
    "CSAK": {},
    # in-package Gaussian-process baseline: ARD-RBF kernel on standardised features,
    # same marginal-likelihood fitting code -> isolates the effect of the kernel/space
    "GP-RBF": {"kernel": "rbf", "copula": False},
    # ablations
    "CSAK-no-copula": {"copula": False},
    "CSAK-stump-only": {"components": ("stump",)},
    "CSAK-smooth-only": {"components": ("linear", "hinge")},
    "CSAK-order2": {"max_order": 2},
    "CSAK-additive": {"max_order": 1},
    # added after the first ablation (not pre-registered): pick the order by evidence
    "CSAK-auto": {"max_order": "auto"},
    "GP-RBF-copula": {"kernel": "rbf", "copula": True},
    "CSAK-split-density": {"components": ("stump",), "n_bins": 4},
}
