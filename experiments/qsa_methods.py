"""Methods for the round-2 experiments.  Every baseline gets a small fixed grid tuned
by 3-fold CV inside the training split (grid sizes listed below); the new methods tune
their own regularisation by internal CV.  All grids were fixed before running Wave 0."""
import os

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from methods import make_method as make_round1

STRONG = ["SVM", "RandomForest", "HistGB", "XGBoost", "LightGBM", "CatBoost"]
BASELINES = ["Linear", "SVM", "RandomForest", "ExtraTrees", "HistGB", "XGBoost", "LightGBM", "CatBoost"]


def _grid(est, grid, clf, seed):
    cv = StratifiedKFold(3, shuffle=True, random_state=seed) if clf else KFold(3, shuffle=True, random_state=seed)
    return GridSearchCV(est, grid, cv=cv, scoring="neg_log_loss" if clf else "neg_mean_squared_error", n_jobs=1)


def _scaled_y(est):
    return TransformedTargetRegressor(regressor=est, transformer=StandardScaler())


def make_method(name, task, seed, d):
    clf = task == "clf"
    if name in ("SVM", "XGBoost", "LightGBM", "RandomForest"):
        # identical to round 1 except tuning on the primary metric
        est = make_round1(name, task, seed, d)
        est.scoring = "neg_log_loss" if clf else "neg_mean_squared_error"
        if name == "RandomForest":
            est.estimator.set_params(n_estimators=300)
        return est
    if name == "Linear":
        if clf:
            return _grid(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                         {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, clf, seed)
        return _scaled_y(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))))
    if name == "ExtraTrees":
        est = (ExtraTreesClassifier if clf else ExtraTreesRegressor)(n_estimators=300, random_state=seed, n_jobs=1)
        return _grid(est, {"max_features": ["sqrt", 0.5, 1.0]}, clf, seed)
    if name == "HistGB":
        est = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(
            max_iter=300, early_stopping=False, random_state=seed)
        return _grid(est, {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [7, 15, 31], "l2_regularization": [0.0, 1.0]},
                     clf, seed)
    if name == "CatBoost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        est = (CatBoostClassifier if clf else CatBoostRegressor)(iterations=500, verbose=0, random_seed=seed,
                                                                 thread_count=1, allow_writing_files=False)
        return _grid(est, {"depth": [4, 6], "learning_rate": [0.03, 0.1]}, clf, seed)
    # ---- round-1 reference
    if name == "CSAK":
        return make_round1("CSAK", task, seed, d)
    # ---- round-2 candidates
    from qsa import (LaplaceCSAKClassifier, QSGroupAdditiveClassifier, QSGroupAdditiveRegressor,
                     QSRandomPairsClassifier, QSRandomPairsRegressor)
    if name == "D1-QSGroupAdditive":
        return (QSGroupAdditiveClassifier if clf else QSGroupAdditiveRegressor)(random_state=seed)
    if name == "D2-LaplaceCSAK":
        if not clf:
            raise ValueError("D2 is classification only")
        return LaplaceCSAKClassifier(random_state=seed, cache_gb=float(os.environ.get("CSAK_CACHE_GB", "0.4")))
    if name == "D3-QSRandomPairs":
        return (QSRandomPairsClassifier if clf else QSRandomPairsRegressor)(random_state=seed)
    if name == "D4-QSPairScreen":
        from qsa.pairs import QSPairScreenClassifier, QSPairScreenRegressor
        return (QSPairScreenClassifier if task == "clf" else QSPairScreenRegressor)(random_state=seed)
    raise KeyError(name)
