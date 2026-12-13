"""Shared helpers for the experiment scripts: config, splits, baselines, metrics."""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")


def load_config(path=None):
    with open(path or os.path.join(HERE, "config.json")) as fh:
        return json.load(fh)


def split(X, y, task, seed, test_size):
    """One seeded train/test split, stratified for classification."""
    strat = y if task == "classification" else None
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)


def inner_cv(task, n_splits, seed):
    """Cross-validation used only inside the training set (model selection)."""
    cls = StratifiedKFold if task == "classification" else KFold
    return cls(n_splits=n_splits, shuffle=True, random_state=seed)


# ------------------------------------------------------------------ methods
def make_cck(task, cfg, seed, **override):
    from cck import CCKClassifier, CCKRegressor

    params = dict(cfg["cck"], random_state=seed)
    params.update(override)
    return (CCKRegressor if task == "regression" else CCKClassifier)(**params)


def make_svm(task, cfg, seed, n_features):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, SVR

    grid_cfg = cfg["svm"]
    gammas = [g / n_features for g in grid_cfg["gamma_times_n_features"]]
    if task == "regression":
        pipe = make_pipeline(StandardScaler(), SVR(kernel="rbf"))
        grid = {"svr__C": grid_cfg["C"], "svr__gamma": gammas}
        search = GridSearchCV(pipe, grid, cv=inner_cv(task, grid_cfg["cv"], seed), scoring="neg_mean_squared_error", n_jobs=cfg["n_jobs"])
        return TransformedTargetRegressor(regressor=search, transformer=StandardScaler())
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=seed))
    grid = {"svc__C": grid_cfg["C"], "svc__gamma": gammas}
    return GridSearchCV(pipe, grid, cv=inner_cv(task, grid_cfg["cv"], seed), scoring="accuracy", n_jobs=cfg["n_jobs"])


class _BestOfConfigs:
    """Pick one of a few fixed configurations by inner cross-validation, then refit."""

    def __init__(self, factory, configs, task, cv, seed):
        self.factory, self.configs, self.task, self.cv, self.seed = factory, configs, task, cv, seed

    def fit(self, X, y):
        from sklearn.model_selection import cross_val_score

        scoring = "neg_mean_squared_error" if self.task == "regression" else "accuracy"
        scores = {}
        for name, params in self.configs.items():
            scores[name] = float(np.mean(cross_val_score(self.factory(**params), X, y, cv=inner_cv(self.task, self.cv, self.seed), scoring=scoring)))
        self.chosen_ = max(scores, key=scores.get)
        self.cv_scores_ = scores
        self.model_ = self.factory(**self.configs[self.chosen_]).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def make_xgboost(task, cfg, seed):
    import xgboost as xgb

    cls = xgb.XGBRegressor if task == "regression" else xgb.XGBClassifier
    return _BestOfConfigs(lambda **p: cls(random_state=seed, n_jobs=cfg["n_jobs"], **p), cfg["xgboost"]["configs"], task, cfg["xgboost"]["cv"], seed)


def make_lightgbm(task, cfg, seed):
    import lightgbm as lgb

    cls = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
    return _BestOfConfigs(lambda **p: cls(random_state=seed, n_jobs=cfg["n_jobs"], verbose=-1, **p), cfg["lightgbm"]["configs"], task, cfg["lightgbm"]["cv"], seed)


def make_random_forest(task, cfg, seed):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
    return cls(n_estimators=cfg["random_forest"]["n_estimators"], random_state=seed, n_jobs=cfg["n_jobs"])


# ------------------------------------------------------------------ scoring
def evaluate(model, Xtr, ytr, Xte, yte, task):
    """Fit, predict and score.  Regression: RMSE divided by the standard
    deviation of the training targets (nRMSE, lower is better).
    Classification: test error rate (lower is better)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        t1 = time.perf_counter()
        pred = model.predict(Xte)
        t2 = time.perf_counter()
    if task == "regression":
        score = float(np.sqrt(np.mean((np.asarray(pred, dtype=float) - yte) ** 2)) / np.std(ytr))
    else:
        score = float(np.mean(np.asarray(pred) != yte))
    return {"score": score, "fit_seconds": t1 - t0, "predict_seconds": t2 - t1}


def save_json(obj, name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    return path


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
