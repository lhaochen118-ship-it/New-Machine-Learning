"""Helpers shared by the EGA, MCX and WOS plug-ins.

Everything here only touches the training rows handed to `fit`. The inner early-stopping split is the same one
the CatBoost baseline uses (15% of the training rows, `random_state=seed`, stratified for classification), so the
benchmark validation split is used only by `benchmark.run` to pick one of the 8 configurations.
"""
import hashlib

import numpy as np
from sklearn.model_selection import train_test_split

from benchmark.baselines import ES_FRAC, ES_PATIENCE, ES_ROUNDS

CATBOOST_GRID = [dict(learning_rate=a, depth=b, l2_leaf_reg=c) for a, b, c in
                 [(0.1, 6, 3), (0.05, 6, 3), (0.1, 4, 3), (0.1, 8, 3), (0.1, 6, 1), (0.1, 6, 10), (0.05, 8, 10),
                  (0.03, 6, 3)]]


def inner_split(X, y, task, seed):
    """(X_fit, X_es, y_fit, y_es): the inner early-stopping split of the training rows."""
    return train_test_split(X, y, test_size=ES_FRAC, random_state=seed, stratify=y if task == "clf" else None)


def catboost(task, seed, cfg, **extra):
    from catboost import CatBoostClassifier, CatBoostRegressor
    return (CatBoostClassifier if task == "clf" else CatBoostRegressor)(
        iterations=ES_ROUNDS, verbose=0, random_seed=seed, thread_count=1, allow_writing_files=False, **cfg, **extra)


def fit_catboost(task, seed, cfg, Xf, yf, Xe, ye, **extra):
    """CatBoost with early stopping on (Xe, ye). Returns (model, inner loss: Logloss or RMSE, rounds)."""
    m = catboost(task, seed, cfg, **extra)
    m.fit(Xf, yf, eval_set=(Xe, ye), early_stopping_rounds=ES_PATIENCE)
    loss = list(m.get_best_score()["validation"].values())[0]
    return m, float(loss), int(m.get_best_iteration()) + 1


def raw(model, X):
    """Raw model output: log-odds for classification, the prediction for regression."""
    return np.asarray(model.predict(X, prediction_type="RawFormulaVal"), float).ravel()


def fingerprint(*arrays, extra=""):
    h = hashlib.sha1(extra.encode())
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def standardiser(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return mu, sd
