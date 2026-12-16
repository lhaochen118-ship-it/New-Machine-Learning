"""The 10 baselines of the benchmark. Grids are fixed (8 configurations each) and were written before
any run. Every estimator runs single-threaded so that timings are comparable.

Preprocessing is inside each estimator, so it is fitted on the training rows only:
  - tree models: none (they are invariant to monotone feature transforms);
  - Linear, kNN, SVM: StandardScaler on features;
  - MLP: QuantileTransformer(normal) on features;
  - Linear, SVM and MLP regressors: the target is standardised (TransformedTargetRegressor).
Gradient-boosting libraries use early stopping on an inner 15% split of the training rows (never the
validation or test rows); max 1000 rounds, patience 30.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from .registry import Algorithm, register

ES_ROUNDS, ES_PATIENCE, ES_FRAC = 1000, 30, 0.15


def _std_target(est, task):
    return TransformedTargetRegressor(regressor=est, transformer=StandardScaler()) if task == "reg" else est


# ---------------------------------------------------------------- 1. Linear (Logistic / Ridge)
def make_linear(cfg, task, seed):
    from sklearn.linear_model import LogisticRegression, Ridge
    if task == "clf":
        return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=5000))
    return _std_target(make_pipeline(StandardScaler(), Ridge(alpha=1.0 / cfg["C"])), task)


register(Algorithm(
    "Linear", "Tuyến tính", [dict(C=float(c)) for c in np.logspace(-3, 4, 8)], make_linear,
    "LogisticRegression (phân loại) / Ridge với alpha = 1/C (hồi quy), chuẩn hoá đặc trưng.",
    {"max_iter": 5000}))


# ---------------------------------------------------------------- 2. kNN
def make_knn(cfg, task, seed):
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    return make_pipeline(StandardScaler(), (KNeighborsClassifier if task == "clf" else KNeighborsRegressor)(**cfg))


register(Algorithm(
    "kNN", "Dựa trên khoảng cách", [dict(n_neighbors=k, weights=w) for k in (5, 10, 20, 50)
                                     for w in ("uniform", "distance")], make_knn,
    "k láng giềng gần nhất, khoảng cách Euclid trên đặc trưng đã chuẩn hoá."))


# ---------------------------------------------------------------- 3. SVM (RBF kernel)
class _GammaSVM(BaseEstimator):
    """SVC / SVR with gamma = gamma_mult / n_features (features are standardised, so 1/d is sklearn's 'scale')."""

    def __init__(self, task="clf", C=1.0, gamma_mult=1.0):
        self.task, self.C, self.gamma_mult = task, C, gamma_mult

    def fit(self, X, y):
        from sklearn.svm import SVC, SVR
        g = self.gamma_mult / X.shape[1]
        svm = SVC(C=self.C, gamma=g, kernel="rbf", cache_size=500) if self.task == "clf" else \
            SVR(C=self.C, gamma=g, kernel="rbf", epsilon=0.1, cache_size=500)
        self.model_ = _std_target(make_pipeline(StandardScaler(), svm), self.task).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def decision_function(self, X):
        return self.model_.decision_function(X)


def make_svm(cfg, task, seed):
    return _GammaSVM(task=task, **cfg)


register(Algorithm(
    "SVM", "Kernel", [dict(C=c, gamma_mult=g) for c in (0.3, 1.0, 3.0, 10.0) for g in (0.5, 2.0)], make_svm,
    "SVC / SVR nhân RBF, gamma = gamma_mult / số đặc trưng. SVC không bật xác suất, nên ROC-AUC tính từ "
    "decision_function và log loss để trống.", {"kernel": "rbf", "epsilon (SVR)": 0.1}))


# ---------------------------------------------------------------- 4. MLP
def make_mlp(cfg, task, seed):
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    C = MLPClassifier if task == "clf" else MLPRegressor
    est = make_pipeline(QuantileTransformer(output_distribution="normal", random_state=seed),
                        C(early_stopping=True, max_iter=300, n_iter_no_change=20, random_state=seed, **cfg))
    return _std_target(est, task)


register(Algorithm(
    "MLP", "Mạng nơ-ron", [dict(hidden_layer_sizes=h, alpha=a) for h, a in
                          [((128, 128), 1e-4), ((128, 128), 1e-3), ((256, 256), 1e-4), ((256, 256), 1e-3),
                           ((64, 64), 1e-4), ((128,), 1e-4), ((256, 256, 256), 1e-4), ((128, 128), 1e-2)]],
    make_mlp, "Perceptron nhiều lớp (Adam, ReLU), dừng sớm trên 10% nội bộ của tập train.",
    {"max_iter": 300, "early_stopping": True, "n_iter_no_change": 20, "feature transform": "quantile-normal"}))


# ---------------------------------------------------------------- 5. Decision tree (CART)
def make_tree(cfg, task, seed):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    return (DecisionTreeClassifier if task == "clf" else DecisionTreeRegressor)(random_state=seed, **cfg)


register(Algorithm(
    "DecisionTree", "Cây quyết định", [dict(max_depth=d, min_samples_leaf=m) for d, m in
                                       [(None, 1), (None, 5), (None, 20), (None, 50), (6, 1), (8, 5), (10, 10),
                                        (12, 20)]], make_tree, "Một cây CART."))


# ---------------------------------------------------------------- 6-7. Random forest, Extra trees
FOREST_GRID = [dict(max_features=a, min_samples_leaf=b) for a, b in
               [("sqrt", 1), ("sqrt", 5), (0.5, 1), (0.5, 5), (1.0, 1), (1.0, 5), ("sqrt", 2), (0.33, 1)]]


def make_rf(cfg, task, seed):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    return (RandomForestClassifier if task == "clf" else RandomForestRegressor)(
        n_estimators=300, n_jobs=1, random_state=seed, **cfg)


def make_et(cfg, task, seed):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    return (ExtraTreesClassifier if task == "clf" else ExtraTreesRegressor)(
        n_estimators=300, n_jobs=1, random_state=seed, **cfg)


register(Algorithm("RandomForest", "Ensemble bagging", FOREST_GRID, make_rf, "Random forest, 300 cây.",
                   {"n_estimators": 300}))
register(Algorithm("ExtraTrees", "Ensemble bagging", FOREST_GRID, make_et,
                   "Extremely randomized trees, 300 cây.", {"n_estimators": 300}))


# ---------------------------------------------------------------- 8-10. Gradient boosting libraries
class _ESBoost(BaseEstimator):
    """Boosting library with early stopping on an inner split of the training rows."""

    def __init__(self, lib="xgboost", task="clf", seed=0, cfg=None):
        self.lib, self.task, self.seed, self.cfg = lib, task, seed, cfg

    def fit(self, X, y):
        clf, cfg = self.task == "clf", dict(self.cfg or {})
        Xf, Xe, yf, ye = train_test_split(X, y, test_size=ES_FRAC, random_state=self.seed,
                                          stratify=y if clf else None)
        if self.lib == "xgboost":
            import xgboost as xgb
            m = (xgb.XGBClassifier if clf else xgb.XGBRegressor)(
                n_estimators=ES_ROUNDS, early_stopping_rounds=ES_PATIENCE, tree_method="hist", n_jobs=1,
                random_state=self.seed,
                eval_metric=("mlogloss" if len(np.unique(y)) > 2 else "logloss") if clf else "rmse", **cfg)
            m.fit(Xf, yf, eval_set=[(Xe, ye)], verbose=False)
            self.rounds_ = int(m.best_iteration) + 1
        elif self.lib == "lightgbm":
            import lightgbm as lgb
            m = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(
                n_estimators=ES_ROUNDS, n_jobs=1, random_state=self.seed, verbose=-1, **cfg)
            m.fit(Xf, yf, eval_set=[(Xe, ye)], callbacks=[lgb.early_stopping(ES_PATIENCE, verbose=False)])
            self.rounds_ = int(m.best_iteration_)
        else:
            from catboost import CatBoostClassifier, CatBoostRegressor
            m = (CatBoostClassifier if clf else CatBoostRegressor)(
                iterations=ES_ROUNDS, verbose=0, random_seed=self.seed, thread_count=1,
                allow_writing_files=False, **cfg)
            m.fit(Xf, yf, eval_set=(Xe, ye), early_stopping_rounds=ES_PATIENCE)
            self.rounds_ = int(m.get_best_iteration()) + 1
        self.model_ = m
        return self

    def predict(self, X):
        p = self.model_.predict(X)
        return np.asarray(p).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def _boost(lib):
    def make(cfg, task, seed):
        return _ESBoost(lib=lib, task=task, seed=seed, cfg=cfg)
    return make


ES_PARAMS = {"max_rounds": ES_ROUNDS, "early_stopping_patience": ES_PATIENCE, "early_stopping_split": ES_FRAC}
register(Algorithm(
    "XGBoost", "Gradient boosting", [dict(learning_rate=a, max_depth=b, min_child_weight=c, reg_lambda=e) for a, b, c, e in
                                     [(0.1, 6, 1, 1), (0.05, 6, 1, 1), (0.1, 4, 1, 1), (0.1, 8, 1, 1), (0.1, 6, 5, 1),
                                      (0.1, 6, 1, 10), (0.05, 8, 5, 10), (0.1, 6, 10, 1)]],
    _boost("xgboost"), "XGBoost (tree_method=hist), cây theo độ sâu.", {**ES_PARAMS, "tree_method": "hist"}))
register(Algorithm(
    "LightGBM", "Gradient boosting", [dict(learning_rate=a, num_leaves=b, min_child_samples=c, reg_lambda=e) for a, b, c, e in
                                      [(0.1, 31, 20, 0), (0.05, 31, 20, 0), (0.1, 15, 20, 0), (0.1, 63, 20, 0),
                                       (0.1, 31, 5, 0), (0.1, 31, 50, 0), (0.1, 31, 20, 10), (0.05, 63, 50, 10)]],
    _boost("lightgbm"), "LightGBM, cây mọc theo lá (leaf-wise).", ES_PARAMS))
register(Algorithm(
    "CatBoost", "Gradient boosting", [dict(learning_rate=a, depth=b, l2_leaf_reg=c) for a, b, c in
                                      [(0.1, 6, 3), (0.05, 6, 3), (0.1, 4, 3), (0.1, 8, 3), (0.1, 6, 1), (0.1, 6, 10),
                                       (0.05, 8, 10), (0.03, 6, 3)]],
    _boost("catboost"), "CatBoost, cây đối xứng (oblivious), ordered boosting.", ES_PARAMS))

BASELINES = ["Linear", "kNN", "SVM", "MLP", "DecisionTree", "RandomForest", "ExtraTrees", "XGBoost", "LightGBM",
             "CatBoost"]


# ---------------------------------------------------------------- 11-12. Reference table extras (2026-12-16)
def make_hgb(cfg, task, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    return (HistGradientBoostingClassifier if task == "clf" else HistGradientBoostingRegressor)(
        max_iter=ES_ROUNDS, early_stopping=True, validation_fraction=ES_FRAC, n_iter_no_change=ES_PATIENCE,
        random_state=seed, **cfg)


register(Algorithm(
    "HistGB", "Gradient boosting", [dict(learning_rate=a, max_leaf_nodes=b, min_samples_leaf=c, l2_regularization=e)
                                    for a, b, c, e in
                                    [(0.1, 31, 20, 0.0), (0.05, 31, 20, 0.0), (0.1, 15, 20, 0.0), (0.1, 63, 20, 0.0),
                                     (0.1, 31, 5, 0.0), (0.1, 31, 50, 0.0), (0.1, 31, 20, 10.0), (0.05, 63, 50, 10.0)]],
    make_hgb, "HistGradientBoosting của scikit-learn, dừng sớm trên 15% nội bộ của tập train.", ES_PARAMS))


def make_dummy(cfg, task, seed):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    return DummyClassifier(strategy="prior") if task == "clf" else DummyRegressor(strategy="mean")


register(Algorithm("Dummy", "Mốc dưới", [{}] * 8, make_dummy,  # 8 identical configs: the registry needs 8
                   "Dự báo hằng số: tỉ lệ lớp của tập train (phân loại) hoặc trung bình (hồi quy). Mốc để xem một bộ "
                   "dữ liệu có tín hiệu hay không."))

REFERENCE = BASELINES + ["HistGB", "Dummy"]
