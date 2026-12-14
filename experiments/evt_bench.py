"""Round 3b: E1 vs tuned baselines on the 14 Grinsztajn numerical datasets.
Protocol in docs/evt_benchmark_plan.md (pre-registered).  Every method gets exactly 8
configurations, selected on a validation split; test score of the selected fit is reported.
Data: data/grinsztajn/{clf_num,reg_num}/<name>.csv (git-ignored; see the plan for the source)."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data", "grinsztajn")
CLF = ["electricity", "MagicTelescope", "house_16H", "pol", "credit", "eye_movements", "california"]
REG = ["cpu_act", "elevators", "Ailerons", "houses", "wine_quality", "Bike_Sharing_Demand", "diamonds"]
METHODS = ["E1-EvBoostSoft", "E1-hard", "XGBoost", "LightGBM", "CatBoost", "HistGB", "RandomForest", "ExtraTrees",
           "Linear"]
STRONG = ["XGBoost", "LightGBM", "CatBoost", "HistGB", "RandomForest"]
ES = dict(max_rounds=1000, patience=30, frac=0.15)

# ---- the 8 configurations of every method (fixed before any run) ----
E1_GRID = [dict(learning_rate=lr, max_depth=d, min_leaf=m, lam=l) for lr, d, m, l in
           [(0.1, 6, 20, 1), (0.05, 6, 20, 1), (0.1, 4, 20, 1), (0.1, 8, 20, 1), (0.1, 6, 5, 1), (0.1, 6, 50, 1),
            (0.1, 6, 20, 10), (0.05, 8, 50, 10)]]
GRIDS = {
    "E1-EvBoostSoft": E1_GRID,
    "E1-hard": E1_GRID,
    "XGBoost": [dict(learning_rate=a, max_depth=b, min_child_weight=c, reg_lambda=e) for a, b, c, e in
                [(0.1, 6, 1, 1), (0.05, 6, 1, 1), (0.1, 4, 1, 1), (0.1, 8, 1, 1), (0.1, 6, 5, 1), (0.1, 6, 1, 10),
                 (0.05, 8, 5, 10), (0.1, 6, 10, 1)]],
    "LightGBM": [dict(learning_rate=a, num_leaves=b, min_child_samples=c, reg_lambda=e) for a, b, c, e in
                 [(0.1, 31, 20, 0), (0.05, 31, 20, 0), (0.1, 15, 20, 0), (0.1, 63, 20, 0), (0.1, 31, 5, 0),
                  (0.1, 31, 50, 0), (0.1, 31, 20, 10), (0.05, 63, 50, 10)]],
    "CatBoost": [dict(learning_rate=a, depth=b, l2_leaf_reg=c) for a, b, c in
                 [(0.1, 6, 3), (0.05, 6, 3), (0.1, 4, 3), (0.1, 8, 3), (0.1, 6, 1), (0.1, 6, 10), (0.05, 8, 10),
                  (0.03, 6, 3)]],
    "HistGB": [dict(learning_rate=a, max_leaf_nodes=b, l2_regularization=c) for a, b, c in
               [(0.1, 31, 0.0), (0.05, 31, 0.0), (0.1, 15, 0.0), (0.1, 63, 0.0), (0.1, 31, 1.0), (0.05, 63, 1.0),
                (0.1, 15, 1.0), (0.05, 15, 0.0)]],
    "RandomForest": [dict(max_features=a, min_samples_leaf=b) for a, b in
                     [("sqrt", 1), ("sqrt", 5), (0.5, 1), (0.5, 5), (1.0, 1), (1.0, 5), ("sqrt", 2), (0.33, 1)]],
    "ExtraTrees": [dict(max_features=a, min_samples_leaf=b) for a, b in
                   [("sqrt", 1), ("sqrt", 5), (0.5, 1), (0.5, 5), (1.0, 1), (1.0, 5), ("sqrt", 2), (0.33, 1)]],
    "Linear": [dict(C=c) for c in np.logspace(-3, 4, 8)],
}


def load(name):
    task = "clf" if name in CLF else "reg"
    d = pd.read_csv(os.path.join(DATA, task + "_num", name + ".csv"))
    X = d.iloc[:, :-1].to_numpy(float)
    y = d.iloc[:, -1]
    y = pd.factorize(y, sort=True)[0] if task == "clf" else y.to_numpy(float)
    return task, X, y


def split(task, X, y, seed):
    N = len(y)
    n_tr, n_va = int(min(5000, 0.6 * N)), int(min(2500, 0.2 * N))
    n_te = int(min(5000, N - n_tr - n_va))
    strat = y if task == "clf" else None
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, train_size=n_tr, random_state=seed, stratify=strat)
    strat = y_rest if task == "clf" else None
    X_va, X_rest, y_va, y_rest = train_test_split(X_rest, y_rest, train_size=n_va, random_state=seed, stratify=strat)
    if n_te < len(y_rest):
        strat = y_rest if task == "clf" else None
        X_te, _, y_te, _ = train_test_split(X_rest, y_rest, train_size=n_te, random_state=seed, stratify=strat)
    else:
        X_te, y_te = X_rest, y_rest
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def es_split(task, X, y, seed):
    return train_test_split(X, y, test_size=ES["frac"], random_state=seed, stratify=y if task == "clf" else None)


def fit_one(method, cfg, task, X, y, seed):
    clf = task == "clf"
    if method.startswith("E1"):
        from evtrees import EvidenceBoostClassifier, EvidenceBoostRegressor
        mode = "soft" if method == "E1-EvBoostSoft" else "hard"
        C = EvidenceBoostClassifier if clf else EvidenceBoostRegressor
        return C(mode=mode, refit_soft=(mode == "soft"), max_rounds=ES["max_rounds"], patience=ES["patience"],
                 validation_fraction=ES["frac"], max_bins=64, split_rule="always", temperature="val",
                 soft_scope="cut", random_state=seed, **cfg).fit(X, y)
    if method == "HistGB":
        from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
        return (HC if clf else HR)(max_iter=ES["max_rounds"], early_stopping=True, validation_fraction=ES["frac"],
                                   n_iter_no_change=ES["patience"], random_state=seed, **cfg).fit(X, y)
    if method in ("XGBoost", "LightGBM", "CatBoost"):
        Xf, Xe, yf, ye = es_split(task, X, y, seed)
        if method == "XGBoost":
            import xgboost as xgb
            m = (xgb.XGBClassifier if clf else xgb.XGBRegressor)(
                n_estimators=ES["max_rounds"], early_stopping_rounds=ES["patience"], tree_method="hist", n_jobs=1,
                random_state=seed, eval_metric="logloss" if clf else "rmse", **cfg)
            return m.fit(Xf, yf, eval_set=[(Xe, ye)], verbose=False)
        if method == "LightGBM":
            import lightgbm as lgb
            m = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(n_estimators=ES["max_rounds"], n_jobs=1,
                                                                    random_state=seed, verbose=-1, **cfg)
            return m.fit(Xf, yf, eval_set=[(Xe, ye)], callbacks=[lgb.early_stopping(ES["patience"], verbose=False)])
        from catboost import CatBoostClassifier, CatBoostRegressor
        m = (CatBoostClassifier if clf else CatBoostRegressor)(iterations=ES["max_rounds"], verbose=0, random_seed=seed,
                                                               thread_count=1, allow_writing_files=False, **cfg)
        return m.fit(Xf, yf, eval_set=(Xe, ye), early_stopping_rounds=ES["patience"])
    if method in ("RandomForest", "ExtraTrees"):
        from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
                                      RandomForestRegressor)
        C = {("RandomForest", True): RandomForestClassifier, ("RandomForest", False): RandomForestRegressor,
             ("ExtraTrees", True): ExtraTreesClassifier, ("ExtraTrees", False): ExtraTreesRegressor}[(method, clf)]
        return C(n_estimators=300, n_jobs=1, random_state=seed, **cfg).fit(X, y)
    if method == "Linear":
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        if clf:
            return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=5000)).fit(X, y)
        return make_pipeline(StandardScaler(), Ridge(alpha=cfg["C"])).fit(X, y)
    raise ValueError(method)


def score(task, m, X, y):
    if task == "clf":
        P = np.clip(m.predict_proba(X), 1e-15, 1)
        P = P / P.sum(1, keepdims=True)
        return {"logloss": log_loss(y, P, labels=[0, 1]), "accuracy": accuracy_score(y, P.argmax(1)),
                "auc": roc_auc_score(y, P[:, 1])}
    p = m.predict(X)
    return {"rmse": float(mean_squared_error(y, p) ** 0.5), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}


def one_job(ds, method, seed):
    warnings.filterwarnings("ignore")
    task, X, y = load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = split(task, X, y, seed)
    key = "logloss" if task == "clf" else "rmse"
    best, vals, t_tot = None, [], 0.0
    for i, cfg in enumerate(GRIDS[method]):
        t0 = time.perf_counter()
        m = fit_one(method, cfg, task, X_tr, y_tr, seed)
        ft = time.perf_counter() - t0
        t_tot += ft
        v = score(task, m, X_va, y_va)[key]
        vals.append(v)
        if best is None or v < best[0]:
            best = (v, i, m, ft)
    te = score(task, best[2], X_te, y_te)
    return {"dataset": ds, "task": task, "method": method, "seed": seed, "n_train": len(y_tr), "n_val": len(y_va),
            "n_test": len(y_te), "d": X.shape[1], "best_cfg": best[1], "val_scores": vals, "val_best": best[0],
            "fit_s_best": best[3], "fit_s_total": t_tot, **te}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--datasets", default=",".join(CLF + REG))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["dataset"], r["method"], r["seed"]))
    jobs = [(ds, m, s) for ds in a.datasets.split(",") for m in a.methods.split(",")
            for s in map(int, a.seeds.split(",")) if (ds, m, s) not in done]
    # slowest first for better packing
    order = {"E1-EvBoostSoft": 0, "CatBoost": 1, "RandomForest": 2, "E1-hard": 3}
    jobs.sort(key=lambda j: order.get(j[1], 9))
    print(f"{len(jobs)} jobs", flush=True)

    def run_and_save(job):
        try:
            r = one_job(*job)
        except Exception as e:
            r = {"dataset": job[0], "method": job[1], "seed": job[2], "error": repr(e)[:300]}
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        return r

    Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_and_save)(j) for j in jobs)


if __name__ == "__main__":
    main()
