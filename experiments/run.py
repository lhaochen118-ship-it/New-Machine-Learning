"""Run a (datasets x methods x seeds) grid and write one CSV row per run.

Usage:
  python experiments/run.py --suite main      # CSAK vs baselines (smoke test)
  python experiments/run.py --suite ablation  # CSAK ablations
  python experiments/run.py --suite robust    # feature distortion / outlier stress test
"""
import argparse
import os
import sys
import time
import tracemalloc

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from datasets import DATASETS
from methods import make_method

SEEDS = [0, 1, 2, 3, 4]
BASELINES = ["SVM", "XGBoost", "LightGBM", "RandomForest", "GP-RBF"]
SUITES = {
    "main": ([d for d in DATASETS if d != "digits"], ["CSAK"] + BASELINES),
    # digits (n_train=1257, d=64) is run separately: CSAK needs ~2.3 GB of cached
    # base kernels there, so it is run one job at a time with multithreaded BLAS
    "digits": (["digits"], ["CSAK"] + BASELINES),
    "ablation": (["breast_cancer", "wine", "diabetes", "friedman1", "mixed_smoothness"],
                 ["CSAK-no-copula", "CSAK-stump-only", "CSAK-smooth-only", "CSAK-order2",
                  "CSAK-additive", "GP-RBF-copula", "CSAK-split-density"]),
    "robust": (["friedman1", "mixed_smoothness"], ["CSAK", "SVM", "XGBoost", "LightGBM",
                                                   "RandomForest", "GP-RBF"]),
    # added after the first ablation: evidence-selected interaction order
    "auto": (["breast_cancer", "wine", "diabetes", "friedman1", "mixed_smoothness"], ["CSAK-auto"]),
}


def corrupt(X_tr, X_te, kind, seed):
    """Stress tests applied identically to train and test features."""
    if kind == "clean":
        return X_tr, X_te
    rng = np.random.default_rng(seed)
    if kind == "monotone":  # strictly increasing, very non-linear distortion
        lo = X_tr.min(0)
        g = lambda Z: np.exp(4 * (Z - lo) / (X_tr.max(0) - lo + 1e-12)) ** 2
        return g(X_tr), g(X_te)
    if kind == "outliers":  # 5% of feature entries multiplied by a large random factor
        def h(Z):
            Z = Z.copy()
            mask = rng.random(Z.shape) < 0.05
            Z[mask] = Z[mask] * rng.choice([-1, 1], mask.sum()) * 10 ** rng.uniform(1, 3, mask.sum()) + 1e-3 * mask[mask]
            return Z
        return h(X_tr), h(X_te)
    raise KeyError(kind)


def one_run(ds, method, seed, corruption="clean"):
    task, loader = DATASETS[ds]
    X, y = loader(seed)
    X = np.asarray(X, float)
    strat = y if task == "clf" else None
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=strat)
    X_tr, X_te = corrupt(X_tr, X_te, corruption, seed)
    est = make_method(method, task, seed, X.shape[1])
    tracemalloc.start()
    t0 = time.perf_counter()
    est.fit(X_tr, y_tr)
    t_fit = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    t0 = time.perf_counter()
    if task == "clf":
        P = est.predict_proba(X_te)
        pred = est.classes_[np.argmax(P, 1)]
        t_pred = time.perf_counter() - t0
        auc = (roc_auc_score(y_te, P[:, 1]) if P.shape[1] == 2
               else roc_auc_score(y_te, P, multi_class="ovr", average="macro"))
        m = {"accuracy": accuracy_score(y_te, pred), "f1_macro": f1_score(y_te, pred, average="macro"),
             "auc": auc, "logloss": log_loss(y_te, np.clip(P, 1e-15, 1), labels=est.classes_)}
    else:
        pred = est.predict(X_te)
        t_pred = time.perf_counter() - t0
        m = {"rmse": mean_squared_error(y_te, pred) ** 0.5, "mae": mean_absolute_error(y_te, pred),
             "r2": r2_score(y_te, pred)}
    return {"dataset": ds, "task": task, "method": method, "seed": seed, "corruption": corruption,
            "n_train": len(y_tr), "d": X.shape[1], "fit_s": t_fit, "predict_s": t_pred,
            "peak_mem_mb_python": peak, **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="main", choices=list(SUITES))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--methods", default=None, help="comma-separated subset of methods")
    args = ap.parse_args()
    dss, methods = SUITES[args.suite]
    if args.methods:
        methods = args.methods.split(",")
    corrs = ["clean", "monotone", "outliers"] if args.suite == "robust" else ["clean"]
    if args.suite == "robust":
        corrs = ["monotone", "outliers"]  # clean numbers come from the main suite
    jobs = [(ds, m, s, c) for ds in dss for m in methods for s in SEEDS for c in corrs]
    # longest jobs first
    jobs.sort(key=lambda j: (j[0] != "digits", not j[1].startswith(("CSAK", "GP"))))
    rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(one_run)(*j) for j in jobs)
    out = args.out or os.path.join(os.path.dirname(__file__), "..", "results", f"{args.suite}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
