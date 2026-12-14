"""The fixed benchmark protocol (version BENCHMARK_VERSION).

Everything that decides whether two results are comparable lives here: the 14 datasets and their
SHA-256, the split, the seeds, the tuning budget, the selection rule and the metrics. Changing any
of it means a new BENCHMARK_VERSION, and the stored baselines must be re-run for that version.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

BENCHMARK_VERSION = "1.0"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.environ.get("BENCH_DATA", os.path.join(ROOT, "data", "grinsztajn"))

# name -> (task, sub-folder, sha256 of the csv). Source: inria-soda/tabular-benchmark, clf_num / reg_num.
DATASETS = {
    "electricity": ("clf", "clf_num", "d6005007c4b1f7ba88cf91cb1f231969cce3e49c98d445338c0ab0342ead5d7e"),
    "MagicTelescope": ("clf", "clf_num", "67d05a42c20136481420e4df91722e6057a71e992b2fa83e6099a693e3d3d26e"),
    "house_16H": ("clf", "clf_num", "5e266b8534c894c805a40c413da05e02ac989a7b6d6a6b8bbeb6ca6c48e1d09c"),
    "pol": ("clf", "clf_num", "29b47a780c3b4b746dbd2f93648cfc2b20a97649fe82b2fe9ffae64e08de75b1"),
    "credit": ("clf", "clf_num", "22a759296600c39a56884dafd84eb346be018c537ff096adc8c2ae7e0520f2a9"),
    "eye_movements": ("clf", "clf_num", "46b2b7749acc21a3838b55e21df1838916b2da128fe80d05b7cbff987f3f8135"),
    "california": ("clf", "clf_num", "0aeeed42d3a451767b44c8f8af6973eb9874a58c5bbe5a3732fb526f926a35be"),
    "cpu_act": ("reg", "reg_num", "27c53365c8067ecfa273191c8b065946ec9519358d27cc753c64cee884400324"),
    "elevators": ("reg", "reg_num", "07c912ee2e9718ab0ae7783ea8751d4fa74417b7c5e90c991a66e2adcf894cb8"),
    "Ailerons": ("reg", "reg_num", "101a966b48a2bb0831a3471f1abef296661e7c5a7e031c607c2820a07eecedfe"),
    "houses": ("reg", "reg_num", "452b89f7a546bb4d714edb1174d919a0146b2812a8fe1a266a85bb225f939ce1"),
    "wine_quality": ("reg", "reg_num", "676ad3f1ff02fa4dc26d43d4af84a6dc165fd1801742f7db1ec706fcaa77acb2"),
    "Bike_Sharing_Demand": ("reg", "reg_num", "b2937bf530822ac4c64189e2e401e1e3dd11636243f7d971bac265f7402a9237"),
    "diamonds": ("reg", "reg_num", "f468dbda6e6b870180e02077e4d4b0c3c8aab82a82b2e7e20b1af268ab0351cd"),
}
CLF = [d for d, v in DATASETS.items() if v[0] == "clf"]
REG = [d for d, v in DATASETS.items() if v[0] == "reg"]

SEEDS = [0, 1, 2, 3, 4]
# split sizes: train = min(5000, 60%), validation = min(2500, 20%), test = min(5000, rest)
N_TRAIN_MAX, N_VAL_MAX, N_TEST_MAX = 5000, 2500, 5000
GRID_SIZE = 8  # every algorithm gets exactly 8 configurations

# main metric used for selection on validation and for ranking on test
MAIN = {"clf": "accuracy", "reg": "r2"}
METRICS = {
    "clf": ["accuracy", "roc_auc", "f1", "precision", "recall", "log_loss"],
    "reg": ["r2", "rmse", "mae"],
}
HIGHER_IS_BETTER = {"accuracy": True, "roc_auc": True, "f1": True, "precision": True, "recall": True,
                    "log_loss": False, "r2": True, "rmse": False, "mae": False}
METRIC_LABEL = {"accuracy": "Accuracy", "roc_auc": "ROC-AUC", "f1": "F1", "precision": "Precision",
                "recall": "Recall", "log_loss": "Log loss", "r2": "R²", "rmse": "RMSE", "mae": "MAE"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def path_of(name):
    return os.path.join(DATA_DIR, DATASETS[name][1], name + ".csv")


def verify_data(names=None):
    """Raise if any dataset file is missing or differs from the benchmark's copy."""
    bad = []
    for n in names or DATASETS:
        p = path_of(n)
        if not os.path.exists(p):
            bad.append(f"{n}: missing ({p})")
        elif sha256(p) != DATASETS[n][2]:
            bad.append(f"{n}: sha256 differs from benchmark v{BENCHMARK_VERSION}")
    if bad:
        raise RuntimeError("Data check failed:\n" + "\n".join(bad))


def load(name):
    """Returns task, X (float), y (int labels 0/1 for clf, float for reg), feature names. The last column is
    the target; every feature is numeric and there are no missing values (checked by audit)."""
    task, sub, _ = DATASETS[name]
    d = pd.read_csv(path_of(name))
    X = d.iloc[:, :-1].to_numpy(float)
    y = d.iloc[:, -1]
    y = pd.factorize(y, sort=True)[0] if task == "clf" else y.to_numpy(float)
    return task, X, y, list(d.columns[:-1])


def split(task, X, y, seed):
    """Train / validation / test split for one seed (stratified for classification)."""
    N = len(y)
    n_tr, n_va = int(min(N_TRAIN_MAX, 0.6 * N)), int(min(N_VAL_MAX, 0.2 * N))
    n_te = int(min(N_TEST_MAX, N - n_tr - n_va))
    st = y if task == "clf" else None
    X_tr, X_r, y_tr, y_r = train_test_split(X, y, train_size=n_tr, random_state=seed, stratify=st)
    st = y_r if task == "clf" else None
    X_va, X_r, y_va, y_r = train_test_split(X_r, y_r, train_size=n_va, random_state=seed, stratify=st)
    if n_te < len(y_r):
        st = y_r if task == "clf" else None
        X_te, _, y_te, _ = train_test_split(X_r, y_r, train_size=n_te, random_state=seed, stratify=st)
    else:
        X_te, y_te = X_r, y_r
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def _scores(model, X):
    """Positive-class score for ROC-AUC, and probabilities when the model has them."""
    P = None
    if hasattr(model, "predict_proba"):
        try:
            P = np.asarray(model.predict_proba(X), float)
        except Exception:  # e.g. SVC without probability=True
            P = None
    if P is not None:
        return P[:, 1], P
    return np.asarray(model.decision_function(X), float), None


def evaluate(task, model, X, y):
    """All metrics of one fitted model on one set. Prediction time is measured by the caller."""
    if task == "clf":
        pred = np.asarray(model.predict(X)).astype(int)
        s, P = _scores(model, X)
        out = {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, s),
               "f1": f1_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
               "recall": recall_score(y, pred, zero_division=0), "log_loss": float("nan")}
        if P is not None:
            P = np.clip(P, 1e-15, 1)
            out["log_loss"] = log_loss(y, P / P.sum(1, keepdims=True), labels=[0, 1])
        return {k: float(v) for k, v in out.items()}
    p = np.asarray(model.predict(X), float)
    return {"r2": float(r2_score(y, p)), "rmse": float(mean_squared_error(y, p) ** 0.5),
            "mae": float(mean_absolute_error(y, p))}


def better(metric, a, b):
    """True if value a is strictly better than b for this metric."""
    return a > b if HIGHER_IS_BETTER[metric] else a < b
