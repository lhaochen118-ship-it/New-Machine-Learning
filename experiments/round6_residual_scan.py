"""Round 6 (new-algorithm search), step 1: what structure is left after CatBoost?

For each dataset (benchmark v1.0 split, given seeds) fit CatBoost (lr 0.1, depth 6, l2 3, early stopping on an inner
15% split, as the baseline does), then measure on the test rows:
  R1  residual predictability by another family: models fitted on 5-fold out-of-fold CatBoost residuals of the
      training rows, scored as R^2 on the test residuals of the full CatBoost (kNN k=15 on quantile-normal
      features, ExtraTrees 300, MLP 128x128). Positive = structure CatBoost misses and that family sees.
  R2  heteroscedasticity (regression): Spearman between a CatBoost fit of log OOF r^2 and log test r^2.
  R3  error vs sparsity: Spearman(|test residual|, mean distance to the 15 nearest training rows).
  R4  noise floor proxy (regression): 1-NN difference estimator sigma^2 = mean (y_i - y_nn(i))^2 / 2 on train,
      reported as a fraction of CatBoost test MSE (below 1 = CatBoost is above that floor).
Exploratory diagnostics only; no gate. python experiments/round6_residual_scan.py --seeds 0 1
"""
import argparse
import json
import os
import sys

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from benchmark import protocol as P  # noqa: E402


def cb_fit(task, X, y, seed):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.15, random_state=seed, stratify=y if task == "clf" else None)
    M = CatBoostClassifier if task == "clf" else CatBoostRegressor
    m = M(iterations=1000, learning_rate=0.1, depth=6, l2_leaf_reg=3, random_seed=seed, verbose=0, thread_count=4,
          od_type="Iter", od_wait=30)
    m.fit(Xa, ya, eval_set=(Xb, yb), use_best_model=True)
    return m


def pred(task, m, X):
    return m.predict_proba(X)[:, 1] if task == "clf" else m.predict(X)


def r2(a, b):
    return 1 - np.mean((a - b) ** 2) / np.var(a)


def scan(name, seed):
    task, X, y, _ = P.load(name)
    Xtr, ytr, Xva, yva, Xte, yte = P.split(task, X, y, seed)
    Xtr, ytr = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    oof = np.empty(len(ytr))
    for a, b in KFold(5, shuffle=True, random_state=seed).split(Xtr):
        oof[b] = pred(task, cb_fit(task, Xtr[a], ytr[a], seed), Xtr[b])
    m = cb_fit(task, Xtr, ytr, seed)
    rtr, rte = ytr - oof, yte - pred(task, m, Xte)
    q = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(Xtr)), random_state=seed)
    Qtr, Qte = q.fit_transform(Xtr), q.transform(Xte)
    out = dict(dataset=name, seed=seed, task=task, n=len(ytr), p=X.shape[1])
    for k, mod in [("knn", KNeighborsRegressor(n_neighbors=15)), ("et", ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=4,
                                                                                    random_state=seed)),
                   ("mlp", MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-3, early_stopping=True, max_iter=300,
                                        random_state=seed))]:
        mod.fit(Qtr, rtr)
        out[f"R1_{k}"] = float(r2(rte, mod.predict(Qte)))
    nn = NearestNeighbors(n_neighbors=16).fit(Qtr)
    dte = nn.kneighbors(Qte, 15)[0].mean(1)
    out["R3_rho"] = float(spearmanr(np.abs(rte), dte)[0])
    if task == "reg":
        v = CatBoostRegressor(iterations=300, depth=4, learning_rate=0.05, verbose=0, random_seed=seed, thread_count=4)
        v.fit(Xtr, np.log(rtr ** 2 + 1e-12))
        out["R2_rho"] = float(spearmanr(v.predict(Xte), np.log(rte ** 2 + 1e-12))[0])
        s = np.exp(v.predict(Xte) / 2)
        out["R2_sd_ratio_q90_q10"] = float(np.quantile(s, 0.9) / np.quantile(s, 0.1))
        i = nn.kneighbors(Qtr, 2)[1][:, 1]
        out["R4_floor_frac"] = float(np.mean((ytr - ytr[i]) ** 2) / 2 / np.mean(rte ** 2))
    out["cb_test_mse"] = float(np.mean(rte ** 2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="results/round6_newalgo/residual_scan.jsonl")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = {(json.loads(l)["dataset"], json.loads(l)["seed"]) for l in open(a.out)} if os.path.exists(a.out) else set()
    for s in a.seeds:
        for d in P.DATASETS:
            if (d, s) in done:
                continue
            r = scan(d, s)
            print(json.dumps(r), flush=True)
            open(a.out, "a").write(json.dumps(r) + "\n")
