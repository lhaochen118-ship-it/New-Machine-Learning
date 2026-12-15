"""Round 7, RFA Wave 0 (docs/round7_plan.md, pushed before this ran).

Arms: CB (CatBoost alone), RFA (nonlinear residual features), LIN (linear residual features), PRED (the nonlinear
conditional means m_j instead of residuals). One CatBoost configuration for every arm (lr 0.1, depth 6, l2 3,
1000 rounds, early stopping on an inner 15% split, patience 30, thread_count 1).
    python experiments/round7_rfa.py synth          # synthetic checks S1 (signal in the innovation), S0 (null)
    python experiments/round7_rfa.py bench          # 14 datasets x seeds 0-2, benchmark v1.0 split, fit on train
"""
import json
import os
import sys
import time

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from benchmark import protocol as P  # noqa: E402
from rfa.core import ResidualAugmenter  # noqa: E402

ARMS = ["CB", "RFA", "LIN", "PRED"]
MODE = {"RFA": "nonlin", "LIN": "lin", "PRED": "pred"}


def cb(task, X, y, seed):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.15, random_state=seed, stratify=y if task == "clf" else None)
    M = CatBoostClassifier if task == "clf" else CatBoostRegressor
    m = M(iterations=1000, learning_rate=0.1, depth=6, l2_leaf_reg=3, random_seed=seed, verbose=0, thread_count=1,
          od_type="Iter", od_wait=30)
    m.fit(Xa, ya, eval_set=(Xb, yb), use_best_model=True)
    return m


def score(task, m, X, y):
    if task == "clf":
        p = np.clip(m.predict_proba(X)[:, 1], 1e-15, 1 - 1e-15)
        return float(np.mean((p > 0.5) != y)), float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    f = m.predict(X)
    return float(np.mean((y - f) ** 2) / np.var(y)), float(np.sqrt(np.mean((y - f) ** 2)))


def run_arm(task, Xtr, ytr, Xte, yte, arm, seed):
    t = time.perf_counter()
    if arm != "CB":
        aug = ResidualAugmenter(MODE[arm], seed=seed)
        Xtr, Xte = aug.fit_transform(Xtr), aug.transform(Xte)
    m = cb(task, Xtr, ytr, seed)
    err, sec = score(task, m, Xte, yte)
    imp = m.get_feature_importance()
    p0 = Xtr.shape[1] if arm == "CB" else Xtr.shape[1] - len(aug.cols)
    return dict(arm=arm, err=err, sec=sec, time=time.perf_counter() - t,
                new_importance=float(imp[p0:].sum() / imp.sum()) if arm != "CB" else 0.0)


def synth(kind, seed, n=3000, nte=20000):
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, (n + nte, 4))
    e = 0.3 * rng.normal(size=n + nte)
    w = np.sin(2.5 * z[:, 0]) + z[:, 1] ** 2 + e
    X = np.column_stack([z, w])
    f = np.tanh(4 * e) + 0.5 * z[:, 2] if kind == "S1" else np.tanh(2 * w) + 0.5 * z[:, 2]
    if kind == "S0b":
        f = np.tanh(2 * w) + 0.5 * z[:, 2]
    y = f + (1.0 if kind == "S0b" else 0.2) * rng.normal(size=n + nte)
    return X[:n], y[:n], X[n:], f[n:]


def job(name, seed, arm):
    if name in ("S0", "S1", "S0b"):
        Xtr, ytr, Xte, yte = synth(name, seed)
        task = "reg"
    else:
        task, X, y, _ = P.load(name)
        Xtr, ytr, _, _, Xte, yte = P.split(task, X, y, seed)
    r = run_arm(task, Xtr, ytr, Xte, yte, arm, seed)
    r.update(dataset=name, seed=seed, task=task)
    return r


if __name__ == "__main__":
    which = sys.argv[1]
    out = f"results/round7_rfa/{which}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {(r["dataset"], r["seed"], r["arm"]) for r in map(json.loads, open(out))}
    names = ["S1", "S0", "S0b"] if which == "synth" else list(P.DATASETS)
    seeds = (0, 1, 2)
    jobs = [(d, s, a) for d in names for s in seeds for a in ARMS if (d, s, a) not in done]
    from joblib import Parallel, delayed
    for r in Parallel(n_jobs=4, return_as="generator")(delayed(job)(*j) for j in jobs):
        print(json.dumps(r), flush=True)
        open(out, "a").write(json.dumps(r) + "\n")
