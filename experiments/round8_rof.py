"""Round 8, ROF-GP Wave 0 (docs/round8_plan.md, pushed before this ran).

Arms (same GP machinery, type-II ML on 1000 training rows, final posterior on all training rows, val/test untouched):
  ROF  rank space, orders 0..8      RAW  min-max raw space, orders 0..8
  ADD  rank space, orders 0..1      RBF  ARD squared-exponential on standardised raw features
14 datasets x seeds 0-2, benchmark v1.0 split, fit on train, error on test (1-accuracy or 1-R^2).
    OMP_NUM_THREADS=1 python experiments/round8_rof.py
"""
import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from benchmark import protocol as P  # noqa: E402
from rofgp.core import ROFGP  # noqa: E402

ARMS = {"ROF": dict(kind="rof", space="rank", R=8), "RAW": dict(kind="rof", space="raw", R=8),
        "ADD": dict(kind="rof", space="rank", R=1), "RBF": dict(kind="rbf")}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "round8_rof", "wave0.jsonl")


def run(name, seed, arm):
    task, X, y, _ = P.load(name)
    Xtr, ytr, Xva, yva, Xte, yte = P.split(task, X, y, seed)
    t0 = time.time()
    m = ROFGP(task=task, m_fit=1000, maxiter=60, seed=seed, **ARMS[arm]).fit(Xtr, ytr)
    t1 = time.time()
    p = m.predict(Xte)
    err = float(np.mean(p != yte)) if task == "clf" else float(np.mean((yte - p) ** 2) / np.var(yte))
    return dict(dataset=name, seed=seed, arm=arm, task=task, err=err, fit_s=round(t1 - t0, 1),
                pred_s=round(time.time() - t1, 1), nll=m.nll_, hyper=m.hyper(), n_train=len(ytr), d=X.shape[1])


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l)
            done.add((r["dataset"], r["seed"], r["arm"]))
    jobs = [(n, s, a) for s in (0, 1, 2) for n in P.DATASETS for a in ARMS if (n, s, a) not in done]
    with open(OUT, "a") as f:
        for r in Parallel(n_jobs=4, return_as="generator_unordered")(delayed(run)(*j) for j in jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["dataset"], r["seed"], r["arm"], round(r["err"], 4), r["fit_s"], flush=True)
