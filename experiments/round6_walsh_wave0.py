"""Round 6, Walsh-prior leaves, Wave 0 (docs/round6_plan.md; plan pushed before this ran).

6 datasets (the PST-6 set) x seeds 0-2, benchmark v1.0 split, fit on the training rows (inner 15% early stopping),
one configuration (lr 0.1, l2 3, 128 bins), variants: depth 6 with rho in {1, 0.5, 0.25}; depth 8 with rho in {1, 0.5}.
rho = 1 is the matched control (identical to the oblivious PST engine).
    python experiments/round6_walsh_wave0.py
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from benchmark import protocol as P  # noqa: E402
from walsh.boost import WalshClassifier, WalshRegressor  # noqa: E402

DATASETS = ["MagicTelescope", "cpu_act", "elevators", "eye_movements", "pol", "wine_quality"]
VARIANTS = [(6, 1.0), (6, 0.5), (6, 0.25), (8, 1.0), (8, 0.5)]
OUT = "results/round6_newalgo/walsh_wave0.jsonl"


def run(d, seed, depth, rho):
    task, X, y, _ = P.load(d)
    Xtr, ytr, _, _, Xte, yte = P.split(task, X, y, seed)
    M = WalshClassifier if task == "clf" else WalshRegressor
    t = time.perf_counter()
    m = M(rho=rho, depth=depth, learning_rate=0.1, l2_leaf_reg=3.0, max_bins=128, random_state=seed).fit(Xtr, ytr)
    t = time.perf_counter() - t
    if task == "clf":
        p = np.clip(m.predict_proba(Xte)[:, 1], 1e-15, 1 - 1e-15)
        err = float(np.mean((p > 0.5) != yte))
        sec = float(-np.mean(yte * np.log(p) + (1 - yte) * np.log(1 - p)))
    else:
        f = m.predict(Xte)
        err = float(np.mean((yte - f) ** 2) / np.var(yte))
        sec = float(np.sqrt(np.mean((yte - f) ** 2)))
    return dict(dataset=d, seed=seed, task=task, depth=depth, rho=rho, err=err, sec=sec, trees=len(m.trees),
                time=t)


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l)
            done.add((r["dataset"], r["seed"], r["depth"], r["rho"]))
    from joblib import Parallel, delayed
    jobs = [(d, s, dp, rh) for d in DATASETS for s in (0, 1, 2) for dp, rh in VARIANTS if (d, s, dp, rh) not in done]
    for r in Parallel(n_jobs=4, return_as="generator")(delayed(run)(*j) for j in jobs):
        print(json.dumps(r), flush=True)
        open(OUT, "a").write(json.dumps(r) + "\n")
