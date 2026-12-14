"""Round 3d: post-hoc split smoothing of the tuned CatBoost (docs/evt_smooth_catboost_plan.md)."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import json
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed

from evt_bench import CLF, GRIDS, REG, fit_one, load, score, split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from evtrees.smooth import raw_to_output, robust_scale, soft_raw_catboost  # noqa: E402

TAUS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
TEMPS = [1, 0.9, 0.8, 0.7, 0.6, 0.5, 1.2, 1.5]


class _Fixed:
    """Wraps fixed outputs so evt_bench.score can be reused."""
    def __init__(self, out, task):
        self.out, self.task = out, task

    def predict_proba(self, X):
        return self.out

    def predict(self, X):
        return self.out


def one_job(ds, seed):
    warnings.filterwarnings("ignore")
    task, X, y = load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = split(task, X, y, seed)
    key = "logloss" if task == "clf" else "rmse"
    best = None
    for i, cfg in enumerate(GRIDS["CatBoost"]):  # identical selection to round 3b
        m = fit_one("CatBoost", cfg, task, X_tr, y_tr, seed)
        v = score(task, m, X_va, y_va)[key]
        if best is None or v < best[0]:
            best = (v, i, m)
    m = best[2]
    s = robust_scale(X_tr)
    t0 = time.perf_counter()
    raw_va = {t: soft_raw_catboost(m, X_va, t * s) for t in TAUS}
    vals = [score(task, _Fixed(raw_to_output(raw_va[t], task), task), None, y_va)[key] for t in TAUS]
    tb = TAUS[int(np.argmin(vals))]
    raw_te0 = soft_raw_catboost(m, X_te, 0 * s)
    raw_te = soft_raw_catboost(m, X_te, tb * s)
    t_soft = time.perf_counter() - t0
    rows = []
    hard = score(task, _Fixed(raw_to_output(raw_te0, task), task), None, y_te)
    sm = score(task, _Fixed(raw_to_output(raw_te, task), task), None, y_te)
    base = {"dataset": ds, "task": task, "seed": seed, "cb_cfg": best[1]}
    rows.append({**base, "method": "CB-tau0-check", **hard})
    rows.append({**base, "method": "S-CatBoost", "tau": tb, "val_scores": vals, "soft_s": t_soft, **sm})
    if task == "clf":
        tv = [score(task, _Fixed(raw_to_output(c * raw_va[0], task), task), None, y_va)[key] for c in TEMPS]
        cb = TEMPS[int(np.argmin(tv))]
        rows.append({**base, "method": "T-CatBoost", "temp": cb, "val_scores": tv,
                     **score(task, _Fixed(raw_to_output(cb * raw_te0, task), task), None, y_te)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = [(ds, s) for ds in CLF + REG for s in (0, 1, 2)]

    def run(job):
        try:
            rows = one_job(*job)
        except Exception as e:
            rows = [{"dataset": job[0], "seed": job[1], "error": repr(e)[:300]}]
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(j) for j in jobs)


if __name__ == "__main__":
    main()
