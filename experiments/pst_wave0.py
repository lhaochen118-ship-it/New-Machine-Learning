"""Round 4, direction PST: Wave 0 (plan: docs/pst_plan.md).
Three variants of one engine, each tuned on the CatBoost grid of round 3b (8 configs):
  PST (c = 1, derived penalty), PST-oblivious (c = inf), PST-free (c = 0).
LightGBM and CatBoost come from results/round3b/bench.jsonl (same splits and seeds)."""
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

from evt_bench import GRIDS, load, score, split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pst import PSTClassifier, PSTRegressor  # noqa: E402

WAVE0 = ["MagicTelescope", "pol", "eye_movements", "cpu_act", "elevators", "wine_quality"]
VARIANTS = {"PST": 1.0, "PST-oblivious": np.inf, "PST-free": 0.0}


def one_job(ds, name, seed):
    warnings.filterwarnings("ignore")
    task, X, y = load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = split(task, X, y, seed)
    key = "logloss" if task == "clf" else "rmse"
    C = PSTClassifier if task == "clf" else PSTRegressor
    best, vals, t_tot = None, [], 0.0
    for i, cfg in enumerate(GRIDS["CatBoost"]):
        t0 = time.perf_counter()
        m = C(c=VARIANTS[name], random_state=seed, **cfg).fit(X_tr, y_tr)
        ft = time.perf_counter() - t0
        t_tot += ft
        v = score(task, m, X_va, y_va)[key]
        vals.append(v)
        if best is None or v < best[0]:
            best = (v, i, m, ft)
    m = best[2]
    return {"dataset": ds, "task": task, "method": name, "seed": seed, "best_cfg": best[1], "val_scores": vals,
            "fit_s_best": best[3], "fit_s_total": t_tot, "rounds": len(m.trees),
            "deviation_rate": m.deviation_rate, **score(task, m, X_te, y_te)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--datasets", default=",".join(WAVE0))
    a = ap.parse_args()
    jobs = [(ds, v, s) for ds in a.datasets.split(",") for v in VARIANTS for s in (0, 1, 2)]

    def run(job):
        try:
            r = one_job(*job)
        except Exception as e:
            r = {"dataset": job[0], "method": job[1], "seed": job[2], "error": repr(e)[:300]}
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")

    Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(j) for j in jobs)


if __name__ == "__main__":
    main()
