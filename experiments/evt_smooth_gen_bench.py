"""Round 3e: does post-hoc split smoothing generalise to other tree models?
Plan: docs/evt_smooth_general_plan.md.  Each model is tuned exactly as in round 3b (DecisionTree has
its own 8-config grid), then smoothed with tau chosen on validation."""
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
from evtrees.smooth import raw_to_output, robust_scale  # noqa: E402
from evtrees.smooth_generic import BudgetExceeded, fit_offset, flatten, soft_predict  # noqa: E402

TAUS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
TEMPS = [1, 0.9, 0.8, 0.7, 0.6, 0.5, 1.2, 1.5]
MODELS = ["DecisionTree", "RandomForest", "ExtraTrees", "XGBoost", "HistGB"]
DT_GRID = [dict(max_depth=a, min_samples_leaf=b) for a, b in
           [(None, 1), (None, 5), (None, 20), (None, 50), (6, 1), (10, 1), (10, 10), (15, 5)]]
VISITS_PER_ROW = 80_000  # compute cap for one tau evaluation (pre-registered)


def fit_model(name, cfg, task, X, y, seed):
    if name == "DecisionTree":
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        return (DecisionTreeClassifier if task == "clf" else DecisionTreeRegressor)(random_state=seed, **cfg).fit(X, y)
    return fit_one(name, cfg, task, X, y, seed)


class _Fixed:
    def __init__(self, out):
        self.out = out

    def predict_proba(self, X):
        return self.out

    def predict(self, X):
        return self.out


def to_output(F, raw, task):
    if F.kind == "raw":
        return raw_to_output(raw, task)
    if task == "reg":
        return raw[:, 0]
    return np.clip(raw, 0, 1) / np.clip(raw, 0, 1).sum(1, keepdims=True)


def temp_output(F, raw, task, c):
    if F.kind == "raw":
        return raw_to_output(c * raw, task)
    z = c * np.log(np.clip(raw, 1e-6, 1))
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def one_job(ds, name, seed):
    warnings.filterwarnings("ignore")
    task, X, y = load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = split(task, X, y, seed)
    key = "logloss" if task == "clf" else "rmse"
    grid = DT_GRID if name == "DecisionTree" else GRIDS[name]
    best = None
    for i, cfg in enumerate(grid):  # identical selection to round 3b
        m = fit_model(name, cfg, task, X_tr, y_tr, seed)
        v = score(task, m, X_va, y_va)[key]
        if best is None or v < best[0]:
            best = (v, i, m)
    m = best[2]
    F = flatten(m)
    off_err = fit_offset(F, m, X_tr[:2000]) if F.kind == "raw" else 0.0
    s = robust_scale(X_tr)
    sc = lambda out, yy: score(task, _Fixed(out), None, yy)[key]  # noqa: E731
    t0 = time.perf_counter()
    vals, raw0_va, worse, capped = {}, None, 0, None
    for t in TAUS:  # increasing tau; stop at the compute cap or after two consecutive worsenings
        try:
            raw, _ = soft_predict(F, X_va, t * s, work_budget=VISITS_PER_ROW * len(X_va))
        except BudgetExceeded:
            capped = t
            break
        if t == 0:
            raw0_va = raw
        v = sc(to_output(F, raw, task), y_va)
        worse = worse + 1 if vals and v > list(vals.values())[-1] else 0
        vals[t] = v
        if worse >= 2:
            break
    tb = min(vals, key=vals.get)
    raw_te0, _ = soft_predict(F, X_te, 0 * s, work_budget=1e12)
    raw_te, dropped = soft_predict(F, X_te, tb * s, work_budget=1e12)
    t_soft = time.perf_counter() - t0
    # exactness check of the tau = 0 path against the model's own prediction
    ref = m.predict_proba(X_te) if (task == "clf" and F.kind != "raw") else None
    if F.kind == "reg":
        ref = m.predict(X_te)[:, None]
    exact = float(np.abs(raw_te0 - ref).max()) if ref is not None else off_err
    base = {"dataset": ds, "task": task, "seed": seed, "model": name, "cfg": best[1]}
    rows = [{**base, "method": "hard", "exact_err": exact, **score(task, _Fixed(to_output(F, raw_te0, task)), None, y_te)},
            {**base, "method": "soft", "tau": tb, "val_scores": vals, "tau_cap": capped, "dropped": dropped,
             "soft_s": t_soft, **score(task, _Fixed(to_output(F, raw_te, task)), None, y_te)}]
    if task == "clf":
        tv = [sc(temp_output(F, raw0_va, task, c), y_va) for c in TEMPS]
        cb = TEMPS[int(np.argmin(tv))]
        rows.append({**base, "method": "temp", "temp": cb, "val_scores": tv,
                     **score(task, _Fixed(temp_output(F, raw_te0, task, cb)), None, y_te)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["dataset"], r["model"], r["seed"]))
    jobs = [(ds, mo, s) for mo in a.models.split(",") for ds in CLF + REG for s in (0, 1, 2)
            if (ds, mo, s) not in done]
    order = {"ExtraTrees": 0, "RandomForest": 1}
    jobs.sort(key=lambda j: order.get(j[1], 9))
    print(len(jobs), "jobs", flush=True)

    def run(job):
        try:
            rows = one_job(*job)
        except Exception as e:
            rows = [{"dataset": job[0], "model": job[1], "seed": job[2], "error": repr(e)[:300]}]
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(j) for j in jobs)


if __name__ == "__main__":
    main()
