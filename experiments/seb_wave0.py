"""Round 4, Wave 0 of SEB (Self-Excluded Boosting). Plan: docs/seb_wave0_plan.md (pre-registered).
Same data, splits, early-stopping split and 8-configuration budgets as round 3b
(experiments/evt_bench.py, imported read-only)."""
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
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import evt_bench as eb  # noqa: E402
from seb import SEBCatBoost, SEBLightGBM  # noqa: E402

DATASETS = ["MagicTelescope", "pol", "eye_movements", "cpu_act", "elevators", "wine_quality"]
SEB_ARMS = {  # name: (engine, honest, js)
    "LGB-check": ("lgb", False, False),
    "HG-LGBM": ("lgb", True, False),
    "SEB-LGBM": ("lgb", True, True),
    "CB-loop": ("cb", False, False),
    "HG-CatBoost": ("cb", True, False),
    "SEB-CatBoost": ("cb", True, True),
}
METHODS = ["LightGBM", "CatBoost"] + list(SEB_ARMS)


def metrics(task, raw, y):
    if task == "clf":
        p = np.clip(1 / (1 + np.exp(-np.clip(raw, -35, 35))), 1e-15, 1 - 1e-15)
        return {"logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
                "accuracy": float(accuracy_score(y, p > 0.5)), "auc": float(roc_auc_score(y, p))}
    return {"rmse": float(np.sqrt(np.mean((raw - y) ** 2))), "mae": float(mean_absolute_error(y, raw)),
            "r2": float(r2_score(y, raw))}


def fit_seb(arm, cfg, task, X, y, seed, X_va, X_te):
    engine, honest, js = SEB_ARMS[arm]
    Xf, Xe, yf, ye = eb.es_split(task, X, y, seed)
    kw = dict(honest=honest, js=js, max_rounds=eb.ES["max_rounds"], patience=eb.ES["patience"], seed=seed,
              learning_rate=cfg["learning_rate"])
    if engine == "lgb":
        m = SEBLightGBM(task, num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"],
                        reg_lambda=cfg["reg_lambda"], **kw)
    else:
        m = SEBCatBoost(task, depth=cfg["depth"], reg_lambda=cfg["l2_leaf_reg"], **kw)
    return m.fit(Xf, np.asarray(yf, float), Xe, np.asarray(ye, float), extra=(X_va, X_te))


def one_job(ds, method, seed):
    warnings.filterwarnings("ignore")
    task, X, y = eb.load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = eb.split(task, X, y, seed)
    y_va, y_te = np.asarray(y_va, float), np.asarray(y_te, float)
    key = "logloss" if task == "clf" else "rmse"
    grid = eb.GRIDS["LightGBM" if (method == "LightGBM" or SEB_ARMS.get(method, ("",))[0] == "lgb") else "CatBoost"]
    best, vals, t_tot, iters = None, [], 0.0, []
    for i, cfg in enumerate(grid):
        t0 = time.perf_counter()
        if method in ("LightGBM", "CatBoost"):
            m = eb.fit_one(method, cfg, task, X_tr, y_tr, seed)
            ft = time.perf_counter() - t0
            if task == "clf":
                rv = m.predict_proba(X_va)[:, 1]
                rt = m.predict_proba(X_te)[:, 1]
                rv, rt = [np.log(np.clip(p, 1e-15, 1 - 1e-15) / np.clip(1 - p, 1e-15, 1)) for p in (rv, rt)]
            else:
                rv, rt = m.predict(X_va), m.predict(X_te)
            it = int(getattr(m, "best_iteration_", None) or m.get_best_iteration() or 0) if method == "CatBoost" \
                else int(m.best_iteration_ or 0)
        else:
            m = fit_seb(method, cfg, task, X_tr, y_tr, seed, X_va, X_te)
            ft = time.perf_counter() - t0
            rv, rt = m.extra_raw_
            it = m.best_iter_
        t_tot += ft
        iters.append(it)
        v = metrics(task, rv, y_va)[key]
        vals.append(v)
        if best is None or v < best[0]:
            best = (v, i, rt, ft)
    te = metrics(task, best[2], y_te)
    return {"dataset": ds, "task": task, "method": method, "seed": seed, "n_train": len(y_tr), "best_cfg": best[1],
            "val_scores": vals, "val_best": best[0], "iters": iters, "fit_s_best": best[3], "fit_s_total": t_tot,
            **te}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--datasets", default=",".join(DATASETS))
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
    jobs.sort(key=lambda j: 0 if SEB_ARMS.get(j[1], ("",))[0] == "cb" else 1)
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
