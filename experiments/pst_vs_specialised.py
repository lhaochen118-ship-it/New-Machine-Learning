"""PST against the 5 best-suited algorithms for each dataset (plan: docs/pst_vs_specialised_plan.md).
Runs (a) PST on the datasets not covered by Wave 0 and (b) two extra candidate families, a tuned MLP
and a tuned kNN, on all 14 datasets. The other candidates come from results/round3b/bench.jsonl."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse
import json
import sys
import time
import warnings

from joblib import Parallel, delayed

from evt_bench import CLF, REG, load, score, split
from pst_wave0 import WAVE0, one_job as pst_job

MLP_GRID = [dict(hidden_layer_sizes=h, alpha=a) for h, a in
            [((128, 128), 1e-4), ((128, 128), 1e-3), ((256, 256), 1e-4), ((256, 256), 1e-3), ((64, 64), 1e-4),
             ((128,), 1e-4), ((256, 256, 256), 1e-4), ((128, 128), 1e-2)]]
KNN_GRID = [dict(n_neighbors=k, weights=w) for k in (5, 10, 20, 50) for w in ("uniform", "distance")]


def fit_extra(name, cfg, task, X, y, seed):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer, StandardScaler
    clf = task == "clf"
    if name == "MLP":
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        C = MLPClassifier if clf else MLPRegressor
        est = make_pipeline(QuantileTransformer(output_distribution="normal", random_state=seed),
                            C(early_stopping=True, max_iter=300, n_iter_no_change=20, random_state=seed, **cfg))
    else:
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
        est = make_pipeline(StandardScaler(), (KNeighborsClassifier if clf else KNeighborsRegressor)(**cfg))
    if not clf:
        est = TransformedTargetRegressor(regressor=est, transformer=StandardScaler())
    return est.fit(X, y)


def extra_job(ds, name, seed):
    warnings.filterwarnings("ignore")
    task, X, y = load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = split(task, X, y, seed)
    key = "logloss" if task == "clf" else "rmse"
    best, vals, t_tot = None, [], 0.0
    for i, cfg in enumerate(MLP_GRID if name == "MLP" else KNN_GRID):
        t0 = time.perf_counter()
        m = fit_extra(name, cfg, task, X_tr, y_tr, seed)
        t_tot += time.perf_counter() - t0
        v = score(task, m, X_va, y_va)[key]
        vals.append(v)
        if best is None or v < best[0]:
            best = (v, i, m)
    return {"dataset": ds, "task": task, "method": name, "seed": seed, "best_cfg": best[1], "val_scores": vals,
            "val_best": best[0], "fit_s_total": t_tot, **score(task, best[2], X_te, y_te)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = [("pst", ds, "PST", s) for ds in CLF + REG if ds not in WAVE0 for s in (0, 1, 2)]
    jobs += [("extra", ds, m, s) for m in ("MLP", "kNN") for ds in CLF + REG for s in (0, 1, 2)]

    def run(job):
        kind, ds, name, seed = job
        try:
            r = pst_job(ds, name, seed) if kind == "pst" else extra_job(ds, name, seed)
        except Exception as e:
            r = {"dataset": ds, "method": name, "seed": seed, "error": repr(e)[:300]}
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")

    Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(j) for j in jobs)


if __name__ == "__main__":
    main()
