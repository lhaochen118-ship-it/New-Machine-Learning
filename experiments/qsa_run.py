"""Round-2 runner.  Results are appended one line per finished job to a JSONL file, so an
interrupted run can be resumed (finished jobs are skipped)."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import argparse
import json
import time
import tracemalloc
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, log_loss, mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

from qsa_datasets import DATASETS
from qsa_methods import make_method

WAVE0_DATA = ["breast_cancer", "wine", "diabetes", "friedman1", "mixed_smoothness"]


def one_run(ds, method, seed):
    warnings.filterwarnings("ignore")
    task, loader = DATASETS[ds]
    X, y = loader(seed)
    X = np.asarray(X, float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed,
                                              stratify=y if task == "clf" else None)
    est = make_method(method, task, seed, X.shape[1])
    tracemalloc.start()
    t0 = time.perf_counter()
    est.fit(X_tr, y_tr)
    t_fit = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    t0 = time.perf_counter()
    if task == "clf":
        P = est.predict_proba(X_te)
        t_pred = time.perf_counter() - t0
        classes = est.classes_
        pred = classes[np.argmax(P, 1)]
        auc = (roc_auc_score(y_te, P[:, 1]) if P.shape[1] == 2
               else roc_auc_score(y_te, P, multi_class="ovr", average="macro", labels=classes))
        m = {"logloss": log_loss(y_te, np.clip(P, 1e-15, 1), labels=classes),
             "accuracy": accuracy_score(y_te, pred), "auc": auc}
    else:
        pred = est.predict(X_te)
        t_pred = time.perf_counter() - t0
        m = {"rmse": float(mean_squared_error(y_te, pred) ** 0.5), "mae": float(mean_absolute_error(y_te, pred)),
             "r2": float(r2_score(y_te, pred))}
    return {"dataset": ds, "task": task, "method": method, "seed": seed, "n_train": len(y_tr), "d": X.shape[1],
            "fit_s": t_fit, "predict_s": t_pred, "peak_mem_mb_python": peak, **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", required=True)
    ap.add_argument("--datasets", default=",".join(WAVE0_DATA))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["dataset"], r["method"], r["seed"]))
    jobs = []
    for ds in a.datasets.split(","):
        for m in a.methods.split(","):
            if m == "D2-LaplaceCSAK" and DATASETS[ds][0] != "clf":
                continue
            for s in map(int, a.seeds.split(",")):
                if (ds, m, s) not in done:
                    jobs.append((ds, m, s))
    print(f"{len(jobs)} jobs", flush=True)

    def run_and_save(job):
        try:
            r = one_run(*job)
        except Exception as e:  # record failures instead of losing the run
            r = {"dataset": job[0], "method": job[1], "seed": job[2], "error": repr(e)[:300]}
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        return r

    Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_and_save)(j) for j in jobs)


if __name__ == "__main__":
    main()
