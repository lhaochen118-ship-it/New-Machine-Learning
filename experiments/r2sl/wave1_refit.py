"""R2SL refit amendment (docs/r2sl/amendment_refit.md): CB_FULL, R2SL_E (v1.0, reference), R2SL_REFIT, R2SL_REFIT_CV
on the Wave 1 regression datasets and the same outer splits.

    python -m experiments.r2sl.wave1_refit --seeds 0,1,2,3,4 --jobs 4
"""
import argparse
import json
import os
import sys
import time
import traceback

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import benchmark.protocol as P  # noqa: E402
from r2sl import R2SLRegressor  # noqa: E402
from r2sl.refit import R2SLRefit, _fit_cb  # noqa: E402
from experiments.r2sl.wave1 import CFG0, REG_DATASETS, _SharedBackbone, _metrics  # noqa: E402


def run_job(ds, seed):
    task, X, y, names = P.load(ds)
    X_tr, y_tr, _, _, X_te, y_te = P.split(task, X, y, seed, name=ds, names=names)
    base = dict(dataset=ds, seed=seed, benchmark_version=P.BENCHMARK_VERSION, n_train=len(y_tr), n_test=len(y_te))
    rows = []
    try:
        t0 = time.perf_counter()
        full = _fit_cb(X_tr, y_tr, seed, CFG0)
        t_full = time.perf_counter() - t0
        t0 = time.perf_counter()
        sel = R2SLRegressor(seed=seed, backbone_factory=_SharedBackbone(seed).factory, mode="explore").fit(X_tr, y_tr)
        t_sel = time.perf_counter() - t0
        mu, sd = sel.mu_, sel.sigma_
        rows.append(dict(base, model="CB_FULL", fit_s=t_full, status="ok",
                         **_metrics(y_te, np.asarray(full.predict(X_te), float).ravel(), mu, sd)))
        rows.append(dict(base, model="R2SL_E", fit_s=t_sel, status="ok", selected=str(sel.selected_),
                         **_metrics(y_te, sel.predict(X_te), mu, sd)))
        for name, mode in (("R2SL_REFIT", "refit"), ("R2SL_REFIT_CV", "cv")):
            t0 = time.perf_counter()
            m = R2SLRefit(sel, CFG0, seed, mode=mode, full_model=full).fit(X_tr, y_tr)
            rows.append(dict(base, model=name, fit_s=t_full + t_sel + time.perf_counter() - t0, status="ok",
                             gamma=m.gamma_, selected=str(m.key_), cv=m.cv_,
                             **_metrics(y_te, m.predict(X_te), mu, sd)))
    except Exception as e:
        rows.append(dict(base, model="job", status="error", error=repr(e)[:500], traceback=traceback.format_exc()[-1500:]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(REG_DATASETS))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "r2sl", "refit", "runs.jsonl"))
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {(r["dataset"], r["seed"]) for r in map(json.loads, open(a.out)) if r["status"] == "ok"}
    jobs = [(d, int(s)) for d in a.datasets.split(",") for s in a.seeds.split(",") if (d, int(s)) not in done]
    print(f"{len(jobs)} jobs", flush=True)
    from joblib import Parallel, delayed
    for rows in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(run_job)(d, s) for d, s in jobs):
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        print(rows[0]["dataset"], rows[0]["seed"], [r["status"] for r in rows], flush=True)


if __name__ == "__main__":
    main()
