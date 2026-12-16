"""Run algorithms on the benchmark and append one JSON line per (dataset, algorithm, seed).

    python -m benchmark.run --algos all --out benchmark/results/baselines_v1.0.jsonl
    python -m benchmark.run --algos CatBoost --datasets pol,credit --seeds 0 --out /tmp/x.jsonl
    python -m benchmark.run --algos mypkg.mymod:ALGORITHM --out benchmark/results/new/myalgo.jsonl

Finished (dataset, algorithm, seed) jobs already in --out are skipped, so a run can be stopped and resumed
or done in waves. A failing job is written with status "error" and its message; nothing is filled in.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import time
import traceback
import warnings

from . import protocol as P


def _versions():
    import importlib
    out = {"python": platform.python_version()}
    for m in ("numpy", "sklearn", "xgboost", "lightgbm", "catboost"):
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:
            out[m] = None
    return out


def _jsonable(cfg):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}


def one_job(algo_spec: str, ds: str, seed: int) -> dict:
    """Tune `algo` on the validation split with its 8 configurations (main metric), then score the selected
    fitted model once on the test split."""
    from .registry import get
    warnings.filterwarnings("ignore")
    algo = get(algo_spec)
    task, X, y, names = P.load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = P.split(task, X, y, seed, name=ds, names=names)
    key = P.MAIN[task]
    best, val_scores, tune_s = None, [], 0.0
    for i, cfg in enumerate(algo.grid):
        t0 = time.perf_counter()
        m = algo.make(cfg, task, seed).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        tune_s += fit_s
        v = P.evaluate(task, m, X_va, y_va)[key]
        val_scores.append(v)
        if best is None or P.better(key, v, best[0]):
            best = (v, i, m, fit_s)
    v, i, m, fit_s = best
    t0 = time.perf_counter()
    m.predict(X_te)
    pred_s = time.perf_counter() - t0
    test = P.evaluate(task, m, X_te, y_te)
    rec = {"benchmark_version": P.BENCHMARK_VERSION, "dataset": ds, "task": task, "algorithm": algo.name,
           "seed": seed, "status": "ok", "main_metric": key, **{f"test_{k}": val for k, val in test.items()},
           "val_main": v, "val_scores": val_scores, "best_cfg_index": i, "best_cfg": _jsonable(algo.grid[i]),
           "train_time_s": fit_s, "tuning_time_s": tune_s, "predict_time_s": pred_s,
           "n_train": len(y_tr), "n_val": len(y_va), "n_test": len(y_te), "n_features": X.shape[1]}
    if hasattr(m, "rounds_"):
        rec["boosting_rounds"] = m.rounds_
    # Plug-ins whose fit has a config-independent setup step (computed once per dataset and seed and cached)
    # report it here, so the selected model's training time includes it even when it came from the cache.
    if getattr(m, "setup_cached_", False):
        rec["train_time_s"] = fit_s + float(m.setup_time_s_)
    if hasattr(m, "setup_time_s_"):
        rec["setup_time_s"] = float(m.setup_time_s_)
    if hasattr(m, "extra_info"):
        rec["extra"] = _jsonable(m.extra_info())
    return rec


def done_jobs(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line cut short (killed run, or a copy taken mid-write)
                continue
            if r.get("status") == "ok":
                done.add((r["dataset"], r["algorithm_spec"], r["seed"]))
    return done


def main(argv=None):
    from joblib import Parallel, delayed

    from .baselines import BASELINES
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", default="all", help="'all' = the 10 baselines, or comma list of names / module:ATTR")
    ap.add_argument("--datasets", default=",".join(P.DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, P.SEEDS)))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-done-in", default="", help="comma list of other result files or globs; jobs already ok "
                    "there are skipped too (so several machines can share the work, see docs/RUNBOOK.md)")
    a = ap.parse_args(argv)
    algos = BASELINES if a.algos == "all" else a.algos.split(",")
    datasets = a.datasets.split(",")
    P.verify_data(datasets)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = done_jobs(a.out)
    if a.skip_done_in:
        import glob as _glob
        for pat in a.skip_done_in.split(","):
            for f in sorted(_glob.glob(pat)):
                if os.path.abspath(f) != os.path.abspath(a.out):
                    done |= done_jobs(f)
    jobs = [(al, ds, int(s)) for al in algos for ds in datasets for s in a.seeds.split(",")
            if (ds, al, int(s)) not in done]
    slow = {"MCX": -2, "PST": -1, "SVM": 0, "EGA": 0.5, "RandomForest": 1, "WOS": 1.5, "CatBoost": 2, "MLP": 3,
            "ExtraTrees": 4}
    jobs.sort(key=lambda j: slow.get(j[0].split(":")[-1], 9))
    print(f"{len(jobs)} jobs to run ({len(done)} already done)", flush=True)
    versions = _versions()

    def run(job):
        al, ds, s = job
        t0 = time.time()
        try:
            r = one_job(al, ds, s)
        except Exception as e:
            r = {"benchmark_version": P.BENCHMARK_VERSION, "dataset": ds, "algorithm": al.split(":")[-1],
                 "seed": s, "status": "error", "error": repr(e)[:500], "traceback": traceback.format_exc()[-2000:]}
        r["algorithm_spec"] = al
        r["versions"] = versions
        r["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        r["wall_s"] = time.time() - t0
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        return r["status"]

    st = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(j) for j in jobs)
    print(f"finished: {st.count('ok')} ok, {st.count('error')} errors", flush=True)


if __name__ == "__main__":
    main()
