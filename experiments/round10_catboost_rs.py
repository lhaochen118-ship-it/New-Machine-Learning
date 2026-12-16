"""Round 10, direction 0a: CatBoost with an equal-or-larger tuning budget than GRAFT (docs/round10_plan.md).

100 configurations per (dataset, seed): the 8 configurations of the benchmark grid, then 92 drawn once with a fixed
generator (the same 92 for every dataset and seed): learning_rate log-uniform [0.01, 0.3], depth uniform {4..10},
l2_leaf_reg log-uniform [0.5, 30], random_strength log-uniform [0.1, 10], bagging_temperature uniform [0, 2].
Selection on the validation split by the main metric, one test score, exactly as benchmark.run.one_job.

    python experiments/round10_catboost_rs.py --datasets a,b --seeds 0,1,2,3,4 --jobs 4 --out FILE
"""
import argparse, json, os, sys, time, traceback, warnings

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from benchmark import protocol as P  # noqa: E402
from benchmark.plugins._common import CATBOOST_GRID  # noqa: E402
from benchmark.plugins.round10_plugin import _CB  # noqa: E402

N_CONFIGS = 100


def configs():
    rng = np.random.default_rng(20261216)
    out = [dict(c) for c in CATBOOST_GRID]
    while len(out) < N_CONFIGS:
        out.append(dict(learning_rate=float(np.exp(rng.uniform(np.log(0.01), np.log(0.3)))),
                        depth=int(rng.integers(4, 11)),
                        l2_leaf_reg=float(np.exp(rng.uniform(np.log(0.5), np.log(30)))),
                        random_strength=float(np.exp(rng.uniform(np.log(0.1), np.log(10)))),
                        bagging_temperature=float(rng.uniform(0, 2))))
    return out


class _CBX(_CB):
    def fit(self, X, y):
        from benchmark.plugins._common import fit_catboost, inner_split
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        self.model_, _, self.rounds_ = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        return self


def one_job(ds, seed):
    warnings.filterwarnings("ignore")
    task, X, y, names = P.load(ds)
    X_tr, y_tr, X_va, y_va, X_te, y_te = P.split(task, X, y, seed, name=ds, names=names)
    key = P.MAIN[task]
    grid = configs()
    best, vals, tune = None, [], 0.0
    for i, cfg in enumerate(grid):
        t0 = time.perf_counter()
        m = _CBX(task, seed, cfg).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        tune += fit_s
        v = P.evaluate(task, m, X_va, y_va)[key]
        vals.append(v)
        if best is None or P.better(key, v, best[0]):
            best = (v, i, m, fit_s)
    v, i, m, fit_s = best
    test = P.evaluate(task, m, X_te, y_te)
    return {"benchmark_version": P.BENCHMARK_VERSION, "dataset": ds, "task": task, "algorithm": "CatBoost_RS100",
            "seed": seed, "status": "ok", "main_metric": key, **{f"test_{k}": val for k, val in test.items()},
            "val_main": v, "val_scores": vals, "best_cfg_index": i, "best_cfg": grid[i], "train_time_s": fit_s,
            "tuning_time_s": tune, "boosting_rounds": m.rounds_, "n_train": len(y_tr)}


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)
            if r["status"] == "ok":
                done.add((r["dataset"], r["seed"]))
    jobs = [(d, int(s)) for d in a.datasets.split(",") for s in a.seeds.split(",") if (d, int(s)) not in done]
    print(f"{len(jobs)} jobs", flush=True)

    def run(job):
        t0 = time.time()
        try:
            r = one_job(*job)
        except Exception as e:  # noqa: BLE001
            r = {"dataset": job[0], "seed": job[1], "algorithm": "CatBoost_RS100", "status": "error",
                 "error": repr(e)[:500], "traceback": traceback.format_exc()[-2000:]}
        r["wall_s"] = time.time() - t0
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
        return r["status"]

    st = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run)(j) for j in jobs)
    print(f"finished: {st.count('ok')} ok", flush=True)


if __name__ == "__main__":
    main()
