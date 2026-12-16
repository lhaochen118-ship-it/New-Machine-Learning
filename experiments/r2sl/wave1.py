"""R2SL Wave 1 runner (development datasets; numeric regression, as R2SL v1.0 is a regressor).

    python -m experiments.r2sl.wave1 --datasets cpu_act,elevators --seeds 0,1,2,3,4 --jobs 2

Protocol: benchmark/protocol.py outer split v1.0 (same train/test rows as every stored benchmark result); the
outer validation split is not used. Inside the outer train split R2SL makes B0/A/B/C. Models, all with CatBoost
CATBOOST_GRID[0] (the v1.0 fixed mechanism configuration):
  CB_FULL   CatBoost on the full outer train split (inner 15% early-stopping split, as the benchmark baseline)
  CB_B0     the R2SL backbone alone (CatBoost fitted on B0 only, B0-standardized target)
  R2SL_S    strict certified mode;     R2SL_E   exploratory mode (best raw gain on C)
  R2SL_NS, R2SL_RAND, R2SL_NOSELECT, R2SL_FIXED_RFF, R2SL_FIXED_LINEAR: exploratory ablations (spec 2.2)
All R2SL variants of one (dataset, seed) share one backbone fit on the identical B0 rows.
One JSON row per (dataset, seed, model); a failing job is written with status "error" and nothing is filled in.
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
import traceback

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import benchmark.protocol as P  # noqa: E402
from benchmark.plugins._common import CATBOOST_GRID, fit_catboost, inner_split  # noqa: E402
from r2sl import R2SLRegressor, config_hash  # noqa: E402
from r2sl.backbone import CatBoostBackbone  # noqa: E402
from r2sl.certify import capped_loss  # noqa: E402

CFG0 = CATBOOST_GRID[0]
REG_DATASETS = [n for n, v in P.ALL.items() if v[0] == "reg"]
VARIANT_OF = {"R2SL_S": ("strict", "full"), "R2SL_E": ("explore", "full"), "R2SL_NS": ("explore", "single"),
              "R2SL_RAND": ("explore", "random"), "R2SL_NOSELECT": ("explore", "no_select"),
              "R2SL_FIXED_RFF": ("explore", "fixed_rff"), "R2SL_FIXED_LINEAR": ("explore", "fixed_linear")}
ALL_MODELS = ("CB_FULL", "CB_B0") + tuple(VARIANT_OF)


def protocol_hash(ds):
    return hashlib.sha256(f"{P.BENCHMARK_VERSION}|{ds}|{P.ALL[ds][2]}".encode()).hexdigest()[:16]


def _hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


class _SharedBackbone:
    """Fits CatBoost once per identical (X_B0, t_B0) and hands the same fitted model to every variant."""

    def __init__(self, seed):
        self.seed, self.cache, self.fit_s = seed, {}, 0.0

    def factory(self):
        outer = self

        class _B(CatBoostBackbone):
            def fit(self, X, t, mu=0.0, sigma=1.0):
                key = _hash(X, t)
                if key not in outer.cache:
                    t0 = time.perf_counter()
                    outer.cache[key] = CatBoostBackbone(CFG0, outer.seed).fit(X, t, mu, sigma)
                    outer.fit_s = time.perf_counter() - t0
                self.m_, self.rounds_ = outer.cache[key].m_, outer.cache[key].rounds_
                return self
        return _B(CFG0, self.seed)


def _metrics(y, p, mu, sigma):
    p = np.asarray(p, float)
    mse = float(np.mean((y - p) ** 2))
    return dict(test_mse=mse, test_rmse=mse ** 0.5, test_mae=float(np.mean(np.abs(y - p))),
                test_r2=float(1 - mse / np.mean((y - y.mean()) ** 2)),
                test_capped_mse_std=float(np.mean(capped_loss((y - mu) / sigma, (p - mu) / sigma))))


def run_job(ds, seed, models=ALL_MODELS, inject_failure=False):
    task, X, y, names = P.load(ds)
    assert task == "reg", "R2SL v1.0 is numeric regression only"
    X_tr, y_tr, _, _, X_te, y_te = P.split(task, X, y, seed, name=ds, names=names)
    base = dict(dataset=ds, seed=seed, benchmark_version=P.BENCHMARK_VERSION, protocol_hash=protocol_hash(ds),
                outer_split_hash=_hash(X_tr, y_tr, X_te), config_hash=config_hash({"backbone_cfg": CFG0}),
                n_train=len(y_tr), n_test=len(y_te), n_features=X.shape[1])
    rows, shared, ref = [], _SharedBackbone(seed), None
    for name in models:
        row = dict(base, model=name)
        try:
            if inject_failure:
                raise RuntimeError("injected failure (L03)")
            t0 = time.perf_counter()
            if name == "CB_FULL":
                Xf, Xe, yf, ye = inner_split(X_tr, y_tr, "reg", seed)
                m, _, rounds = fit_catboost("reg", seed, CFG0, Xf, yf, Xe, ye)
                fit_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                p = np.asarray(m.predict(X_te), float)
                pred_ms = (time.perf_counter() - t1) / len(X_te) * 1000 * 1000
                if ref is None:
                    ref = R2SLRegressor(seed=seed, backbone_factory=shared.factory, mode="explore").fit(X_tr, y_tr)
                row.update(_metrics(y_te, p, ref.mu_, ref.sigma_), fit_s=fit_s, predict_ms_per_1k=pred_ms,
                           rounds=rounds, split_hash=ref.split_hash_)
            else:
                mode, var = VARIANT_OF.get(name, ("explore", "full"))
                bfit_before = shared.fit_s if shared.cache else None
                m = R2SLRegressor(seed=seed, backbone_factory=shared.factory, mode=mode, variant=var).fit(X_tr, y_tr)
                fit_s = time.perf_counter() - t0
                if bfit_before is not None:          # cached backbone: charge its fit time to every variant
                    fit_s += shared.fit_s
                ref = ref or m
                t1 = time.perf_counter()
                p = m.predict_base(X_te) if name == "CB_B0" else m.predict(X_te)
                pred_ms = (time.perf_counter() - t1) / len(X_te) * 1000 * 1000
                row.update(_metrics(y_te, p, m.mu_, m.sigma_), fit_s=fit_s, backbone_fit_s=shared.fit_s,
                           predict_ms_per_1k=pred_ms, split_hash=m.split_hash_)
                if name != "CB_B0":
                    info = m.extra_info()
                    info["certificate"] = [dict(r, key=list(r["key"])) for r in info["certificate"]]
                    info["selected"] = list(info["selected"]) if info["selected"] else None
                    row.update(extra=info, selected=info["selected"], gamma=m.gamma_,
                               candidate_hash=m.candidate_hash_, n_candidates=m.n_candidates_)
            row.update(status="ok", peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        except Exception as e:
            row.update(status="error", error=repr(e)[:500], traceback=traceback.format_exc()[-1500:])
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(REG_DATASETS))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "r2sl", "wave1", "benchmark_runs.jsonl"))
    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            if r["status"] == "ok":
                done.add((r["dataset"], r["seed"]))
    jobs = [(d, int(s)) for d in args.datasets.split(",") for s in args.seeds.split(",") if (d, int(s)) not in done]
    print(f"{len(jobs)} jobs", flush=True)
    from joblib import Parallel, delayed
    for rows in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(delayed(run_job)(d, s) for d, s in jobs):
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        print(rows[0]["dataset"], rows[0]["seed"], [r["status"] for r in rows], flush=True)


if __name__ == "__main__":
    main()
