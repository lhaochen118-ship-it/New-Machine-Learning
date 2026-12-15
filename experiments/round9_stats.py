"""Round 9 statistics and gates (docs/graft_experiment_plan.md).

    python experiments/round9_stats.py wave0 RESULTS.jsonl [...]
    python experiments/round9_stats.py wave1 RESULTS.jsonl [...] [--drop-seed0]

Unit of analysis = dataset; value = mean over seeds of the paired error (1 - acc or 1 - R^2) difference.
"""
import argparse
import collections
import json
import os

import numpy as np
from scipy.stats import rankdata, wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE_FILE = os.path.join(ROOT, "benchmark", "results", "baselines_v1.0.jsonl")
STRONG = ["CatBoost", "LightGBM", "XGBoost", "RandomForest", "ExtraTrees"]
WAVE0 = ["MagicTelescope", "pol", "eye_movements", "cpu_act", "elevators", "wine_quality"]


def load(files):
    E = collections.defaultdict(dict)  # algo -> (ds, seed) -> error
    T = collections.defaultdict(dict)  # algo -> (ds, seed) -> train time (selected cfg, incl. setup)
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            m = r["main_metric"]
            E[r["algorithm"]][(r["dataset"], r["seed"])] = 1.0 - r["test_" + m]
            T[r["algorithm"]][(r["dataset"], r["seed"])] = r["train_time_s"]
    return E, T


def per_dataset(E, a, b, keys):
    """dataset -> (mean relative change of a vs b, mean absolute difference a - b) over the common seeds."""
    out = {}
    by = collections.defaultdict(list)
    for k in keys:
        if k in E[a] and k in E[b]:
            by[k[0]].append(k)
    for ds, ks in by.items():
        rel = np.mean([(E[a][k] - E[b][k]) / max(E[b][k], 1e-12) for k in ks])
        dif = np.mean([E[a][k] - E[b][k] for k in ks])
        out[ds] = (rel, dif, len(ks))
    return out


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def rank_biserial(d):
    d = np.asarray(d)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return float((r[d < 0].sum() - r[d > 0].sum()) / r.sum())  # > 0: candidate better (lower error)


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wave0(E, T, algos):
    for a in algos:
        keys = [k for k in E[a] if k[0] in WAVE0]
        pd_ = per_dataset(E, a, "CatBoost", keys)
        rels = [pd_[d][0] for d in WAVE0 if d in pd_]
        better = sum(r < 0 for r in rels)
        g1 = np.mean(rels) <= -0.01 and better >= 4
        g2 = max(rels) <= 0.02
        tt = np.median([T[a][k] for k in keys])
        g3 = tt <= 120
        print(f"\n== {a}  ({len(keys)} cells)")
        for d in WAVE0:
            if d in pd_:
                print(f"  {d:16s} rel {pd_[d][0] * 100:+7.2f}%  (seeds {pd_[d][2]})")
        print(f"  mean rel {np.mean(rels) * 100:+.2f}%, better {better}/{len(rels)}, worst {max(rels) * 100:+.2f}%, "
              f"median train {tt:.0f}s")
        print(f"  G1 {'PASS' if g1 else 'FAIL'}  G2 {'PASS' if g2 else 'FAIL'}  G3 {'PASS' if g3 else 'FAIL'}"
              f"  => {'GO to Wave 1' if g1 and g2 and g3 else 'STOP'}")


def wave1(E, T, algos, drop0=False):
    bases = [b for b in E if b in ("Linear", "kNN", "SVM", "MLP", "DecisionTree", "RandomForest", "ExtraTrees",
                                  "XGBoost", "LightGBM", "CatBoost")]
    for a in algos:
        keys = [k for k in E[a] if not (drop0 and k[1] == 0)]
        print(f"\n== {a}  ({len(keys)} cells{', seed 0 dropped' if drop0 else ''})")
        rows = []
        for b in bases:
            pd_ = per_dataset(E, a, b, keys)
            ds = sorted(pd_)
            rel = np.array([pd_[d][0] for d in ds])
            dif = np.array([pd_[d][1] for d in ds])
            nz = dif[dif != 0]
            p_less = wilcoxon(nz, alternative="less").pvalue if len(nz) else 1.0
            p_two = wilcoxon(nz).pvalue if len(nz) else 1.0
            rows.append((b, len(ds), int((dif < 0).sum()), int((dif == 0).sum()), int((dif > 0).sum()),
                         rel.mean(), boot_ci(rel), p_less, p_two, rank_biserial(dif)))
        p_strong = holm([r[7] for r in rows if r[0] in STRONG])
        p_worse = holm([r[8] if r[5] > 0 else 1.0 for r in rows])
        hs = dict(zip([r[0] for r in rows if r[0] in STRONG], p_strong))
        print(f"  {'baseline':13s} n  W/T/L      mean rel   95% CI              p(better) Holm(strong) p(2-sided) Holm-worse r_rb")
        for r, pw in zip(rows, p_worse):
            h = f"{hs[r[0]]:.4f}" if r[0] in hs else "   -  "
            print(f"  {r[0]:13s} {r[1]:2d} {r[2]:2d}/{r[3]}/{r[4]:2d}  {r[5] * 100:+7.2f}%  [{r[6][0] * 100:+6.2f}, {r[6][1] * 100:+6.2f}]%"
                  f"  {r[7]:.4f}    {h}       {r[8]:.4f}     {pw:.4f}   {r[9]:+.2f}")
        n_beat = sum(v < 0.05 for v in p_strong)
        worse = [r[0] for r, pw in zip(rows, p_worse) if pw < 0.05 and r[5] > 0]
        cb = [r for r in rows if r[0] == "CatBoost"][0]
        print(f"  W1-A: significantly better than {n_beat}/5 strong -> {'PASS' if n_beat >= 3 else 'FAIL'}")
        print(f"  W1-B: significantly worse than {worse or 'none'} -> {'PASS' if not worse else 'FAIL'}")
        print(f"  W1-C: vs CatBoost {cb[2]}/{cb[1]} better, p = {cb[7]:.4f} -> "
              f"{'PASS' if cb[2] >= 9 and cb[7] < 0.05 else 'FAIL'}")
        # mean rank among the baselines + candidate (per dataset, mean error over seeds)
        dsets = sorted({k[0] for k in keys})
        meth = bases + [a]
        R = []
        for d in dsets:
            v = [np.mean([E[m][k] for k in keys if k[0] == d and k in E[m]]) for m in meth]
            R.append(rankdata(v))
        R = np.mean(R, 0)
        print("  mean rank: " + ", ".join(f"{m} {r:.2f}" for m, r in sorted(zip(meth, R), key=lambda t: t[1])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wave", choices=["wave0", "wave1"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--algos", default=None)
    ap.add_argument("--drop-seed0", action="store_true")
    a = ap.parse_args()
    E, T = load([BASE_FILE] + a.files)
    cands = a.algos.split(",") if a.algos else sorted({json.loads(l)["algorithm"] for f in a.files for l in open(f)})
    (wave0 if a.wave == "wave0" else lambda E, T, c: wave1(E, T, c, a.drop_seed0))(E, T, cands)
