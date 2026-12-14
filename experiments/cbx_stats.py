"""Gates for the CatBoost component ablation (docs/cbx_plan.md, fixed before the run).

    python experiments/cbx_stats.py results/round5_cbx
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "benchmark", "results", "baselines_v1.0.jsonl")
PST6 = ["MagicTelescope", "cpu_act", "elevators", "eye_movements", "pol", "wine_quality"]
NAMES = {"A1": "Ordered on", "A2": "random_strength 0", "A3": "no bootstrap", "A4": "64 borders",
         "A5": "Median borders", "A6": "L2 score", "A7": "1 leaf step (clf)", "A8": "all off"}


def load(path):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if r.get("status") == "ok":
            m = r["main_metric"]
            sec = r.get("test_log_loss") if r["task"] == "clf" else r.get("test_rmse")
            out[(r["dataset"], r["seed"])] = dict(err=1 - r[f"test_{m}"], main=r[f"test_{m}"], sec=sec,
                                                  t=r["train_time_s"], task=r["task"])
    return out


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def per_ds(v, a0, key="err"):
    ds = sorted({d for d, _ in v})
    r = {}
    for d in ds:
        seeds = [s for (dd, s) in v if dd == d and (d, s) in a0]
        r[d] = float(np.mean([v[(d, s)][key] / a0[(d, s)][key] - 1 for s in seeds]))
    return r


def main(rdir):
    V = {k[:-6]: load(os.path.join(rdir, k)) for k in sorted(os.listdir(rdir)) if k.startswith("A") and k.endswith(".jsonl")}
    a0 = V["A0"]
    base = {}
    for l in open(BASE):
        r = json.loads(l)
        if r["algorithm"] == "CatBoost" and r.get("status") == "ok":
            base[(r["dataset"], r["seed"])] = r[f"test_{r['main_metric']}"]
    diff = [abs(a0[k]["main"] - base[k]) for k in a0 if k in base]
    print(f"G0: A0 vs stored CatBoost, {len(diff)} runs, max |diff| = {max(diff):.2e}: "
          f"{'PASS' if max(diff) <= 1e-9 else 'NOT EXACT'}")
    print()
    rows, res = [], {}
    for k in sorted(V):
        if k == "A0":
            continue
        r = per_ds(V[k], a0)
        x = np.array(list(r.values()))
        p_worse = wilcoxon(x, alternative="greater").pvalue if np.any(x != 0) else 1.0
        p_two = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        sec = per_ds(V[k], a0, "sec")
        t = np.mean([V[k][q]["t"] for q in V[k]]) / np.mean([a0[q]["t"] for q in V[k] if q in a0])
        pst = np.mean([r[d] for d in PST6 if d in r]) if any(d in r for d in PST6) else float("nan")
        res[k] = dict(r=r, mean=float(x.mean()), worse=int((x > 0).sum()), better=int((x < 0).sum()), n=len(x),
                      p_worse=float(p_worse), p_two=float(p_two), sec_mean=float(np.mean(list(sec.values()))),
                      time=float(t), pst=float(pst))
    fam = [k for k in ("A2", "A3", "A4", "A5", "A6", "A7") if k in res]
    adj = holm([res[k]["p_worse"] for k in fam]) if fam else []
    for k, p in zip(fam, adj):
        res[k]["p_holm"] = float(p)
    print("%-4s %-18s %8s %6s %9s %9s %10s %9s %7s" % ("var", "change", "mean r", "w/b", "p(worse)", "p Holm",
                                                       "sec metric", "PST-6 r", "time x"))
    for k in sorted(res):
        R = res[k]
        print("%-4s %-18s %+7.2f%% %3d/%-2d %9.4f %9s %+9.2f%% %+8.2f%% %7.2f" % (
            k, NAMES.get(k, ""), 100 * R["mean"], R["worse"], R["better"], R["p_worse"],
            "%.4f" % R["p_holm"] if "p_holm" in R else "-", 100 * R["sec_mean"], 100 * R["pst"], R["time"]))
    print()
    for k in fam:
        R = res[k]
        ok = R["mean"] >= 0.01 and R["p_holm"] < 0.05
        print(f"G1 {k} ({NAMES[k]}): {'MATTERS' if ok else 'not significant'}")
    if "A1" in res:
        R = res["A1"]
        print(f"G2 A1 (Ordered): mean {100 * R['mean']:+.2f}%, two-sided p {R['p_two']:.4f}: "
              f"{'HELPS' if R['mean'] <= -0.01 and R['p_two'] < 0.05 else 'no significant help'}")
    if "A8" in res:
        R = res["A8"]
        print(f"G3 A8 (all off): mean {100 * R['mean']:+.2f}%, p {R['p_worse']:.4f}: "
              f"{'REAL GAP' if R['mean'] >= 0.02 and R['p_worse'] < 0.05 else 'no material gap'}")
    print()
    ds = sorted({d for d, _ in a0})
    ks = sorted(res)
    print("per-dataset r (%):")
    print("%-20s" % "dataset" + "".join("%8s" % k for k in ks))
    for d in ds:
        print("%-20s" % d + "".join("%8s" % ("%+.2f" % (100 * res[k]["r"][d]) if d in res[k]["r"] else "-") for k in ks))
    json.dump(res, open(os.path.join(rdir, "cbx_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
