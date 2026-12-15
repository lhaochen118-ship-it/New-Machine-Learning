"""Gates for RFA Wave 0 (docs/round7_plan.md). python experiments/round7_rfa_stats.py"""
import collections
import json
import os

import numpy as np
from scipy.stats import spearmanr, wilcoxon

D = "results/round7_rfa"


def load(f):
    R = collections.defaultdict(dict)
    for r in map(json.loads, open(os.path.join(D, f))):
        R[r["arm"]][(r["dataset"], r["seed"])] = r
    return R


def rel(R, a, b, key="err"):
    ds = sorted({d for d, _ in R[a]})
    return {d: float(np.mean([R[a][(d, s)][key] / R[b][(d, s)][key] - 1 for s in (0, 1, 2)
                              if (d, s) in R[a] and (d, s) in R[b]])) for d in ds}


def line(name, r):
    x = np.array(list(r.values()))
    p = wilcoxon(x, alternative="less").pvalue if len(x) > 1 and np.any(x != 0) else float("nan")
    print(f"{name:14s} mean {100 * x.mean():+6.2f}%  better {int((x < 0).sum())}/{len(x)}  p(one-sided) {p:.4f}")
    return x.mean(), int((x < 0).sum()), p


out = {}
if os.path.exists(os.path.join(D, "synth.jsonl")):
    S = load("synth.jsonl")
    print("Synthetic (relative test MSE vs CB, 3 seeds):")
    for d in [x for x in ("S1", "S0", "S0b") if (x, 0) in S["CB"]]:
        for a in ("RFA", "LIN", "PRED"):
            v = np.mean([S[a][(d, s)]["err"] / S["CB"][(d, s)]["err"] - 1 for s in (0, 1, 2)])
            out[f"{d} {a}"] = float(v)
            print(f"  {d} {a}: {100 * v:+.1f}%")
    g3 = out["S1 RFA"] <= -0.30 and out["S0 RFA"] <= 0.02
    print("G3 (S1 RFA <= -30% and S0 RFA <= +2%):", "PASS" if g3 else "FAIL")
    if "S0b RFA" in out:
        print("G3b (addendum 1: S0b RFA <= +2%):", "PASS" if out["S0b RFA"] <= 0.02 else "FAIL")
if os.path.exists(os.path.join(D, "bench.jsonl")):
    R = load("bench.jsonl")
    print("\nBenchmark, 14 datasets x 3 seeds, r = error ratio - 1:")
    rr = {}
    for a, b in [("RFA", "CB"), ("LIN", "CB"), ("PRED", "CB"), ("RFA", "PRED"), ("RFA", "LIN")]:
        rr[(a, b)] = rel(R, a, b)
        m, w, p = line(f"{a} vs {b}", rr[(a, b)])
        out[f"{a} vs {b}"] = dict(mean=m, better=w, p=p, r=rr[(a, b)], sec=rel(R, a, b, "sec"))
    o = out["RFA vs CB"]
    print("\nG1 (RFA vs CB: mean <= -1%, better >= 9/14, p < .05):",
          "PASS" if o["mean"] <= -0.01 and o["better"] >= 9 and o["p"] < 0.05 else "FAIL")
    o = out["RFA vs PRED"]
    print("G2 (RFA vs PRED: mean <= -0.5%, better >= 8/14):",
          "PASS" if o["mean"] <= -0.005 and o["better"] >= 8 else "FAIL")
    imp = {d: np.mean([R["RFA"][(d, s)]["new_importance"] for s in (0, 1, 2)]) for d in rr[("RFA", "CB")]}
    rho = spearmanr([imp[d] for d in imp], [rr[("RFA", "CB")][d] for d in imp])[0]
    print(f"Descriptive: Spearman(importance share of residual columns, r RFA vs CB) = {rho:+.2f}")
    print("\nper dataset (%):  RFA/CB  LIN/CB  PRED/CB  RFA/PRED  residual-importance")
    for d in sorted(imp):
        print(f"{d:20s} " + "  ".join(f"{100 * rr[k][d]:+6.2f}" for k in
                                     [("RFA", "CB"), ("LIN", "CB"), ("PRED", "CB"), ("RFA", "PRED")]) +
              f"   {imp[d]:.2f}")
json.dump(out, open(os.path.join(D, "stats.json"), "w"), indent=1, default=float)
