"""Gates for round 8 (docs/round8_plan.md, section 5). Unit: per-dataset r_d = mean over seeds 0-2 of err_A/err_B - 1."""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from benchmark import protocol as P  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = {}
for l in open(os.path.join(ROOT, "results", "round8_rof", "wave0.jsonl")):
    r = json.loads(l)
    S.setdefault(r["arm"], {})[(r["dataset"], r["seed"])] = r["err"]
for l in open(os.path.join(ROOT, "benchmark", "results", "baselines_v1.0.jsonl")):
    r = json.loads(l)
    if r["seed"] in (0, 1, 2) and r["status"] == "ok":
        e = 1 - r["test_accuracy"] if r["task"] == "clf" else 1 - r["test_r2"]
        S.setdefault(r["algorithm"], {})[(r["dataset"], r["seed"])] = e
D = list(P.DATASETS)


def rel(a, b):
    out = []
    for d in D:
        v = [S[a][(d, s)] / S[b][(d, s)] - 1 for s in (0, 1, 2) if (d, s) in S[a] and (d, s) in S[b]]
        out.append(np.mean(v) if len(v) == 3 else np.nan)
    return np.array(out)


def summ(a, b):
    r = rel(a, b)
    ok = ~np.isnan(r)
    p = wilcoxon(r[ok], alternative="less").pvalue if ok.sum() >= 5 else np.nan
    return r, int((r[ok] < 0).sum()), int(ok.sum()), float(np.nanmean(r)), float(p)


out = {}
print("per-dataset relative error of ROF (mean over seeds 0-2):")
cmp = [("ROF", b) for b in ("RBF", "RAW", "ADD", "CatBoost", "XGBoost", "RandomForest", "SVM", "MLP")]
tab = {}
for a, b in cmp:
    if b not in S:
        continue
    r, w, n, m, p = summ(a, b)
    tab[b] = r
    out[f"{a} vs {b}"] = dict(better=w, n=n, mean=m, p_one_sided=p, per_dataset=dict(zip(D, np.round(r, 4).tolist())))
    print(f"  vs {b:12s}: better on {w}/{n}, mean {m:+.2%}, Wilcoxon one-sided p={p:.4f}")
print("\n" + "dataset".ljust(22) + "".join(b[:8].rjust(10) for b in tab))
for i, d in enumerate(D):
    print(d.ljust(22) + "".join(f"{tab[b][i]:+10.1%}" for b in tab))
g1 = out["ROF vs RBF"]
g1p = g1["better"] >= 10 and g1["mean"] <= -0.05 and g1["p_one_sided"] < 0.05
g2 = out["ROF vs RAW"]
g2p = g2["better"] >= 9 and g2["mean"] <= -0.02
g3 = out["ROF vs CatBoost"]
g3p = g3["better"] >= 5 and g3["mean"] <= 0.03
print(f"\nG1 (vs RBF-GP: >=10/14 better, mean <= -5%, p<0.05): {'PASS' if g1p else 'FAIL'}")
print(f"G2 (vs RAW: >=9/14 better, mean <= -2%): {'PASS' if g2p else 'FAIL'}")
print(f"G3 (vs CatBoost: >=5/14 better, mean <= +3%): {'PASS' if g3p else 'FAIL'}")
out["gates"] = dict(G1=g1p, G2=g2p, G3=g3p)
json.dump(out, open(os.path.join(ROOT, "results", "round8_rof", "stats.json"), "w"), indent=1)
