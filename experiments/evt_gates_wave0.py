"""Score the Wave 0 gates exactly as pre-registered in docs/evt_experiment_plan.md.
Usage (from experiments/): python evt_gates_wave0.py ../results/round3/wave0.jsonl <tests_passed 0|1>"""
import json
import sys

import numpy as np
import pandas as pd

from evt_methods import ABLATION_OF, CANDIDATES

path, tests_ok = sys.argv[1], sys.argv[2] == "1"
df = pd.DataFrame([json.loads(l) for l in open(path)])
if "error" in df:
    err = df[df["error"].notna()]
    if len(err):
        print("ERRORS:\n", err[["dataset", "method", "seed", "error"]].to_string())
df["score"] = np.where(df.task == "clf", df.logloss, df.rmse)
DATA = ["breast_cancer", "wine", "diabetes", "friedman1"]
out = []
for c in CANDIDATES:
    a = ABLATION_OF[c]
    r = {"method": c, "G0.1 tests": tests_ok}
    sc = df[df.method == c].set_index(["dataset", "seed"]).score
    sa = df[df.method == a].set_index(["dataset", "seed"]).score
    ratio = (sc / sa).dropna()
    r["G0.2 mean ratio vs " + a] = ratio.mean(); r["G0.2 cells"] = len(ratio)
    r["G0.2"] = bool(len(ratio) == 12 and ratio.mean() <= 0.98)
    g = []
    for ds in DATA:
        m = df[(df.dataset == ds)].groupby("method").score.mean()
        rr = m[c] / min(m["HistGB"], m["LightGBM"]); r[f"G0.3 {ds}"] = rr; g.append(rr)
    r["G0.3 geomean"] = float(np.exp(np.mean(np.log(g)))); r["G0.3"] = r["G0.3 geomean"] <= 1.05
    r["G0.4 median fit s"] = df[df.method == c].fit_s.median(); r["G0.4"] = r["G0.4 median fit s"] <= 120
    r["PASS"] = r["G0.1 tests"] and r["G0.2"] and r["G0.3"] and r["G0.4"]
    out.append(r)
res = pd.DataFrame(out).set_index("method").T
print(res.to_string())
res.to_csv(path.replace(".jsonl", "_gates.csv"))
