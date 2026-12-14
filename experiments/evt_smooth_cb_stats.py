"""Decisions of docs/evt_smooth_catboost_plan.md.  python evt_smooth_stats.py ../results/round3c/smooth.jsonl"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from evt_bench import CLF, REG, STRONG

path = sys.argv[1]
S = pd.DataFrame([json.loads(l) for l in open(path)])
if "error" in S and S["error"].notna().any():
    print("ERRORS\n", S[S["error"].notna()].to_string())
B = pd.DataFrame([json.loads(l) for l in open("../results/round3b/bench.jsonl")])
D = pd.concat([S[S.method.isin(["S-CatBoost", "T-CatBoost", "CB-tau0-check"])], B], ignore_index=True)
D["score"] = np.where(D.task == "clf", D["logloss"], D["rmse"])
M = D.groupby(["dataset", "method"]).score.mean().unstack().loc[CLF + REG]
chk = (S[S.method == "CB-tau0-check"].set_index(["dataset", "seed"]).eval("logloss.fillna(rmse)", engine="python")
       if False else None)
diff = (M["CB-tau0-check"] / M["CatBoost"] - 1).abs().max()
print(f"sanity: max |tau0 / round-3b CatBoost - 1| = {diff:.2e}")


def test(a, b, rows):
    r = (M.loc[rows, a] / M.loc[rows, b] - 1).to_numpy()
    nz = r[r != 0]
    pb = wilcoxon(nz, alternative="less").pvalue if len(nz) else 1.0
    pw = wilcoxon(nz, alternative="greater").pvalue if len(nz) else 1.0
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(r, (10000, len(r))), axis=1)
    return dict(median_r=np.median(r), ci_lo=np.quantile(boot, .025), ci_hi=np.quantile(boot, .975),
                wins=int((r < 0).sum()), losses=int((r > 0).sum()), p_better=pb, p_worse=pw)


m1 = test("S-CatBoost", "CatBoost", CLF + REG)
m2 = test("S-CatBoost", "T-CatBoost", CLF)
print("M1 S-CatBoost vs its hard CatBoost:", {k: round(v, 4) for k, v in m1.items()},
      "->", "PASS" if m1["p_better"] < 0.05 and m1["median_r"] < 0 else "FAIL")
print("M2 S-CatBoost vs T-CatBoost (clf):", {k: round(v, 4) for k, v in m2.items()},
      "->", "PASS" if m2["p_better"] < 0.05 else "FAIL")
print("T-CatBoost vs CatBoost (clf):", {k: round(v, 4) for k, v in test("T-CatBoost", "CatBoost", CLF).items()})
P = ["S-CatBoost", "E1-EvBoostSoft", "XGBoost", "LightGBM", "CatBoost", "HistGB", "RandomForest", "ExtraTrees", "Linear"]
ranks = M[P].rank(axis=1).mean().sort_values()
rows = []
for b in STRONG:
    t = test("S-CatBoost", b, CLF + REG); t["baseline"] = b; rows.append(t)
T = pd.DataFrame(rows).set_index("baseline")


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj


T["p_better_holm"] = holm(T.p_better); T["p_worse_holm"] = holm(T.p_worse)
sb = [b for b in T.index if T.loc[b, "p_better_holm"] < 0.05 and T.loc[b, "median_r"] < 0]
sw = [b for b in T.index if T.loc[b, "p_worse_holm"] < 0.05]
pos = list(ranks.index).index("S-CatBoost") + 1
if len(sb) >= 3:
    v = "PASS"
elif pos <= 3 or len(sb) >= 1:
    v = "Promising"
elif len(sw) >= 3 or (not sb and ranks["S-CatBoost"] > 4.5):
    v = "FAIL"
else:
    v = "Inconclusive"
pd.set_option("display.width", 220)
print("\nmeans\n", M[P + ["T-CatBoost"]].round(4).to_string())
print("\nmean rank\n", ranks.round(2).to_string())
print("\nS-CatBoost vs strong\n", T.round(4).to_string())
print("chosen tau per dataset:\n", S[S.method == "S-CatBoost"].groupby("dataset").tau.apply(list).to_string())
print(f"\nsig better: {sb}  sig worse: {sw}  rank position {pos}  -> COMPETITIVENESS {v}")
out = path.replace(".jsonl", "")
M.to_csv(out + "_means.csv"); T.to_csv(out + "_tests.csv"); ranks.to_csv(out + "_ranks.csv")
open(out + "_verdict.txt", "w").write(f"M1={m1}\nM2={m2}\nsig_better={sb}\nsig_worse={sw}\nposition={pos}\nverdict={v}\n")
