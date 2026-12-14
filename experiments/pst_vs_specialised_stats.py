"""Rank PST among the 5 best-suited algorithms per dataset (docs/pst_vs_specialised_plan.md)."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

POOL = ["XGBoost", "LightGBM", "CatBoost", "HistGB", "RandomForest", "ExtraTrees", "Linear", "MLP", "kNN"]
new = pd.read_json(sys.argv[1], lines=True)
w0 = pd.read_json("../results/round4_pst/wave0.jsonl", lines=True)
b = pd.read_json("../results/round3b/bench.jsonl", lines=True)
D = pd.concat([new, w0[w0.method == "PST"], b[b.method.isin(POOL)]], ignore_index=True)
if "error" in D and D["error"].notna().any():
    print("errors:\n", D[D["error"].notna()][["dataset", "method", "seed", "error"]].to_string())
    D = D[D["error"].isna()]
D["s"] = D["logloss"].fillna(D["rmse"])
if "val_best" in D:
    D["v"] = D["val_best"]
test = D.groupby(["dataset", "method"]).s.mean().unstack()
val = D.groupby(["dataset", "method"]).v.mean().unstack()
rows, ranks, chosen = [], {}, {}
for ds in test.index:
    top5 = val.loc[ds, POOL].dropna().sort_values().index[:5].tolist()  # picked on validation only
    chosen[ds] = top5
    cols = ["PST"] + top5
    t = test.loc[ds, cols]
    rk = t.rank()
    ranks[ds] = rk["PST"]
    best = top5[0]
    rows.append({"dataset": ds, "task": D[D.dataset == ds].task.iloc[0], "PST": t["PST"],
                 "best specialised (val)": best, "its score": t[best], "r vs it %": 100 * (t["PST"] / t[best] - 1),
                 "best on test": t[top5].idxmin(), "PST rank of 6": rk["PST"],
                 "PST beats": sum(t["PST"] < t[c] for c in top5)})
T = pd.DataFrame(rows).set_index("dataset")
pd.set_option("display.width", 250)
print("5 best-suited algorithms per dataset (chosen on validation):")
for ds, c in chosen.items():
    print(f"  {ds}: {', '.join(c)}")
print("\n", T.round(5).to_string())
r = T["r vs it %"] / 100
nz = r[r != 0]
print(f"\nPST mean rank among 6: {T['PST rank of 6'].mean():.2f}; ranked 1st on {(T['PST rank of 6'] == 1).sum()} of {len(T)}")
print(f"PST vs best specialised (val-chosen): better on {(r < 0).sum()}/{len(r)}, median r {100 * r.median():.2f}%, "
      f"Wilcoxon p(better) {wilcoxon(nz, alternative='less').pvalue:.4f}, p(worse) {wilcoxon(nz, alternative='greater').pvalue:.4f}")
# overall ranking of every algorithm over all 14 datasets (each algorithm's own rank per dataset)
allm = ["PST"] + POOL
R = test[allm].rank(axis=1)
print("\nmean rank over 14 datasets among all 10 algorithms:\n", R.mean().sort_values().round(2).to_string())
pairs = []
for c in POOL:
    d = (test["PST"] / test[c] - 1)
    d = d[d != 0]
    pairs.append({"vs": c, "PST better on": int((d < 0).sum()), "median r %": 100 * d.median(),
                  "p better": wilcoxon(d, alternative="less").pvalue, "p worse": wilcoxon(d, alternative="greater").pvalue})
P = pd.DataFrame(pairs).set_index("vs")
p = P["p worse"].values
o = np.argsort(p)
adj = np.empty_like(p)
run = 0
for k, i in enumerate(o):
    run = max(run, min(1, (len(p) - k) * p[i]))
    adj[i] = run
P["p worse (Holm)"] = adj
p = P["p better"].values
o = np.argsort(p)
adj = np.empty_like(p)
run = 0
for k, i in enumerate(o):
    run = max(run, min(1, (len(p) - k) * p[i]))
    adj[i] = run
P["p better (Holm)"] = adj
print("\nPST against each algorithm over 14 datasets:\n", P.round(4).to_string())
out = sys.argv[1].replace(".jsonl", "")
T.to_csv(out + "_per_dataset.csv")
P.to_csv(out + "_pairwise.csv")
R.mean().sort_values().to_csv(out + "_mean_rank.csv")
