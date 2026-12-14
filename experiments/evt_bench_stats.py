"""Decision rule of docs/evt_benchmark_plan.md (pre-registered).  Usage:
python evt_bench_stats.py ../results/round3b/bench.jsonl"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from evt_bench import CLF, METHODS, REG, STRONG

C = "E1-EvBoostSoft"
path = sys.argv[1]
df = pd.DataFrame([json.loads(l) for l in open(path)])
if "error" in df:
    bad = df[df["error"].notna()]
    if len(bad):
        print("ERRORS\n", bad[["dataset", "method", "seed", "error"]].to_string())
    df = df[df["error"].isna()]
df["score"] = np.where(df.task == "clf", df["logloss"], df["rmse"])
M = df.groupby(["dataset", "method"]).score.mean().unstack()
DS = [d for d in CLF + REG if d in M.index]
M = M.loc[DS, [m for m in METHODS if m in M.columns]]
ranks = M.rank(axis=1).mean().sort_values()
rng = np.random.default_rng(0)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj


rows = []
for B in [m for m in M.columns if m != C]:
    r = (M[C] / M[B] - 1).to_numpy()
    nz = r[r != 0]
    p_better = wilcoxon(nz, alternative="less").pvalue
    p_worse = wilcoxon(nz, alternative="greater").pvalue
    rk = pd.Series(np.abs(nz)).rank().to_numpy()
    rbc = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()  # >0: E1 worse
    boot = np.median(rng.choice(r, (10000, len(r)), replace=True), axis=1)
    rows.append({"baseline": B, "strong": B in STRONG, "median_r": np.median(r), "ci_lo": np.quantile(boot, 0.025),
                 "ci_hi": np.quantile(boot, 0.975), "wins": int((r < 0).sum()), "losses": int((r > 0).sum()),
                 "p_better": p_better, "p_worse": p_worse, "rank_biserial(E1 worse>0)": rbc})
T = pd.DataFrame(rows).set_index("baseline")
s = T[T.strong].index
T.loc[s, "p_better_holm"] = holm(T.loc[s, "p_better"])
T.loc[s, "p_worse_holm"] = holm(T.loc[s, "p_worse"])
sig_better = [b for b in s if T.loc[b, "p_better_holm"] < 0.05 and T.loc[b, "median_r"] < 0]
sig_worse = [b for b in s if T.loc[b, "p_worse_holm"] < 0.05]
rank_c = ranks[C]; pos = list(ranks.index).index(C) + 1
if len(sig_better) >= 3:
    verdict = "PASS"
elif pos <= 3 or len(sig_better) >= 1:
    verdict = "Promising"
elif len(sig_worse) >= 3 or (len(sig_better) == 0 and rank_c > 4.5):
    verdict = "FAIL"
else:
    verdict = "Inconclusive"
pd.set_option("display.width", 200)
print("Mean test score per dataset (log loss / RMSE)\n", M.round(4).to_string())
print("\nMean rank (1 = best)\n", ranks.round(2).to_string())
print("\nE1 vs baselines (r = E1/B - 1, <0 means E1 better)\n", T.round(4).to_string())
print(f"\nsignificantly better than (strong, Holm): {sig_better}\nsignificantly worse than (strong, Holm): {sig_worse}")
print(f"E1 mean rank {rank_c:.2f} (position {pos} of {len(ranks)})  ->  VERDICT: {verdict}")
out = path.replace(".jsonl", "")
M.to_csv(out + "_means.csv"); T.to_csv(out + "_tests.csv"); ranks.to_csv(out + "_ranks.csv")
with open(out + "_verdict.txt", "w") as f:
    f.write(f"verdict={verdict}\nsig_better={sig_better}\nsig_worse={sig_worse}\nmean_rank={rank_c:.3f}\nposition={pos}\n")
