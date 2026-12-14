"""Wave 0 gates for PST (docs/pst_plan.md)."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

path = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "../results/round3b/bench.jsonl"
R = pd.read_json(path, lines=True)
if "error" in R and R["error"].notna().any():
    print("errors:\n", R[R["error"].notna()][["dataset", "method", "seed", "error"]].to_string())
    R = R[R["error"].isna()]
B = pd.read_json(base, lines=True)
B = B[B.method.isin(["LightGBM", "CatBoost"]) & B.dataset.isin(R.dataset.unique())]
D = pd.concat([R, B], ignore_index=True)
D["s"] = D["logloss"].fillna(D["rmse"])
M = D.groupby(["dataset", "method"]).s.mean().unstack()
T = D.groupby(["dataset", "method"]).fit_s_total.median().unstack()
pd.set_option("display.width", 200)
print("mean test score (log loss / RMSE)\n", M.round(5).to_string())


def cmp(a, b):
    r = a / b - 1
    nz = r[r != 0]
    return r, wilcoxon(nz, alternative="less").pvalue, wilcoxon(nz, alternative="greater").pvalue


ref = np.minimum(M["PST-oblivious"], M["PST-free"])
r1, p1, _ = cmp(M["PST"], ref)
r2, p2, _ = cmp(M["PST"], M["LightGBM"])
r3, _, p3w = cmp(M["PST"], M["CatBoost"])
ro, po, _ = cmp(M["PST-oblivious"], M["PST-free"])
print("\nr = PST / reference - 1 (%)")
print(pd.DataFrame({"vs best own endpoint": r1, "vs LightGBM": r2, "vs CatBoost": r3,
                    "oblivious vs free": ro}).mul(100).round(2).to_string())
cost = (T["PST"] / T["CatBoost"]).median()
G1 = (r1 < 0).sum() >= 4 and r1.mean() <= -0.005
G2 = (r2 < 0).sum() >= 5 and p2 < 0.05
G2b = r3.mean() <= 0.01 and p3w >= 0.05
G3 = cost <= 30
print(f"\nG1 mechanism: wins {(r1 < 0).sum()}/6, mean r {r1.mean() * 100:.2f}%, p {p1:.3f} -> {'PASS' if G1 else 'FAIL'}")
print(f"G2 vs LightGBM: wins {(r2 < 0).sum()}/6, mean r {r2.mean() * 100:.2f}%, p {p2:.3f} -> {'PASS' if G2 else 'FAIL'}")
print(f"G2b vs CatBoost: wins {(r3 < 0).sum()}/6, mean r {r3.mean() * 100:.2f}%, p_worse {p3w:.3f} -> {'PASS' if G2b else 'FAIL'}")
print(f"G3 cost: median fit time PST / CatBoost = {cost:.1f}x -> {'PASS' if G3 else 'FAIL'}")
print(f"(context) oblivious vs free in the same engine: wins {(ro < 0).sum()}/6, mean r {ro.mean() * 100:.2f}%, p {po:.3f}")
print("deviation rate of PST by dataset:", R[R.method == "PST"].groupby("dataset").deviation_rate.mean().round(3).to_dict())
ok = G1 and G2 and G2b and G3
print("\nWAVE 0:", "PASS -> run the 14-dataset benchmark" if ok else "FAIL -> stop PST, no 14-dataset run")
