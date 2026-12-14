"""Round 3e statistics (docs/evt_smooth_general_plan.md)."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

MODELS = ["DecisionTree", "RandomForest", "ExtraTrees", "XGBoost", "HistGB"]
path = sys.argv[1]
out = path.replace(".jsonl", "")
R = pd.read_json(path, lines=True)
if "error" in R:
    err = R[R["error"].notna()]
    print("errors:", len(err))
    print(err[["dataset", "model", "seed", "error"]].to_string())
    R = R[R["error"].isna()]
R["s"] = R["logloss"].fillna(R["rmse"])
print("max exact_err by model:", R[R.method == "hard"].groupby("model").exact_err.max().to_dict())
M = R.groupby(["model", "dataset", "method"]).s.mean().unstack()


def test(a, b):
    r = (a / b - 1).dropna()
    rng = np.random.default_rng(0)
    bs = [np.median(rng.choice(r.values, len(r))) for _ in range(5000)]
    nz = r[r != 0]
    p = wilcoxon(nz, alternative="less").pvalue if len(nz) >= 1 else 1.0
    return dict(n=len(r), median_r=r.median(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                wins=int((r < 0).sum()), losses=int((r > 0).sum()), ties=int((r == 0).sum()), p=p)


rows = []
for mo in MODELS:
    if mo not in M.index.get_level_values(0):
        continue
    m = M.loc[mo]
    t1 = test(m["soft"], m["hard"])
    t2 = test(m["soft"], m["temp"]) if "temp" in m else {}
    rows.append({"model": mo, **{f"M1_{k}": v for k, v in t1.items()}, "M2_p": t2.get("p"),
                 "M2_wins": t2.get("wins"), "M2_losses": t2.get("losses")})
T = pd.DataFrame(rows).set_index("model")
p = T["M1_p"].values
o = np.argsort(p)
adj = np.empty_like(p)
run = 0
for k, i in enumerate(o):
    run = max(run, min(1, (len(p) - k) * p[i]))
    adj[i] = run
T["M1_p_holm"] = adj
T["M1_pass"] = (T["M1_p_holm"] < 0.05) & (T["M1_median_r"] <= 0) & (T["M1_wins"] > T["M1_losses"])
pd.set_option("display.width", 250)
print(T.round(4).to_string())
per = ((M["soft"] / M["hard"] - 1) * 100).unstack(0).round(3)
print("\nper-dataset % change soft vs hard (negative = better)\n", per.to_string())
taus = R[R.method == "soft"].groupby(["model", "dataset"]).tau.apply(list).unstack(0)
print("\nchosen tau\n", taus.to_string())
cap = R[R.method == "soft"].groupby("model").tau_cap.apply(lambda c: int(c.notna().sum()))
print("\nruns where the compute cap stopped the tau sweep:", cap.to_dict())
k = int(T["M1_pass"].sum())
verdict = "GENERALISES" if k >= 4 else ("PARTLY GENERALISES" if k >= 2 else "DOES NOT GENERALISE")
print(f"\nM1 passes (Holm) for {k} of {len(T)} models -> {verdict}")
T.to_csv(out + "_tests.csv")
per.to_csv(out + "_per_dataset.csv")
open(out + "_verdict.txt", "w").write(f"M1 passes (Holm) for {k} of {len(T)} models -> {verdict}\n")
