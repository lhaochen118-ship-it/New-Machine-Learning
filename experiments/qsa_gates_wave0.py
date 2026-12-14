"""Chấm cổng Wave 0 đúng như docs/qsa_experiment_plan.md (đăng ký trước)."""
import json, sys
import numpy as np, pandas as pd

ref = pd.read_csv("../results/main.csv")
ref = ref[(ref.corruption == "clean") & ref.seed.isin([0, 1, 2])]
w0 = pd.DataFrame([json.loads(l) for l in open("../results/round2/wave0.jsonl")])
CLF, REG = ["breast_cancer", "wine"], ["diabetes", "friedman1", "mixed_smoothness"]

def mean(df, meth, ds, col):
    return df[(df.method == meth) & (df.dataset.isin(ds))][col]

csak_ll = mean(ref, "CSAK", CLF, "logloss").mean()
csak_ft = mean(ref, "CSAK", CLF + REG, "fit_s").median()
out = []
for meth in ["D1-QSGroupAdditive", "D2-LaplaceCSAK", "D3-QSRandomPairs", "D4-QSPairScreen"]:
    r = {"method": meth}
    ll = mean(w0, meth, CLF, "logloss").mean()
    r["G0.2 logloss_new"] = ll; r["G0.2 logloss_CSAK"] = csak_ll
    r["G0.2 ratio"] = ll / csak_ll; r["G0.2"] = ll <= 0.8 * csak_ll
    if meth != "D2-LaplaceCSAK":
        ok = True
        for ds in REG:
            a = mean(w0, meth, [ds], "rmse").mean(); b = mean(ref, "CSAK", [ds], "rmse").mean()
            r[f"G0.3 {ds} ratio"] = a / b; ok &= a <= 1.05 * b
        r["G0.3"] = ok
        ft = mean(w0, meth, CLF + REG, "fit_s").median()
        r["G0.4 fit_med"] = ft; r["G0.4 CSAK"] = csak_ft; r["G0.4"] = ft <= csak_ft
    else:
        ft = mean(w0, meth, CLF, "fit_s").median(); c = mean(ref, "CSAK", CLF, "fit_s").median()
        r["G0.4 fit_med"] = ft; r["G0.4 CSAK"] = c; r["G0.4"] = ft <= 3 * c
    out.append(r)
df = pd.DataFrame(out).set_index("method").T
print(df.to_string())
df.to_csv("../results/round2/wave0_gates.csv")
