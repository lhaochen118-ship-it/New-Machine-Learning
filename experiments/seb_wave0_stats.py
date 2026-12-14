"""Gates and tests of SEB Wave 0, exactly as in docs/seb_wave0_plan.md."""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "round4_seb")
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "wave0.jsonl")
rows = [json.loads(l) for l in open(src)]
err = [r for r in rows if "error" in r]
df = pd.DataFrame([r for r in rows if "error" not in r])
df["score"] = np.where(df.task == "clf", df.logloss, df.rmse)
lines = [f"jobs={len(df)} errors={len(err)}"]
means = df.pivot_table(index="dataset", columns="method", values="score", aggfunc="mean")
means.to_csv(os.path.join(OUT, "wave0_means.csv"))
per = df.pivot_table(index=["dataset", "seed"], columns="method", values="score")
tsum = df.pivot_table(index=["dataset", "seed"], columns="method", values="fit_s_total")
rng = np.random.default_rng(0)


def comp(a, b):
    r = (means[a] / means[b] - 1).dropna()
    rp = (per[a] / per[b] - 1).dropna()
    boot = [np.median(rng.choice(r.values, len(r))) for _ in range(5000)]
    p6 = wilcoxon(r.values, alternative="less").pvalue if (r != 0).any() else 1.0
    p18 = wilcoxon(rp.values, alternative="less").pvalue if (rp != 0).any() else 1.0
    return dict(mean_r=r.mean(), median_r=r.median(), ci=(np.percentile(boot, 2.5), np.percentile(boot, 97.5)),
                wins=int((r < 0).sum()), losses=int((r > 0).sum()), p_datasets=p6, p_pairs=p18,
                wins18=int((rp < 0).sum()), per_dataset=r.round(4).to_dict())


def tratio(a, b):
    return float(np.median((tsum[a] / tsum[b]).dropna()))


tests = {}
for a, b in [("HG-LGBM", "LightGBM"), ("SEB-LGBM", "LightGBM"), ("HG-CatBoost", "CatBoost"),
             ("SEB-CatBoost", "CatBoost"), ("HG-CatBoost", "CB-loop"), ("SEB-CatBoost", "CB-loop"),
             ("HG-LGBM", "LGB-check"), ("CB-loop", "CatBoost")]:
    if a in means and b in means:
        tests[f"{a} vs {b}"] = comp(a, b)
for k, v in tests.items():
    lines.append(f"{k}: " + ", ".join(f"{kk}={vv}" for kk, vv in v.items()))

g = {}
c1 = [tests[f"{a} vs LightGBM"] for a in ("HG-LGBM", "SEB-LGBM") if f"{a} vs LightGBM" in tests]
g["G1"] = any(t["wins"] >= 4 and t["mean_r"] <= -0.01 for t in c1)
t2 = tests.get("HG-CatBoost vs CatBoost")
g["G2"] = bool(t2 and t2["wins"] >= 4 and t2["mean_r"] <= -0.005)
r3 = {a: tratio(a, b) for a, b in [("HG-LGBM", "LightGBM"), ("SEB-LGBM", "LightGBM"),
                                    ("HG-CatBoost", "CatBoost"), ("SEB-CatBoost", "CatBoost")] if a in tsum}
r3p = {a: tratio(a, b) for a, b in [("HG-LGBM", "LGB-check"), ("SEB-LGBM", "LGB-check"),
                                     ("HG-CatBoost", "CB-loop"), ("SEB-CatBoost", "CB-loop")] if a in tsum}
g["G3"] = {a: (round(v, 2), v <= 5) for a, v in r3.items()}
g["G3'"] = {a: (round(v, 2), v <= 1.5) for a, v in r3p.items()}
dev = (per["LGB-check"] / per["LightGBM"] - 1).abs()
g["G4"] = (bool((dev <= 1e-3).all()), float(dev.max()))
lines.append("GATES: " + json.dumps(g, default=str))
open(os.path.join(OUT, "wave0_gates.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(means.round(5).to_string())
