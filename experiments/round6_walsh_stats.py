"""Gates for Walsh Wave 0 (docs/round6_plan.md). python experiments/round6_walsh_stats.py"""
import json
import collections

import numpy as np
from scipy.stats import wilcoxon

R = collections.defaultdict(dict)
for l in open("results/round6_newalgo/walsh_wave0.jsonl"):
    r = json.loads(l)
    R[(r["depth"], r["rho"])][(r["dataset"], r["seed"])] = r
ds = sorted({d for d, _ in R[(6, 1.0)]})


def rel(a, b, key="err"):
    return {d: float(np.mean([R[a][(d, s)][key] / R[b][(d, s)][key] - 1 for s in (0, 1, 2)
                              if (d, s) in R[a] and (d, s) in R[b]])) for d in ds}


out = {}
for a, b in [((6, 0.5), (6, 1.0)), ((6, 0.25), (6, 1.0)), ((8, 0.5), (8, 1.0)), ((8, 1.0), (6, 1.0))]:
    r, s = rel(a, b), rel(a, b, "sec")
    x = np.array([r[d] for d in ds])
    p = wilcoxon(x, alternative="less").pvalue if np.any(x != 0) else 1.0
    out[f"{a} vs {b}"] = dict(r=r, sec=s, mean=float(x.mean()), better=int((x < 0).sum()), p=float(p))
    print(f"{a} vs {b}: mean {100 * x.mean():+.2f}%  better {int((x < 0).sum())}/{len(ds)}  p(one-sided) {p:.3f}  "
          f"sec mean {100 * np.mean(list(s.values())):+.2f}%")
    print("   " + "  ".join(f"{d} {100 * r[d]:+.2f}" for d in ds))
g1 = out["(6, 0.5) vs (6, 1.0)"]
print("\nG1 (rho 0.5 vs 1 at depth 6: mean <= -1% and better on >= 5/6):",
      "PASS" if g1["mean"] <= -0.01 and g1["better"] >= 5 else "FAIL")
g6, g8 = out["(6, 0.5) vs (6, 1.0)"]["r"], out["(8, 0.5) vs (8, 1.0)"]["r"]
k = sum(g8[d] < g6[d] for d in ds)
print(f"G2 (gain larger at depth 8 on >= 4/6): {k}/6 ->", "PASS" if k >= 4 else "FAIL")
json.dump(out, open("results/round6_newalgo/walsh_wave0_stats.json", "w"), indent=1)
