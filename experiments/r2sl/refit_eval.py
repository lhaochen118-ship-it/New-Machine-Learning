"""Scores the R2SL refit amendment (docs/r2sl/amendment_refit.md) against CB_FULL."""
import collections, json, os, sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "r2sl", "refit", "runs.jsonl")
SEEDS = range(int(sys.argv[2])) if len(sys.argv) > 2 else range(5)
E = collections.defaultdict(dict)
G = collections.defaultdict(list)
for r in map(json.loads, open(F)):
    if r["status"] == "ok":
        E[r["model"]][(r["dataset"], r["seed"])] = r["test_mse"]
        if "gamma" in r:
            G[r["model"]].append(r["gamma"])
ds = sorted({d for d, _ in E["CB_FULL"]})


def holm(p):
    o, m, out, run = np.argsort(p), len(p), np.empty(len(p)), 0
    for i, k in enumerate(o):
        run = max(run, min(1, (m - i) * p[k]))
        out[k] = run
    return out


res = {}
for a in ["R2SL_E", "R2SL_REFIT", "R2SL_REFIT_CV"]:
    keep = [d for d in ds if all((d, s) in E[a] for s in SEEDS) and all((d, s) in E["CB_FULL"] for s in SEEDS)]
    rel = np.array([np.mean([E[a][(d, s)] / E["CB_FULL"][(d, s)] - 1 for s in SEEDS]) for d in keep])
    nz = rel[rel != 0]
    p = wilcoxon(nz, alternative="less").pvalue if len(nz) >= 2 else 1.0
    res[a] = (keep, rel, p)
hp = dict(zip(["R2SL_REFIT", "R2SL_REFIT_CV"], holm(np.array([res[a][2] for a in ["R2SL_REFIT", "R2SL_REFIT_CV"]]))))
for a, (keep, rel, p) in res.items():
    w, l = int((rel < 0).sum()), int((rel > 0).sum())
    m = rel.mean() if len(rel) else np.nan
    print(f"{a} vs CB_FULL: n={len(keep)} W/T/L {w}/{len(rel)-w-l}/{l} mean {m*100:+.2f}% median {np.median(rel)*100:+.2f}% "
          f"p {p:.4f}" + (f" Holm {hp[a]:.4f}" if a in hp else "") + (f"  gamma>0 in {np.mean(np.array(G[a])>0)*100:.0f}% of fits" if G[a] else ""))
    print("   ", "  ".join(f"{d[:12]} {r*100:+.2f}" for d, r in zip(keep, rel)))
    if a in hp:
        h, full = hp[a], len(keep) == len(ds)
        t = ("incomplete" if not full else "Strong Success" if h < .05 and m < 0 else "Promising"
             if m < 0 and (h < .10 or w > l) else "Inconclusive" if abs(m) <= .005 else "Failed"
             if m > .01 and l > w else "mildly negative -> try more variants")
        print("    tier:", t)
