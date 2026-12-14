"""Summarise results/round4_directions/wos_sanity.jsonl against the sanity gates S1-S3."""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    by[(r["ds"], r["seed"])].append(r)


def pick(rs):
    return min(rs, key=lambda r: r["val"])


per_ds = defaultdict(list)
matched = defaultdict(list)
chosen = defaultdict(list)
for (ds, s), rs in sorted(by.items()):
    iso = [r for r in rs if r["method"] == "ISO"]
    wos = [r for r in rs if r["method"] == "WOS"] + [r for r in iso if r["cfg"]["lam"] == 3]
    if len(iso) < 12 or len(wos) < 12:
        continue
    bi, bw = pick(iso), pick(wos)
    per_ds[ds].append(bw["test"] / bi["test"])
    chosen[ds].append((bw["cfg"]["depth"], bw["cfg"]["rho"], bi["cfg"]["depth"], bi["cfg"]["lam"]))
    for d in (4, 6, 8):
        base = [r for r in iso if r["cfg"]["depth"] == d and r["cfg"]["lam"] == 3][0]
        cand = pick([r for r in wos if r["cfg"]["depth"] == d])
        matched[ds].append(cand["test"] / base["test"])

print(f"{'dataset':14s} {'n':>2s} {'WOS/ISO (selected)':>19s} {'matched depth, lam=3':>21s}  chosen (WOS depth,rho | ISO depth,lam)")
for ds, v in per_ds.items():
    print(f"{ds:14s} {len(v):2d} {np.mean(v):19.4f} {np.mean(matched[ds]):21.4f}  {chosen[ds]}")
real = [d for d in per_ds if d not in ("friedman1", "order4")]
if "friedman1" in per_ds:
    print("S1 friedman1 mean ratio <= 0.99:", round(np.mean(per_ds["friedman1"]), 4), np.mean(per_ds["friedman1"]) <= 0.99)
if "order4" in per_ds:
    print("S2 order4 mean ratio <= 1.005:", round(np.mean(per_ds["order4"]), 4), np.mean(per_ds["order4"]) <= 1.005)
wins = sum(np.mean(per_ds[d]) < 1 for d in real)
print(f"S3 real datasets where WOS better: {wins}/{len(real)}  (gate >= 5/7)")
