"""Gate summary for experiments/round5_smooth_blend.py (gates fixed before the run)."""
import json
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in rows:
    by[r["ds"]].append(r)
real = [d for d in by if d not in ("friedman1", "steps")]


def ratio(d, num, den):
    return float(np.mean([r[num] / r[den] for r in by[d]]))


print("%-13s %5s %8s %8s %8s %8s %8s  %s" % ("dataset", "n", "SMO/base", "MLP/base", "BLD/base", "BLD/best", "s picked", "a picked"))
for d in sorted(by, key=lambda d: (d in real, d)):
    print("%-13s %5d %8.4f %8.4f %8.4f %8.4f %8s  %s" % (
        d, len(by[d]), ratio(d, "smo_test", "base_test"), ratio(d, "mlp_test", "base_test"),
        ratio(d, "blend_test", "base_test"), ratio(d, "blend_test", "single_test"),
        ",".join("%g" % r["smo_s"] for r in by[d]), ",".join("%.2f" % r["blend_a"] for r in by[d])))
smo = [ratio(d, "smo_test", "base_test") for d in real]
bld = [ratio(d, "blend_test", "single_test") for d in real]
print()
if "friedman1" in by:
    v = ratio("friedman1", "smo_test", "base_test")
    print("SMO S1 friedman1 ratio %.4f (<= 0.95): %s" % (v, "PASS" if v <= .95 else "FAIL"))
if "steps" in by:
    v = ratio("steps", "smo_test", "base_test")
    print("SMO S2 steps ratio %.4f (<= 1.01): %s" % (v, "PASS" if v <= 1.01 else "FAIL"))
w, m = sum(x < 1 for x in smo), float(np.mean(smo))
print("SMO S3 real better %d/%d, mean %.4f (>=5/7 and <= 0.99): %s" % (w, len(smo), m, "PASS" if w >= 5 and m <= .99 else "FAIL"))
w, m = sum(x < 1 for x in bld), float(np.mean(bld))
print("BLD B1 real better than best-of-two %d/%d, mean %.4f (>=5/7 and <= 0.97): %s" % (w, len(bld), m, "PASS" if w >= 5 and m <= .97 else "FAIL"))
