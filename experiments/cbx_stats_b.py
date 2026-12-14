"""Gate for CBX addendum 1 (docs/cbx_plan.md, fixed before the B runs).

Bk = A8 with one component restored. r_d(Bk) is the per-dataset error ratio to A0, g_d = r_d(A8).
Component k restores materially if mean_d r_d(Bk) <= 0.5 * mean_d g_d (on the datasets Bk was run on)
and the one-sided Wilcoxon test "Bk better than A8" has Holm-adjusted p (6 tests) < 0.05.

    python experiments/cbx_stats_b.py results/round5_cbx
"""
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cbx_stats import holm, load, per_ds  # noqa: E402

NAMES = {"B2": "random_strength 1", "B3": "bootstrap MVS", "B4": "254 borders", "B5": "GreedyLogSum",
         "B6": "Cosine score", "B7": "default leaf steps (clf)"}


def main(rdir):
    a0 = load(os.path.join(rdir, "A0.jsonl"))
    a8 = load(os.path.join(rdir, "A8.jsonl"))
    g = per_ds(a8, a0)
    res = {}
    for k in NAMES:
        p = os.path.join(rdir, k + ".jsonl")
        if not os.path.exists(p):
            continue
        b = load(p)
        r = per_ds(b, a0)
        ds = sorted(r)
        x = np.array([r[d] for d in ds])
        gx = np.array([g[d] for d in ds])
        vs8 = per_ds(b, a8)
        y = np.array([vs8[d] for d in ds])
        p_better = wilcoxon(y, alternative="less").pvalue if np.any(y != 0) else 1.0
        res[k] = dict(r=r, n=len(ds), mean=float(x.mean()), gap=float(gx.mean()),
                      restored=float(1 - x.mean() / gx.mean()), better_than_a8=int((y < 0).sum()),
                      p_better=float(p_better))
    ks = list(res)
    for k, p in zip(ks, holm([res[k]["p_better"] for k in ks])):
        res[k]["p_holm"] = float(p)
    print("%-4s %-24s %3s %9s %9s %9s %6s %9s %9s" % ("var", "restored", "n", "r vs A0", "A8 gap", "share", "<A8",
                                                     "p(better)", "p Holm"))
    for k in ks:
        R = res[k]
        print("%-4s %-24s %3d %+8.2f%% %+8.2f%% %8.0f%% %3d/%-2d %9.4f %9.4f" % (
            k, NAMES[k], R["n"], 100 * R["mean"], 100 * R["gap"], 100 * R["restored"], R["better_than_a8"], R["n"],
            R["p_better"], R["p_holm"]))
    print()
    for k in ks:
        R = res[k]
        ok = R["mean"] <= 0.5 * R["gap"] and R["p_holm"] < 0.05
        print(f"{k} ({NAMES[k]}): {'RESTORES MATERIALLY' if ok else 'does not pass'}")
    print()
    ds = sorted(g)
    print("per-dataset r vs A0 (%):")
    print("%-20s%8s" % ("dataset", "A8") + "".join("%8s" % k for k in ks))
    for d in ds:
        print("%-20s%+8.2f" % (d, 100 * g[d]) + "".join(
            "%8s" % ("%+.2f" % (100 * res[k]["r"][d]) if d in res[k]["r"] else "-") for k in ks))
    json.dump(res, open(os.path.join(rdir, "cbx_stats_b.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
