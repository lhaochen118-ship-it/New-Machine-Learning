"""D1 of PREREG.md: obliqueness index of the 3 EGOP directions EGA uses, seed 0, on every dataset.

    python -m benchmark.ega_study.diag --jobs 4

O = sum_j lam_j (1 - max_i V_ij^2) / sum_j lam_j over the top 3 directions (standardised coordinates).
O near 0: each direction is close to one original feature axis.
"""
import argparse
import json

import numpy as np
from joblib import Parallel, delayed

from benchmark import protocol as P


def one(name):
    from benchmark.plugins.ega_plugin import seed_and_directions
    task, X, y, names = P.load(name)
    Xtr, ytr = P.split(task, X, y, 0)[:2]
    d, _ = seed_and_directions(Xtr, ytr, task, 0)
    V, lam = d["V"], d["eigvals"][:3]
    O = float((lam * (1 - (V ** 2).max(0))).sum() / lam.sum())
    return dict(dataset=name, obliqueness=O, top_feature=[names[i] for i in np.abs(V).argmax(0)],
                top3_share=float(lam.sum() / d["eigvals"].sum()), p=X.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="benchmark/ega_study/results/diag.jsonl")
    a = ap.parse_args()
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(n) for n in P.ALL)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
