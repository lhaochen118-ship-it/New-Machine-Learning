"""Round 4 (directions thread): data checks behind docs/next_directions_round4.md section 1.

For each of the 14 Grinsztajn datasets of round 3b: share of test rows whose feature vector exactly
matches a training row (random permutation, seed 0, sizes 5000/2500/5000 as in round 3b).
For eye_movements: accuracy of predicting a test label by the label of the training row with the
nearest lineNo (a sequence index), against the majority-class rate.
Usage: python round4_data_checks.py DATA   (DATA holds clf_num/ and reg_num/)
"""
import csv
import os
import sys

import numpy as np

CLF = ["electricity", "MagicTelescope", "house_16H", "pol", "credit", "eye_movements", "california"]
REG = ["cpu_act", "elevators", "Ailerons", "houses", "wine_quality", "Bike_Sharing_Demand", "diamonds"]


def load(ddir, name):
    t = "clf" if name in CLF else "reg"
    with open(os.path.join(ddir, t + "_num", name + ".csv")) as f:
        r = csv.reader(f)
        next(r)
        rows = list(r)
    return np.array([[float(v) for v in x[:-1]] for x in rows]), np.array([x[-1] for x in rows])


def split(N, seed=0):
    p = np.random.default_rng(seed).permutation(N)
    ntr, nva = int(min(5000, .6 * N)), int(min(2500, .2 * N))
    nte = int(min(5000, N - ntr - nva))
    return p[:ntr], p[ntr + nva:ntr + nva + nte]


if __name__ == "__main__":
    ddir = sys.argv[1]
    for name in CLF + REG:
        X, y = load(ddir, name)
        tr, te = split(len(y))
        seen = {tuple(r) for r in X[tr]}
        dup_te = np.mean([tuple(r) in seen for r in X[te]])
        dup_all = 1 - len({tuple(r) for r in X}) / len(y)
        print(f"{name:20s} test rows duplicated in train {dup_te:.3f}   duplicate rows overall {dup_all:.3f}")
    X, y = load(ddir, "eye_movements")
    y = y.astype(float).astype(int)
    tr, te = split(len(y))
    o = np.argsort(X[tr, 0])
    xs, ys = X[tr, 0][o], y[tr][o]
    k = np.clip(np.searchsorted(xs, X[te, 0]), 1, len(xs) - 1)
    near = np.where(np.abs(xs[k] - X[te, 0]) < np.abs(xs[k - 1] - X[te, 0]), k, k - 1)
    print(f"eye_movements: nearest-lineNo label accuracy {np.mean(ys[near] == y[te]):.3f}, "
          f"majority rate {np.bincount(y[te]).max() / len(te):.3f}")
