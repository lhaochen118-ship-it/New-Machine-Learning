"""Synthetic multi-index study for EGA (benchmark/ega_study/PREREG.md, part S).

    python -m benchmark.ega_study.synthetic --jobs 4 --out benchmark/ega_study/results/synthetic.jsonl

Data: x ~ N(0, I_10). The signal depends on x only through k* = 1 or 2 directions W (10 x k*):
    g1 (k*=1): f = tanh(2 u1) + 0.3 u1                      u = W^T x
    g2 (k*=2): f = u1 u2 + sin(2 u1)
W is either "oblique" (random orthonormal, dense) or "axis" (the first k* coordinate axes, the control).
Regression: y = f + N(0, (0.3 sd f)^2); score = RMSE against the noiseless f, divided by sd f (lower is better).
Classification (g1 only): P(y=1) = sigmoid(3 (f - median f) / sd f); score = test error rate.
n_train in {1000, 5000}, n_test = 5000, seeds 0-4.

Models (all CatBoost with the fixed configuration lr 0.1, depth 6, l2 3 and the benchmark's inner early stopping):
    CB      CatBoost on x
    EGA     EGA-CatBoost exactly as in the benchmark plug-in (pilot tuned over 8 configurations on the inner
            split, EGOP top-3 directions), base CatBoost with the fixed configuration
    RAND    3 random orthonormal directions instead of EGOP
    ORACLE  the true W added as k* columns (upper reference)
Also recorded: sin of the largest principal angle between span(W) and the top-k* EGOP eigenvectors.
"""
import argparse
import json
import os

import numpy as np
from joblib import Parallel, delayed

P_DIM, N_TEST, SEEDS, NS = 10, 5000, [0, 1, 2, 3, 4], [1000, 5000]
CFG = dict(learning_rate=0.1, depth=6, l2_leaf_reg=3)
SETTINGS = [("reg", "g1"), ("reg", "g2"), ("clf", "g1")]


def make_data(task, g, dirtype, n, seed):
    rng = np.random.default_rng(10_000 + 97 * seed + n)
    k = 1 if g == "g1" else 2
    if dirtype == "axis":
        W = np.eye(P_DIM)[:, :k]
    else:
        W, _ = np.linalg.qr(np.random.default_rng(500 + seed).normal(size=(P_DIM, k)))
    X = rng.normal(size=(n + N_TEST, P_DIM))
    U = X @ W
    f = np.tanh(2 * U[:, 0]) + 0.3 * U[:, 0] if g == "g1" else U[:, 0] * U[:, 1] + np.sin(2 * U[:, 0])
    sdf = f.std()
    if task == "reg":
        y = f + rng.normal(scale=0.3 * sdf, size=len(f))
    else:
        pr = 1 / (1 + np.exp(-3 * (f - np.median(f)) / sdf))
        y = (rng.uniform(size=len(f)) < pr).astype(int)
    return X[:n], y[:n], X[n:], y[n:], f[n:], W, sdf


def score(task, model, Xte, yte, fte, sdf):
    p = np.asarray(model.predict(Xte)).ravel()
    if task == "reg":
        return float(np.sqrt(np.mean((p - fte) ** 2)) / sdf)
    return float(np.mean(p.astype(int) != yte))


def sin_angle(A, B):
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.sqrt(max(0.0, 1 - s.min() ** 2)))


def cell(task, g, dirtype, n, seed):
    from benchmark.plugins.ega_plugin import EGAModel
    from benchmark.plugins.ega_variants import EGAVariant, egop
    from benchmark.plugins._common import inner_split, fit_catboost

    Xtr, ytr, Xte, yte, fte, W, sdf = make_data(task, g, dirtype, n, seed)
    out = dict(task=task, g=g, dirtype=dirtype, n=n, seed=seed)
    Xf, Xe, yf, ye = inner_split(Xtr, ytr, task, seed)
    cb = fit_catboost(task, seed, CFG, Xf, yf, Xe, ye)[0]
    out["CB"] = score(task, cb, Xte, yte, fte, sdf)
    ega = EGAModel(task=task, seed=seed, cfg=CFG).fit(Xtr, ytr)
    out["EGA"] = score(task, ega, Xte, yte, fte, sdf)
    rnd = EGAModel(task=task, seed=seed, cfg=CFG, directions="rand").fit(Xtr, ytr)
    out["RAND"] = score(task, rnd, Xte, yte, fte, sdf)
    orc = EGAVariant(task=task, seed=seed, cfg=CFG)
    orc.mu_, orc.sd_, orc.V_ = np.zeros(P_DIM), np.ones(P_DIM), W
    Xa = orc._aug(Xtr)
    Af, Ae, af, ae = inner_split(Xa, ytr, task, seed)
    orc.model_ = fit_catboost(task, seed, CFG, Af, af, Ae, ae)[0]
    out["ORACLE"] = score(task, orc, Xte, yte, fte, sdf)
    # subspace recovery: EGOP of the tuned pilot used by EGA, in the same (standardised) coordinates
    k = W.shape[1]
    Ws = W * ega.sd_[:, None]  # u = W^T x = (W * sd)^T z + const
    out["sin_angle"] = sin_angle(ega.V_[:, :k], Ws)
    out["egop_top3_share"] = float(ega.eigvals_[:3].sum() / ega.eigvals_.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="benchmark/ega_study/results/synthetic.jsonl")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cells = [(t, g, d, n, s) for t, g in SETTINGS for d in ["oblique", "axis"] for n in NS for s in SEEDS]
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(cell)(*c) for c in cells)
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print("finished", len(res))


if __name__ == "__main__":
    main()
