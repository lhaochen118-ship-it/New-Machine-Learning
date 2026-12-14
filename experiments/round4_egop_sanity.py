"""Round 4 (directions thread), quick mechanism check for D2 = EGOP feature augmentation.

NOT a benchmark. Same pure-numpy oblivious booster as round4_wos_sanity.py (ISO leaves).
PLAIN: booster on the standardised features X.
AUG:   booster on [X, X V_k], where V_k are the top-k eigenvectors of the expected gradient outer
       product E[grad f grad f^T] of a pilot booster fitted on the training rows only. Gradients
       come from central differences with step h (standardised units), since trees are flat a.e.
This is close to JARF (arXiv 2512.08306), which *replaces* X by X H; here X is kept.
Usage: python round4_egop_sanity.py DATA_DIR OUT.jsonl
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

import round4_wos_sanity as W

GRID = [dict(depth=d, lam=3.0) for d in (4, 6)]
K, H_STEP, N_EGOP = 3, 0.25, 2000
REAL = W.REAL


def fit(Xtr, ytr, Xva, yva, cfg):
    """Return a predictor fitted with early stopping on (Xva, yva); targets already standardised."""
    edges = [np.unique(np.quantile(Xtr[:, j], np.linspace(0, 1, W.B + 1)[1:-1])) for j in range(Xtr.shape[1])]

    def bz(X):
        return np.stack([np.searchsorted(edges[j], X[:, j], side="right") for j in range(X.shape[1])], 1)

    btr, bva = bz(Xtr), bz(Xva)
    F, Fv, h = np.zeros(len(ytr)), np.zeros(len(yva)), np.ones(len(ytr))
    trees, best, best_n, wait = [], np.inf, 0, 0
    for it in range(W.MAX_ROUNDS):
        g = F - ytr
        sp, cell = W.fit_tree(btr, g, h, cfg["depth"], cfg["lam"])
        w = W.leaves(cell, g, h, sp, cfg["depth"], cfg["lam"], 1.0)
        trees.append((sp, w))
        F += W.LR * w[cell]
        Fv += W.LR * w[W.route(bva, sp)]
        v = np.sqrt(np.mean((Fv - yva) ** 2))
        if v < best - 1e-9:
            best, best_n, wait = v, it + 1, 0
        else:
            wait += 1
            if wait >= W.PATIENCE:
                break
    trees = trees[:best_n]

    def predict(X):
        b = bz(X)
        out = np.zeros(len(X))
        for sp, w in trees:
            out += W.LR * w[W.route(b, sp)]
        return out

    return best, predict


def select(Xtr, ytr, Xva, yva):
    return min((fit(Xtr, ytr, Xva, yva, c) for c in GRID), key=lambda t: t[0])


def egop_dirs(pred, Xtr, seed):
    rng = np.random.default_rng(seed)
    Xs = Xtr[rng.permutation(len(Xtr))[:N_EGOP]]
    p = Xs.shape[1]
    Gr = np.empty((len(Xs), p))
    for j in range(p):
        e = np.zeros(p)
        e[j] = H_STEP
        Gr[:, j] = (pred(Xs + e) - pred(Xs - e)) / (2 * H_STEP)
    M = Gr.T @ Gr / len(Xs)
    val, vec = np.linalg.eigh(M)
    return vec[:, ::-1][:, :K], val[::-1]


def job(args):
    ddir, ds, seed = args
    data = W.synth_ridge(seed) if ds == "ridge" else W.load_real(ddir, ds, seed)
    Xtr, ytr, Xva, yva, Xte, yte = data
    mu_x, sd_x = Xtr.mean(0), Xtr.std(0) + 1e-12
    Xtr, Xva, Xte = (Xtr - mu_x) / sd_x, (Xva - mu_x) / sd_x, (Xte - mu_x) / sd_x
    mu, sd = ytr.mean(), ytr.std()
    ytr, yva, yte = (ytr - mu) / sd, (yva - mu) / sd, (yte - mu) / sd
    t = time.time()
    _, plain = select(Xtr, ytr, Xva, yva)
    rmse_plain = np.sqrt(np.mean((plain(Xte) - yte) ** 2))
    V, ev = egop_dirs(plain, Xtr, seed)
    aug = lambda X: np.hstack([X, X @ V])
    _, pa = select(aug(Xtr), ytr, aug(Xva), yva)
    rmse_aug = np.sqrt(np.mean((pa(aug(Xte)) - yte) ** 2))
    share = float(ev[:K].sum() / ev.sum())
    return dict(ds=ds, seed=seed, plain=rmse_plain, aug=rmse_aug, ratio=rmse_aug / rmse_plain,
                egop_top3_share=share, v1=np.round(V[:, 0], 3).tolist(), sec=time.time() - t)


def synth_ridge(seed):
    rng = np.random.default_rng(200 + seed)
    n = 8000
    X = rng.normal(size=(n, 8))
    u = (X[:, 0] + X[:, 1] + X[:, 2]) / np.sqrt(3)
    u2 = (X[:, 3] - X[:, 4]) / np.sqrt(2)
    y = np.sin(3 * u) + u2 ** 2 + 0.3 * rng.normal(size=n)
    return X[:2000], y[:2000], X[2000:3000], y[2000:3000], X[3000:], y[3000:]


W.synth_ridge = synth_ridge

if __name__ == "__main__":
    ddir, out = sys.argv[1], sys.argv[2]
    jobs = [(ddir, "ridge", s) for s in (0, 1, 2)] + [(ddir, r, s) for r in REAL for s in (0, 1)]
    with Pool(4) as pool, open(out, "w") as fh:
        for r in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["ds"], r["seed"], round(r["ratio"], 4), flush=True)
