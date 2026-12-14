"""Round 4 (directions thread), quick mechanism check for D1 = WOS (Walsh-order shrinkage).

NOT a benchmark. Pure numpy oblivious-tree Newton booster (squared loss), so that the only
difference between ISO and WOS is how the 2^d leaf table of each tree is estimated:

  ISO  w = -G/(H + lam)                         (CatBoost-style l2; isotropic in the Walsh basis)
  WOS  w = Phi beta,  beta = -(Phi^T H Phi + Lam)^{-1} Phi^T G,
       Lam_S = lam * 2^d * rho^(-k(S)),  k(S) = number of distinct features among the splits in S.
       rho = 1 reproduces ISO exactly (Parseval), checked at start-up.

Usage: python round4_wos_sanity.py DATA_DIR OUT.jsonl   (DATA_DIR = folder holding reg_num/*.csv)
Sanity gates S1-S3 were fixed before the run (docs/next_directions_round4.md, section D1).
"""
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

B = 64
MAX_ROUNDS, PATIENCE, LR = 1000, 50, 0.1
ISO_GRID = [dict(depth=d, lam=l, rho=1.0) for d in (4, 6, 8) for l in (1, 3, 10, 30)]
WOS_GRID = [dict(depth=d, lam=3, rho=r) for d in (4, 6, 8) for r in (1.0, 0.5, 0.25, 0.1)]
REAL = ["cpu_act", "elevators", "Ailerons", "houses", "wine_quality", "house_16H", "pol"]


def binize(Xtr, X):
    out = np.empty(X.shape, np.int64)
    for j in range(X.shape[1]):
        e = np.unique(np.quantile(Xtr[:, j], np.linspace(0, 1, B + 1)[1:-1]))
        out[:, j] = np.searchsorted(e, X[:, j], side="right")
    return out


_PHI = {}


def phi(d):
    if d not in _PHI:
        c = np.arange(2 ** d)[:, None]
        s = np.arange(2 ** d)[None, :]
        # chi_S(c) = prod_{j in S} (+1 if bit j of c else -1)
        neg = np.zeros((2 ** d, 2 ** d), int)
        for j in range(d):
            neg += ((s >> j) & 1) * (1 - ((c >> j) & 1))
        _PHI[d] = np.where(neg % 2 == 0, 1.0, -1.0)
    return _PHI[d]


def fit_tree(bins, g, h, d, lam):
    n, p = bins.shape
    cell = np.zeros(n, np.int64)
    splits = []
    gp = np.repeat(g, p)
    hp = np.repeat(h, p)
    off = np.arange(p)[None, :]
    for lev in range(d):
        nodes = 2 ** lev
        idx = (off * nodes * B + cell[:, None] * B + bins).ravel()
        G = np.bincount(idx, gp, p * nodes * B).reshape(p, nodes, B)
        H = np.bincount(idx, hp, p * nodes * B).reshape(p, nodes, B)
        GL, HL = np.cumsum(G, 2)[:, :, :-1], np.cumsum(H, 2)[:, :, :-1]
        GT, HT = G.sum(2, keepdims=True), H.sum(2, keepdims=True)
        GR, HR = GT - GL, HT - HL
        gain = (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam)).sum(1)
        ok = (HL.sum(1) > 0) & (HR.sum(1) > 0)
        gain = np.where(ok, gain, -np.inf)
        f, t = np.unravel_index(np.argmax(gain), gain.shape)
        splits.append((int(f), int(t)))
        cell = cell * 2 + (bins[:, f] > t)
    return splits, cell


def leaves(cell, g, h, splits, d, lam, rho):
    m = 2 ** d
    G = np.bincount(cell, g, m)
    H = np.bincount(cell, h, m)
    if rho == 1.0:
        return -G / (H + lam)
    # bit j of the cell index corresponds to split d-1-j (first split is the most significant bit)
    feats = [splits[d - 1 - j][0] for j in range(d)]
    S = np.arange(m)
    k = np.zeros(m)
    for f in set(feats):
        mask = sum(1 << j for j in range(d) if feats[j] == f)
        k += (S & mask) != 0
    P = phi(d)
    # (Phi^T H Phi)_{S,T} = sum_c H_c chi_{S xor T}(c): one Walsh transform of H, O(m^2) to fill
    hw = P.T @ H
    A = hw[S[:, None] ^ S[None, :]] + np.diag(lam * m * rho ** (-k))
    beta = -np.linalg.solve(A, P.T @ G)
    return P @ beta


def route(bins, splits):
    cell = np.zeros(len(bins), np.int64)
    for f, t in splits:
        cell = cell * 2 + (bins[:, f] > t)
    return cell


def run(Xtr, ytr, Xva, yva, Xte, yte, cfg):
    mu, sd = ytr.mean(), ytr.std()
    ytr, yva, yte = (ytr - mu) / sd, (yva - mu) / sd, (yte - mu) / sd
    btr, bva, bte = binize(Xtr, Xtr), binize(Xtr, Xva), binize(Xtr, Xte)
    F, Fv, Ft = np.zeros(len(ytr)), np.zeros(len(yva)), np.zeros(len(yte))
    h = np.ones(len(ytr))
    best, best_it, best_te, wait = np.inf, 0, None, 0
    for it in range(MAX_ROUNDS):
        g = F - ytr
        sp, cell = fit_tree(btr, g, h, cfg["depth"], cfg["lam"])
        w = leaves(cell, g, h, sp, cfg["depth"], cfg["lam"], cfg["rho"])
        F += LR * w[cell]
        Fv += LR * w[route(bva, sp)]
        Ft += LR * w[route(bte, sp)]
        v = np.sqrt(np.mean((Fv - yva) ** 2))
        if v < best - 1e-9:
            best, best_it, best_te, wait = v, it + 1, np.sqrt(np.mean((Ft - yte) ** 2)), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return best, best_te, best_it


def load_real(ddir, name, seed):
    with open(os.path.join(ddir, "reg_num", name + ".csv")) as fh:
        r = csv.reader(fh)
        next(r)
        a = np.array([[float(v) for v in row] for row in r])
    X, y = a[:, :-1], a[:, -1]
    N = len(y)
    p = np.random.default_rng(seed).permutation(N)
    ntr, nva = int(min(5000, .6 * N)), int(min(2500, .2 * N))
    nte = int(min(5000, N - ntr - nva))
    tr, va, te = p[:ntr], p[ntr:ntr + nva], p[ntr + nva:ntr + nva + nte]
    return X[tr], y[tr], X[va], y[va], X[te], y[te]


def synth(name, seed):
    rng = np.random.default_rng(100 + seed)
    n = 2000 + 1000 + 5000
    if name == "friedman1":
        X = rng.uniform(size=(n, 10))
        f = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - .5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
        y = f + rng.normal(size=n)
    else:  # order4: a pure 4-way interaction, where shrinking high orders should not help
        X = rng.uniform(size=(n, 8))
        f = 4 * np.prod(2 * X[:, :4] - 1, axis=1)
        y = f + 0.5 * rng.normal(size=n)
    return X[:2000], y[:2000], X[2000:3000], y[2000:3000], X[3000:], y[3000:]


def job(args):
    ddir, ds, seed, method, cfg = args
    data = synth(ds, seed) if ds in ("friedman1", "order4") else load_real(ddir, ds, seed)
    t = time.time()
    v, te, it = run(*data, cfg)
    return dict(ds=ds, seed=seed, method=method, cfg=cfg, val=v, test=te, iters=it, sec=time.time() - t)


def selfcheck():
    rng = np.random.default_rng(0)
    bins = rng.integers(0, B, size=(500, 5))
    g, h = rng.normal(size=500), rng.uniform(.5, 2, size=500)
    for d in (3, 6):
        sp, cell = fit_tree(bins, g, h, d, 3.0)
        a = leaves(cell, g, h, sp, d, 3.0, 1.0)
        m = 2 ** d
        Gc, Hc = np.bincount(cell, g, m), np.bincount(cell, h, m)
        P = phi(d)
        bb = -np.linalg.solve(P.T @ (Hc[:, None] * P) + 3.0 * m * np.eye(m), P.T @ Gc)
        assert np.max(np.abs(P @ bb - a)) < 1e-9, "rho=1 must equal isotropic ridge"
        assert np.allclose(P.T @ P, m * np.eye(m))
    print("selfcheck ok: rho=1 reproduces -G/(H+lam) exactly")


if __name__ == "__main__":
    selfcheck()
    ddir, out = sys.argv[1], sys.argv[2]
    jobs = []
    for ds, seeds in [("friedman1", (0, 1, 2)), ("order4", (0, 1, 2))] + [(r, (0, 1)) for r in REAL]:
        for s in seeds:
            for c in ISO_GRID:
                jobs.append((ddir, ds, s, "ISO", c))
            for c in WOS_GRID:
                if c["rho"] != 1.0:
                    jobs.append((ddir, ds, s, "WOS", c))
    with Pool(4) as pool, open(out, "w") as fh:
        for r in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
