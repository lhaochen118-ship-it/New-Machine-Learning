"""Round 5 (directions thread), quick mechanism checks. NOT a benchmark.

SMO  post-hoc smoothing of a trained oblivious-tree booster. Every split "x_f >= e" is replaced by
     P(u_f + delta >= c), delta ~ Logistic(0, s), where u_f is the training-sample mid-rank of x_f
     (empirical CDF) and c the rank of the threshold. Each tree's output becomes
     sum_leaf w_leaf * prod_levels p_level(x): an exact expectation, no retraining.
     s = 0 is the hard model (checked at start-up), so choosing s on validation is nested.
BLD  convex blend  a * booster + (1 - a) * MLP, a chosen on validation from {0, .05, ..., 1}.

Pure numpy, squared loss on standardized y. Gates were fixed before the run
(docs/next_directions_round5.md):
  SMO  S1 friedman1 RMSE ratio <= 0.95; S2 step control <= 1.01; S3 real >= 5/7 better, mean <= 0.99
  BLD  B1 blend / best-of-two (each picked on validation) mean <= 0.97 and better on >= 5/7

Usage: python round5_smooth_blend.py DATA_DIR OUT.jsonl
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round4_wos_sanity import B, REAL, fit_tree, load_real  # noqa: E402

MAX_ROUNDS, PATIENCE, LR, LAM = 1000, 50, 0.1, 3.0
DEPTHS = (4, 6, 8)
S_GRID = (0.0, 0.002, 0.004, 0.008, 0.016, 0.032)
SEEDS = (0, 1, 2)


def edges(Xtr):
    return [np.unique(np.quantile(Xtr[:, j], np.linspace(0, 1, B + 1)[1:-1])) for j in range(Xtr.shape[1])]


def binize(E, X):
    return np.stack([np.searchsorted(E[j], X[:, j], side="right") for j in range(X.shape[1])], 1)


def ecdf(xs, x):
    """Continuous, strictly increasing rank on [min, max]: linear interpolation of the mid-ranks of
    the unique training values (so distinct values keep distinct ranks), clamped outside."""
    v, cnt = np.unique(xs, return_counts=True)
    r = (np.cumsum(cnt) - cnt / 2) / len(xs)
    return np.interp(x, v, r)


def split_rank(xs, e):
    """Rank-space position of the split x >= e. If e is itself a training value (discrete features),
    put the cut halfway between the rank of the largest training value below e and the rank of e,
    so tied values are not split in half by the smoothing."""
    v = np.unique(xs)
    k = np.searchsorted(v, e, "left")
    ue = ecdf(xs, e)
    if k < len(v) and v[k] == e:
        lo = ecdf(xs, v[k - 1]) if k > 0 else 0.0
        return (lo + ue) / 2
    return ue


def ranks(Xtr, X):
    return np.stack([ecdf(Xtr[:, j], X[:, j]) for j in range(X.shape[1])], 1)


def boost(Xtr, ytr, Xva, yva, depth):
    E = edges(Xtr)
    btr, bva = binize(E, Xtr), binize(E, Xva)
    F, Fv = np.zeros(len(ytr)), np.zeros(len(yva))
    trees, best, best_it, wait = [], np.inf, 0, 0
    for it in range(MAX_ROUNDS):
        g = F - ytr
        sp, cell = fit_tree(btr, g, np.ones(len(ytr)), depth, LAM)
        m = 2 ** depth
        w = -np.bincount(cell, g, m) / (np.bincount(cell, None, m) + LAM)
        cv = np.zeros(len(yva), np.int64)
        for f, t in sp:
            cv = cv * 2 + (bva[:, f] > t)
        F += LR * w[cell]
        Fv += LR * w[cv]
        feats = np.array([f for f, _ in sp])
        # bin > t  <=>  x >= E[f][t]; the split in rank space is u >= rank(E[f][t])
        c = np.array([split_rank(Xtr[:, f], E[f][t]) for f, t in sp])
        thr = np.array([E[f][t] for f, t in sp])
        trees.append((feats, c, thr, LR * w))
        v = np.sqrt(np.mean((Fv - yva) ** 2))
        if v < best - 1e-9:
            best, best_it, wait = v, it + 1, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return trees[:best_it], best


def predict(trees, X, U, s):
    out = np.zeros(len(X))
    for feats, c, thr, w in trees:
        if s == 0.0:
            cell = np.zeros(len(X), np.int64)
            for f, e in zip(feats, thr):
                cell = cell * 2 + (X[:, f] >= e)
            out += w[cell]
            continue
        # contract from the last level (least significant bit) upwards
        W = np.broadcast_to(w, (len(X), len(w)))
        for lev in range(len(feats) - 1, -1, -1):
            z = np.clip((U[:, feats[lev]] - c[lev]) / s, -40, 40)
            p = 1.0 / (1.0 + np.exp(-z))
            W = W[:, 0::2] * (1 - p)[:, None] + W[:, 1::2] * p[:, None]
        out += W[:, 0]
    return out


def mlp(Xtr, ytr, Xva, yva, seed, width=256, epochs=300, patience=20, lr=1e-3, wd=1e-5, bs=256):
    rng = np.random.default_rng(seed)
    p = Xtr.shape[1]
    sizes = [p, width, width, 1]
    Ws = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    bs_ = [np.zeros(b) for b in sizes[1:]]
    params = Ws + bs_
    m1 = [np.zeros_like(q) for q in params]
    m2 = [np.zeros_like(q) for q in params]
    step, best, best_par, wait = 0, np.inf, None, 0

    def fwd(X, keep=False):
        hs = [X]
        h = X
        for i in range(3):
            h = h @ Ws[i] + bs_[i]
            if i < 2:
                h = np.maximum(h, 0)
            hs.append(h)
        return (h[:, 0], hs) if keep else h[:, 0]

    for ep in range(epochs):
        perm = rng.permutation(len(ytr))
        for k in range(0, len(ytr), bs):
            idx = perm[k:k + bs]
            out, hs = fwd(Xtr[idx], True)
            d = (2 * (out - ytr[idx]) / len(idx))[:, None]
            gW, gb = [None] * 3, [None] * 3
            for i in (2, 1, 0):
                gW[i] = hs[i].T @ d + wd * Ws[i]
                gb[i] = d.sum(0)
                if i > 0:
                    d = (d @ Ws[i].T) * (hs[i] > 0)
            step += 1
            for j, (q, gq) in enumerate(zip(params, gW + gb)):
                m1[j] = .9 * m1[j] + .1 * gq
                m2[j] = .999 * m2[j] + .001 * gq * gq
                q -= lr * (m1[j] / (1 - .9 ** step)) / (np.sqrt(m2[j] / (1 - .999 ** step)) + 1e-8)
        v = np.sqrt(np.mean((fwd(Xva) - yva) ** 2))
        if v < best - 1e-6:
            best, best_par, wait = v, [q.copy() for q in params], 0
        else:
            wait += 1
            if wait >= patience:
                break
    for q, b in zip(params, best_par):
        q[...] = b
    return fwd


def synth(name, seed):
    rng = np.random.default_rng(200 + seed)
    n = 2000 + 1000 + 5000
    if name == "friedman1":
        X = rng.uniform(size=(n, 10))
        f = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - .5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
        y = f + rng.normal(size=n)
    else:  # steps: piecewise-constant target, where smoothing should not help
        X = rng.uniform(size=(n, 8))
        f = 2 * ((X[:, 0] > .3).astype(float) + (X[:, 1] > .5) + (X[:, 2] > .7) - (X[:, 3] > .45)) + 3 * ((X[:, 0] > .6) & (X[:, 1] > .4))
        y = f + 0.5 * rng.normal(size=n)
    return X[:2000], y[:2000], X[2000:3000], y[2000:3000], X[3000:], y[3000:]


def probit(u):
    """Inverse standard normal CDF (Acklam's rational approximation, |error| < 1.2e-9)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    u = np.clip(u, 1e-3, 1 - 1e-3)
    out = np.empty_like(u)
    lo, hi = u < 0.02425, u > 1 - 0.02425
    mid = ~(lo | hi)
    q = u[mid] - 0.5
    r = q * q
    out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    for m, sign, uu in ((lo, 1, u[lo]), (hi, -1, 1 - u[hi])):
        q = np.sqrt(-2 * np.log(uu))
        out[m] = sign * (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                 ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def job(args):
    ddir, ds, seed = args
    t0 = time.time()
    Xtr, ytr, Xva, yva, Xte, yte = synth(ds, seed) if ds in ("friedman1", "steps") else load_real(ddir, ds, seed)
    mu, sd = ytr.mean(), ytr.std()
    ytr, yva, yte = (ytr - mu) / sd, (yva - mu) / sd, (yte - mu) / sd
    # booster: depth picked on validation (hard model)
    best = None
    for d in DEPTHS:
        trees, v = boost(Xtr, ytr, Xva, yva, d)
        if best is None or v < best[1]:
            best = (trees, v, d)
    trees, _, depth = best
    Uva, Ute = ranks(Xtr, Xva), ranks(Xtr, Xte)
    hard_va, hard_te = predict(trees, Xva, Uva, 0.0), predict(trees, Xte, Ute, 0.0)
    smo = {}
    for s in S_GRID:
        pv = hard_va if s == 0 else predict(trees, Xva, Uva, s)
        pt = hard_te if s == 0 else predict(trees, Xte, Ute, s)
        smo[s] = (rmse(pv, yva), rmse(pt, yte), pv, pt)
    s_best = min(S_GRID, key=lambda s: smo[s][0])
    # MLP on quantile-normal features (as the benchmark's MLP)
    Utr = ranks(Xtr, Xtr)
    z = probit
    net = mlp(z(Utr), ytr, z(Uva), yva, seed)
    m_va, m_te = net(z(Uva)), net(z(Ute))
    a_grid = np.linspace(0, 1, 21)
    a_best = min(a_grid, key=lambda a: rmse(a * hard_va + (1 - a) * m_va, yva))
    bst = (rmse(hard_va, yva), rmse(hard_te, yte))
    mlp_ = (rmse(m_va, yva), rmse(m_te, yte))
    single = bst if bst[0] <= mlp_[0] else mlp_
    return dict(ds=ds, seed=seed, depth=depth, trees=len(trees),
                base_val=bst[0], base_test=bst[1],
                smo_s=s_best, smo_val=smo[s_best][0], smo_test=smo[s_best][1],
                smo_curve={str(s): smo[s][1] for s in S_GRID},
                mlp_val=mlp_[0], mlp_test=mlp_[1], single_test=single[1],
                blend_a=float(a_best), blend_test=rmse(a_best * hard_te + (1 - a_best) * m_te, yte),
                sec=time.time() - t0)


def selfcheck():
    Xtr, ytr, Xva, yva, _, _ = synth("friedman1", 9)
    m = ytr[:500].mean()
    trees, v = boost(Xtr[:500], ytr[:500] - m, Xva, yva - m, 4)
    U = ranks(Xtr[:500], Xva)
    a = predict(trees, Xva, U, 0.0)
    b = predict(trees, Xva, U, 1e-12)
    assert abs(rmse(a, yva - m) - v) < 1e-9, (rmse(a, yva - m), v)  # threshold routing == bin routing
    assert np.max(np.abs(a - b)) < 1e-6, np.max(np.abs(a - b))
    print("selfcheck ok: s->0 equals the hard model")


if __name__ == "__main__":
    ddir, out = sys.argv[1], sys.argv[2]
    selfcheck()
    jobs = [(ddir, ds, s) for ds in ["friedman1", "steps"] + REAL for s in SEEDS]
    with Pool(4) as pool, open(out, "w") as fh:
        for r in pool.imap_unordered(job, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["ds"], r["seed"], "base %.4f smo %.4f (s=%g) mlp %.4f blend %.4f (a=%.2f) %.0fs" % (
                r["base_test"], r["smo_test"], r["smo_s"], r["mlp_test"], r["blend_test"], r["blend_a"], r["sec"]),
                flush=True)
