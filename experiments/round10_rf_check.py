"""Round 10 quick mechanism check (not a benchmark): the GRAFT kernel equals an expectation over random
partition 'trees', so a finite forest of T random trees gives an unbiased kernel K_T = Phi Phi^T, and the GP
correction can be computed by conjugate gradients in O(n T) per step instead of an O(n^3) Cholesky.

    BENCH_DATA=... python experiments/round10_rf_check.py elevators 0
"""
import sys, os, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import cg, LinearOperator
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from benchmark import protocol as P
from graft import model as M
from graft.core import ResidualSmoother

def partition_features(U_list, alpha, s2, R, T, rng):
    """Rows of Phi for each matrix in U_list, sharing the same random trees.
    Tree of order r: random subset S (|S| = r), Poisson(alpha_j) uniform cuts per j in S; P(u,v same cell)
    = prod_{j in S} exp(-alpha_j |u_j - v_j|), so E[Phi Phi^T] = sum_r s2_r e_r(z) / C(d, r)."""
    d = U_list[0].shape[1]
    blocks = [[] for _ in U_list]
    for r in range(R + 1):
        w = np.sqrt(s2[r] / T)
        for _ in range(T if r > 0 else 1):
            if r == 0:
                for b, U in zip(blocks, U_list):
                    b.append((np.zeros(len(U), np.int64), np.sqrt(s2[0])))
                continue
            S = rng.choice(d, r, replace=False)
            sizes = [len(U) for U in U_list]
            key = np.zeros(sum(sizes), np.int64)
            Uall = np.vstack(U_list)
            for j in S:
                cuts = np.sort(rng.uniform(0, 1, rng.poisson(alpha[j])))
                # relabel after every feature so cell ids never overflow int64
                key = np.unique(key * (len(cuts) + 1) + np.searchsorted(cuts, Uall[:, j]), return_inverse=True)[1]
            for b, k in zip(blocks, np.split(key, np.cumsum(sizes)[:-1])):
                b.append((k, w))
    mats = []
    # map cell keys tree by tree to column ids shared across the matrices
    ncol = 0; cols = [[] for _ in U_list]; vals = [[] for _ in U_list]
    for t in range(len(blocks[0])):
        allk = np.concatenate([blocks[i][t][0] for i in range(len(U_list))])
        uq, inv = np.unique(allk, return_inverse=True)
        off = 0
        for i in range(len(U_list)):
            n = len(blocks[i][t][0])
            cols[i].append(inv[off:off + n] + ncol); vals[i].append(np.full(n, blocks[i][t][1])); off += n
        ncol += len(uq)
    for i, U in enumerate(U_list):
        n = len(U); ntr = len(cols[i])
        rows = np.tile(np.arange(n), ntr)
        mats.append(sp.csr_matrix((np.concatenate(vals[i]), (rows, np.concatenate(cols[i]))), shape=(n, ncol)))
    return mats

name, seed = sys.argv[1], int(sys.argv[2])
task, X, y, names = P.load(name)
Xtr, ytr, Xva, yva, Xte, yte = P.split(task, X, y, seed, name=name, names=names, version="1.0")
S, _ = M.setup(Xtr, ytr, task, seed)
gp, U = S["gp"], S["U"]
alpha, s2, _ = gp.unpack(gp.th_)
cfg = M.CATBOOST_GRID[0]
oof = M.cross_fit_margins(Xtr, ytr, task, seed, cfg)
z, dv = M.working_response(ytr, oof, task); dv = dv / dv.mean(); z = z / S["scale"]
Ute = S["rm"].transform(Xte)
t0 = time.perf_counter(); K = gp.kernel(U, U); Kte = gp.kernel(Ute, U)
sm = ResidualSmoother(K, gp.lam_, dv).fit(z); exact = Kte @ sm.a; t_exact = time.perf_counter() - t0
print(f"{name} seed {seed}: n={len(z)} d={U.shape[1]} lam={gp.lam_:g} gamma={sm.gamma:.2f} exact time {t_exact:.1f}s")
for T in [64, 256, 1024]:
    t0 = time.perf_counter()
    Ph, Pte = partition_features([U, Ute], alpha, s2, gp.R_, T, np.random.default_rng(seed))
    A = LinearOperator((len(z), len(z)), matvec=lambda v: Ph @ (Ph.T @ v) + gp.lam_ * dv * v)
    a, info = cg(A, z, rtol=1e-6, maxiter=3000)
    approx = Pte @ (Ph.T @ a); t_rf = time.perf_counter() - t0
    i = np.random.default_rng(1).choice(len(z), 400, replace=False)
    kerr = np.linalg.norm((Ph[i] @ Ph[i].T).toarray() - K[np.ix_(i, i)]) / np.linalg.norm(K[np.ix_(i, i)])
    rel = np.linalg.norm(approx - exact) / np.linalg.norm(exact)
    print(f"  T={T:5d}/order  kernel rel.err {kerr:.3f}  correction rel.err {rel:.3f}  corr {np.corrcoef(approx, exact)[0,1]:.4f}  time {t_rf:.1f}s  cg_info {info}")

# Nystrom (data-dependent) alternative: K ~ K_nm K_mm^+ K_mn with m uniform landmarks; solve by Woodbury in O(n m^2).
for m in [250, 500, 1000, 2000]:
    t0 = time.perf_counter()
    idx = np.random.default_rng(seed).choice(len(z), m, replace=False)
    Knm = gp.kernel(U, U[idx]); Kmm = Knm[idx]; Ktm = gp.kernel(Ute, U[idx])
    w, V = np.linalg.eigh(Kmm); keep = w > 1e-10 * w.max()
    L = V[:, keep] / np.sqrt(w[keep])           # K_mm^+ = L L^T
    F, Fte = Knm @ L, Ktm @ L                    # K ~ F F^T
    Dl = gp.lam_ * dv
    # (F F^T + Dl)^-1 z = Dl^-1 z - Dl^-1 F (I + F^T Dl^-1 F)^-1 F^T Dl^-1 z
    Fz = F.T @ (z / Dl); C = np.eye(F.shape[1]) + F.T @ (F / Dl[:, None])
    a = z / Dl - (F @ np.linalg.solve(C, Fz)) / Dl
    approx = Fte @ (F.T @ a); t_ny = time.perf_counter() - t0
    rel = np.linalg.norm(approx - exact) / np.linalg.norm(exact)
    print(f"  Nystrom m={m:5d}  correction rel.err {rel:.3f}  corr {np.corrcoef(approx, exact)[0,1]:.4f}  time {t_ny:.1f}s")
