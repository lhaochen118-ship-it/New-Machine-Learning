"""WOS: Walsh-order shrinkage of oblivious-tree leaves (docs/next_directions_round4.md, section 4).

    python -m benchmark.evaluate --algo benchmark.plugins.wos_plugin:WOS --name WOS

WOS changes how the 2^d leaf table of each oblivious tree is estimated: in the Walsh basis, the coefficient of a
subset S of the splits gets the prior  beta_S ~ N(0, rho^k(S) / (lam 2^d)),  k(S) = number of distinct features
among the splits in S, so MAP leaves are  w = Phi beta,  beta = -(Phi^T H Phi + Lam)^-1 Phi^T G,
Lam_S = lam 2^d rho^-k(S). rho = 1 is exactly CatBoost-style L2 leaves, w = -G / (H + lam).

CatBoost does not let us set leaf values while it trains, so the base is the pure-numpy oblivious Newton booster of
the quick check (experiments/round4_wos_sanity.py): 64 quantile bins from the training rows, learning rate 0.1,
squared loss on the standardised target (regression) or log loss (classification), up to 1000 trees, early
stopping after 30 trees without improvement on the same inner 15% split of the training rows as the baselines.
This booster is weaker than CatBoost; the grid keeps rho = 1 so the comparison within WOS is visible.

Grid (8): depth {4, 6} x rho {1, 0.5, 0.25, 0.1}, lam = 3 (the WOS grid of the quick check without depth 8, which
had never been selected there and costs 4x more per tree).
"""
import numpy as np
from sklearn.base import BaseEstimator

from benchmark.baselines import BASELINES, ES_PATIENCE, ES_ROUNDS  # noqa: F401
from benchmark.plugins._common import inner_split
from benchmark.registry import Algorithm

B, LR = 64, 0.1
_PHI = {}


def phi(d):
    if d not in _PHI:
        c = np.arange(2 ** d)[:, None]
        s = np.arange(2 ** d)[None, :]
        neg = np.zeros((2 ** d, 2 ** d), int)
        for j in range(d):
            neg += ((s >> j) & 1) * (1 - ((c >> j) & 1))
        _PHI[d] = np.where(neg % 2 == 0, 1.0, -1.0)
    return _PHI[d]


def fit_tree(bins, g, h, d, lam):
    n, p = bins.shape
    cell = np.zeros(n, np.int64)
    splits = []
    gp, hp = np.repeat(g, p), np.repeat(h, p)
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
    G, H = np.bincount(cell, g, m), np.bincount(cell, h, m)
    if rho == 1.0:
        return -G / (H + lam)
    feats = [splits[d - 1 - j][0] for j in range(d)]  # bit j of the cell index = split d-1-j
    S = np.arange(m)
    k = np.zeros(m)
    for f in set(feats):
        mask = sum(1 << j for j in range(d) if feats[j] == f)
        k += (S & mask) != 0
    P = phi(d)
    hw = P.T @ H
    A = hw[S[:, None] ^ S[None, :]] + np.diag(lam * m * rho ** (-k))
    return P @ (-np.linalg.solve(A, P.T @ G))


def route(bins, splits):
    cell = np.zeros(len(bins), np.int64)
    for f, t in splits:
        cell = cell * 2 + (bins[:, f] > t)
    return cell


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class WOSBooster(BaseEstimator):
    def __init__(self, task="reg", seed=0, depth=6, lam=3.0, rho=1.0):
        self.task, self.seed, self.depth, self.lam, self.rho = task, seed, depth, lam, rho

    def _bins(self, X):
        return np.stack([np.searchsorted(self.edges_[j], X[:, j], side="right") for j in range(X.shape[1])], 1)

    def _loss(self, F, y):
        if self.task == "clf":
            p = np.clip(_sigmoid(F), 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return np.sqrt(np.mean((F - y) ** 2))

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        clf = self.task == "clf"
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        self.edges_ = [np.unique(np.quantile(Xf[:, j], np.linspace(0, 1, B + 1)[1:-1])) for j in range(X.shape[1])]
        if clf:
            r = np.clip(yf.mean(), 1e-6, 1 - 1e-6)
            self.base_, self.mu_, self.sd_ = float(np.log(r / (1 - r))), 0.0, 1.0
        else:
            self.base_, self.mu_, self.sd_ = 0.0, float(yf.mean()), float(yf.std() or 1.0)
            yf, ye = (yf - self.mu_) / self.sd_, (ye - self.mu_) / self.sd_
        bf, be = self._bins(Xf), self._bins(Xe)
        F, Fe = np.full(len(yf), self.base_), np.full(len(ye), self.base_)
        trees, best, best_n, wait = [], np.inf, 0, 0
        for _ in range(ES_ROUNDS):
            if clf:
                p = _sigmoid(F)
                g, h = p - yf, np.maximum(p * (1 - p), 1e-6)
            else:
                g, h = F - yf, np.ones(len(yf))
            sp, cell = fit_tree(bf, g, h, self.depth, self.lam)
            w = leaves(cell, g, h, sp, self.depth, self.lam, self.rho)
            trees.append((sp, w))
            F += LR * w[cell]
            Fe += LR * w[route(be, sp)]
            v = self._loss(Fe, ye)
            if v < best - 1e-12:
                best, best_n, wait = v, len(trees), 0
            else:
                wait += 1
                if wait >= ES_PATIENCE:
                    break
        self.trees_, self.rounds_, self.inner_loss_ = trees[:best_n], best_n, best
        return self

    def decision_function(self, X):
        b = self._bins(np.asarray(X, float))
        out = np.full(len(b), self.base_)
        for sp, w in self.trees_:
            out += LR * w[route(b, sp)]
        return out

    def predict(self, X):
        F = self.decision_function(X)
        if self.task == "clf":
            return (F > 0).astype(int)
        return F * self.sd_ + self.mu_

    def predict_proba(self, X):
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])


def selfcheck():
    """rho = 1 must reproduce the isotropic ridge leaves -G/(H+lam) of the full Walsh solve."""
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
        assert np.max(np.abs(P @ bb - a)) < 1e-9
    return True


WOS = Algorithm(
    name="WOS", family="Gradient boosting (mới)",
    grid=[dict(depth=d, lam=3.0, rho=r) for d in (4, 6) for r in (1.0, 0.5, 0.25, 0.1)],
    make=lambda cfg, task, seed: WOSBooster(task=task, seed=seed, **cfg),
    description="WOS: booster cây đối xứng numpy, lá co theo bậc Walsh (ρ = 1 là lá L2 kiểu CatBoost).",
    fixed_params={"base": "booster cây đối xứng numpy (64 bin, Newton, lr 0.1)", "lam": 3.0,
                  "max_rounds": ES_ROUNDS, "early_stopping_patience": ES_PATIENCE, "early_stopping_split": 0.15})
