"""Histogram tree grown by maximum evidence, with three prediction modes.

hard  : usual routing by the MAP split (the ablation).
soft  : the split of every internal node is averaged over its posterior
        p(j, c | rows) ∝ Z_left(j, c) Z_right(j, c) (uniform prior over valid splits);
        a row goes left with probability sum_{j,c} p(j,c) 1[bin_j(x) < c]
        (Proposition E1 in docs/evt_theory.md: exact posterior mean for a stump).
prune : hard routing, prediction averaged over all prunings of the grown tree
        (context-tree-weighting recursion, Proposition E2).

Growth rule (all modes): split a node only when the Bayes factor of
"split, uniform over the N valid candidates" against "leaf" exceeds 1,
    logsumexp_{j,c} [l_L + l_R] - log N  >  l_node,
or the depth / size limits stop it.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


class EvidenceTree:
    def __init__(self, model, max_depth=6, min_leaf=5, n_features=None, keep_mass=0.999, max_support=32,
                 split_alpha=0.95, split_beta=2.0, rng=None, split_rule="bf", soft_scope="cut"):
        self.model = model
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.n_features = n_features
        self.keep_mass = keep_mass
        self.max_support = max_support
        self.split_alpha, self.split_beta = split_alpha, split_beta
        self.rng = rng
        self.split_rule = split_rule
        self.soft_scope = soft_scope

    # ------------------------------------------------------------------ growth
    def fit(self, Xb, S, n_bins, rows=None):
        self.Bmax = int(n_bins.max())
        self.n_bins = n_bins
        d = Xb.shape[1]
        rows = np.arange(len(Xb)) if rows is None else rows
        self.feat, self.cut, self.left, self.right = [], [], [], []
        self.depth, self.logev, self.value, self.support = [], [], [], []
        stack = [(rows, 0, self.model.root_ctx(), None, None)]
        while stack:
            r, dep, ctx, parent, side = stack.pop()
            node = len(self.feat)
            if parent is not None:
                (self.left if side == 0 else self.right)[parent] = node
            A = S[r].sum(0)
            lv = float(self.model.score(A, ctx))
            val = self.model.value(A, ctx)
            self.feat.append(-1); self.cut.append(0); self.left.append(-1); self.right.append(-1)
            self.depth.append(dep); self.logev.append(lv); self.value.append(val); self.support.append(None)
            if dep >= self.max_depth or len(r) < 2 * self.min_leaf:
                continue
            feats = np.arange(d)
            if self.n_features is not None and self.n_features < d:
                feats = np.sort(self.rng.choice(d, self.n_features, replace=False))
            cctx = self.model.child_ctx(A, ctx)
            best = self._best_split(Xb, S, r, feats, A, cctx)
            if best is None:
                continue
            logZ, logN, j, c, sup, _ = best
            if self.split_rule != "always" and (logZ - logN if self.split_rule == "bf" else best[5]) <= lv:
                continue
            go_left = Xb[r, j] < c
            self.feat[node], self.cut[node], self.support[node] = j, c, sup
            stack.append((r[~go_left], dep + 1, cctx, node, 1))
            stack.append((r[go_left], dep + 1, cctx, node, 0))
        self.feat = np.array(self.feat); self.cut = np.array(self.cut)
        self.left = np.array(self.left); self.right = np.array(self.right)
        self.depth = np.array(self.depth); self.logev = np.array(self.logev)
        self.value = np.array(self.value)
        self._prune_weights()
        return self

    def _best_split(self, Xb, S, r, feats, A, cctx):
        B = self.Bmax
        Xr = Xb[np.ix_(r, feats)].astype(np.int64)
        flat = (Xr + B * np.arange(len(feats))).ravel()
        size = len(feats) * B
        cnt = np.bincount(flat, minlength=size).reshape(len(feats), B)
        m = S.shape[1]
        hist = np.empty((len(feats), B, m))
        for k in range(m):
            w = np.broadcast_to(S[r, k][:, None], Xr.shape).ravel()
            hist[:, :, k] = np.bincount(flat, weights=w, minlength=size).reshape(len(feats), B)
        L = np.cumsum(hist, axis=1)[:, :-1, :]          # cut c = 1..B-1: bins < c go left
        nL = np.cumsum(cnt, axis=1)[:, :-1]
        nR = len(r) - nL
        valid = (nL >= self.min_leaf) & (nR >= self.min_leaf)
        if not valid.any():
            return None
        R = A - L
        sc = self.model.score(L, cctx) + self.model.score(R, cctx)
        sc = np.where(valid, sc, -np.inf)
        logZ = logsumexp(sc[valid])
        logN = np.log(valid.sum())
        flat_sc = sc.ravel()
        order = np.argsort(-flat_sc)
        p = np.exp(flat_sc[order] - logZ)
        k = int(np.searchsorted(np.cumsum(p), self.keep_mass) + 1)
        k = max(1, min(k, self.max_support, int(valid.sum())))
        top = order[:k]
        fi, ci = np.unravel_index(top, sc.shape)
        pk = p[:k] / p[:k].sum()
        j, c = int(feats[fi[0]]), int(ci[0] + 1)
        if self.soft_scope == "cut":  # posterior over the cut location of the MAP feature only
            row = sc[fi[0]]
            ok = np.isfinite(row)
            pc = np.exp(row[ok] - logsumexp(row[ok]))
            cc = np.nonzero(ok)[0]
            o = np.argsort(-pc)
            kk = int(np.searchsorted(np.cumsum(pc[o]), self.keep_mass) + 1)
            o = o[:max(1, min(kk, self.max_support))]
            sup = (np.full(len(o), j, np.int64), (cc[o] + 1).astype(np.int64), pc[o] / pc[o].sum())
        else:
            sup = (feats[fi].astype(np.int64), (ci + 1).astype(np.int64), pk)
        return logZ, logN, j, c, sup, float(flat_sc[order[0]])

    def _prune_weights(self):
        """CTW recursion: w_v = P(stop at v | reach v, data) for the pruning average."""
        n = len(self.feat)
        logP = np.array(self.logev, dtype=float)
        self.stop_w = np.ones(n)
        for v in range(n - 1, -1, -1):  # children have larger ids than parents
            if self.left[v] < 0:
                continue
            ps = self.split_alpha * (1.0 + self.depth[v]) ** (-self.split_beta)
            a = np.log1p(-ps) + self.logev[v]
            b = np.log(ps) + logP[self.left[v]] + logP[self.right[v]]
            logP[v] = np.logaddexp(a, b)
            self.stop_w[v] = np.exp(a - logP[v])
        self.logP = logP

    # ------------------------------------------------------------------ prediction
    def predict(self, Xb, mode="soft", tol=1e-8):
        n = len(Xb)
        out = np.zeros((n, self.value.shape[1]))
        stack = [(0, np.arange(n), np.ones(n))]
        while stack:
            v, rows, w = stack.pop()
            if len(rows) == 0:
                continue
            if self.left[v] < 0:
                out[rows] += w[:, None] * self.value[v]
                continue
            if mode == "prune":
                sw = self.stop_w[v]
                out[rows] += (w * sw)[:, None] * self.value[v]
                w = w * (1.0 - sw)
            if mode == "soft":
                fj, cj, pj = self.support[v]
                pl = (Xb[np.ix_(rows, fj)] < cj) @ pj
            else:
                pl = (Xb[rows, self.feat[v]] < self.cut[v]).astype(float)
            wl, wr = w * pl, w * (1.0 - pl)
            kl, kr = wl > tol, wr > tol
            stack.append((self.left[v], rows[kl], wl[kl]))
            stack.append((self.right[v], rows[kr], wr[kr]))
        return out

    def memberships(self, Xb, mode="soft", tol=1e-8):
        """(n, n_nodes) probability that each row ends in each leaf (zero for internal nodes)."""
        n = len(Xb)
        Mem = np.zeros((n, len(self.feat)))
        stack = [(0, np.arange(n), np.ones(n))]
        while stack:
            v, rows, w = stack.pop()
            if len(rows) == 0:
                continue
            if self.left[v] < 0:
                Mem[rows, v] += w
                continue
            if mode == "soft":
                fj, cj, pj = self.support[v]
                pl = (Xb[np.ix_(rows, fj)] < cj) @ pj
            else:
                pl = (Xb[rows, self.feat[v]] < self.cut[v]).astype(float)
            wl, wr = w * pl, w * (1.0 - pl)
            kl, kr = wl > tol, wr > tol
            stack.append((self.left[v], rows[kl], wl[kl]))
            stack.append((self.right[v], rows[kr], wr[kr]))
        return Mem

    def refit_leaves(self, Xb, S, mode="soft"):
        """Newton/posterior leaf values under the routing that prediction uses:
        A_leaf = sum_i P(i in leaf) S_i, value = model.value(A_leaf) (Proposition E3)."""
        Mem = self.memberships(Xb, mode)
        leaves = np.where(self.left < 0)[0]
        A = Mem[:, leaves].T @ S
        for t, v in enumerate(leaves):
            self.value[v] = self.model.value(A[t], self.model.root_ctx())
        return self

    @property
    def n_leaves(self):
        return int(np.sum(self.left < 0))
