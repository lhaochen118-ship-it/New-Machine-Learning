"""Accelerated proximal gradient (FISTA with adaptive restart) for

    min_{b, B}  L(b + Phi B) + lam * [ alpha * sum_g sqrt(p_g) ||B_g||_F + (1-alpha)/2 ||B||_F^2 ]

L is the mean squared, binary logistic or multinomial loss.  B is (p, K); a
group g is a block of rows (one feature x one component) across all K outputs.
The problem is convex; with alpha < 1 it is strongly convex in B, so the
minimiser is unique (Proposition Q2).
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logsumexp, softmax


def loss_grad(kind, Z, Y):
    """Mean loss and dLoss/dZ for scores Z (n,K) and targets Y (n,K)."""
    n = Z.shape[0]
    if kind == "squared":
        R = Z - Y
        return 0.5 * np.sum(R * R) / n, R / n
    if kind == "logistic":  # K = 1, Y in {0,1}
        z = Z[:, 0]
        y = Y[:, 0]
        f = np.mean(np.logaddexp(0.0, z) - y * z)
        return f, ((expit(z) - y) / n)[:, None]
    if kind == "multinomial":  # Y one-hot
        lse = logsumexp(Z, axis=1)
        f = np.mean(lse - np.sum(Y * Z, axis=1))
        return f, (softmax(Z, axis=1) - Y) / n
    raise ValueError(kind)


def curvature(kind):
    return {"squared": 1.0, "logistic": 0.25, "multinomial": 0.5}[kind]


def spectral_norm_sq(Phi, iters=50, seed=0):
    """Largest eigenvalue of [1 Phi]^T [1 Phi] by power iteration."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=Phi.shape[1] + 1)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        w = Phi @ v[1:] + v[0]
        v_new = np.concatenate([[w.sum()], Phi.T @ w])
        lam = np.linalg.norm(v_new)
        v = v_new / (lam + 1e-300)
    return lam * 1.01


def group_prox(B, thr_vec, groups, n_groups):
    """Block soft-thresholding: B_g <- (1 - thr_g / ||B_g||)_+ B_g."""
    norms = np.sqrt(np.bincount(groups, weights=np.sum(B * B, axis=1), minlength=n_groups))
    scale = np.where(norms > thr_vec, 1.0 - thr_vec / np.maximum(norms, 1e-300), 0.0)
    return B * scale[groups][:, None]


def lambda_max(kind, Phi, Y, groups, gsize, alpha, intercept0):
    Z = np.broadcast_to(intercept0, Y.shape)
    _, G = loss_grad(kind, np.array(Z), Y)
    Gb = Phi.T @ G
    gn = np.sqrt(np.bincount(groups, weights=np.sum(Gb * Gb, axis=1)))
    return float(np.max(gn / (alpha * np.sqrt(gsize)))) if alpha > 0 else float(np.max(np.abs(Gb)) * 1e3)


def fista(kind, Phi, Y, groups, lam, alpha=0.9, B0=None, b0=None, L=None, max_iter=500, tol=1e-6):
    n, p = Phi.shape
    K = Y.shape[1]
    n_groups = groups.max() + 1
    gsize = np.bincount(groups)
    thr = lam * alpha * np.sqrt(gsize)
    ridge = lam * (1.0 - alpha)
    if L is None:
        L = curvature(kind) * spectral_norm_sq(Phi) / n
    L = L + ridge
    step = 1.0 / L
    B = np.zeros((p, K)) if B0 is None else B0.copy()
    b = np.zeros(K) if b0 is None else b0.copy()
    Bm, bm, t = B.copy(), b.copy(), 1.0
    obj_prev = np.inf
    for it in range(max_iter):
        Z = Phi @ Bm + bm
        f, G = loss_grad(kind, Z, Y)
        gB = Phi.T @ G + ridge * Bm
        gb = G.sum(0)
        B_new = group_prox(Bm - step * gB, step * thr, groups, n_groups)
        b_new = bm - step * gb
        # objective at the new point (for restart and stopping)
        f_new, _ = loss_grad(kind, Phi @ B_new + b_new, Y)
        gn = np.sqrt(np.bincount(groups, weights=np.sum(B_new * B_new, axis=1), minlength=n_groups))
        obj = f_new + np.sum(thr * gn) + 0.5 * ridge * np.sum(B_new * B_new)
        if obj > obj_prev:  # adaptive restart (O'Donoghue & Candes 2015)
            t = 1.0
            Bm, bm = B.copy(), b.copy()
            continue
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        mom = (t - 1.0) / t_new
        Bm = B_new + mom * (B_new - B)
        bm = b_new + mom * (b_new - b)
        done = abs(obj_prev - obj) <= tol * max(1.0, abs(obj))
        B, b, t, obj_prev = B_new, b_new, t_new, obj
        if done:
            break
    return B, b, {"n_iter": it + 1, "objective": obj_prev, "L": L}
