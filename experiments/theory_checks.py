"""Numerical checks of the statements proved in docs/REPORT.md.

Each check prints the quantity predicted by the theory next to the simulated
one.  Run from the repository root::

    python -m experiments.theory_checks
"""
from __future__ import annotations

import json

import numpy as np

from cck import CCKRegressor, core

from . import common

OUT = {}


def _setup(n=40, d=3, n_bins=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    q = core.RankQuantizer(n_bins).fit(X)
    Z = q.transform(X)
    g = rng.uniform(0.0, 1.5, size=q.n_cuts_)
    g[rng.uniform(size=g.size) < 0.25] = 0.0
    return rng, X, q, Z, g


def check_positive_definite():
    """Theorem 1: exp(-D_g / ell) is positive semidefinite for every g >= 0."""
    worst = np.inf
    for seed in range(200):
        _, _, q, Z, g = _setup(n=60, seed=seed)
        U = core.warp(Z, g, q.bins_)
        D = core.cut_distance(U, U)
        for ell in (0.05, 1.0, 20.0):
            worst = min(worst, np.linalg.eigvalsh(core.kernel_matrix(D, ell)).min())
    OUT["min_eigenvalue_over_600_random_kernels"] = float(worst)
    print(f"[Thm 1] smallest eigenvalue over 600 random cut kernels: {worst:.2e} (theory: >= 0)")


def check_random_partition():
    """Theorem 2: k(x, x') = P(x and x' fall in the same cell of a Poisson cut partition)."""
    rng, _, q, Z, g = _setup(n=12, seed=1)
    ell = 1.3
    n_draws = 40000
    same = np.zeros((12, 12))
    offs = q.offsets_
    for _ in range(n_draws):
        ok = np.ones((12, 12), dtype=bool)
        for j, B in enumerate(q.bins_):
            for b in range(B):
                rate = g[offs[j] + b] / ell
                for cut in b + rng.uniform(size=rng.poisson(rate)):
                    side = Z[:, j] > cut
                    ok &= side[:, None] == side[None, :]
        same += ok
    U = core.warp(Z, g, q.bins_)
    K = core.kernel_matrix(core.cut_distance(U, U), ell)
    err = float(np.abs(same / n_draws - K).max())
    OUT["random_partition_max_abs_error"] = err
    OUT["random_partition_mc_standard_error"] = float(0.5 / np.sqrt(n_draws))
    print(f"[Thm 2] max |P(same cell) - exp(-D/ell)| over 66 pairs: {err:.4f} (Monte Carlo s.e. <= {0.5 / np.sqrt(n_draws):.4f})")


def check_xor_slope():
    """Proposition 6: for XOR the slope of the increment regression is 2 (1 - 2 p)."""
    rng = np.random.default_rng(0)
    n = 400000
    rows = []
    for radius in (0.05, 0.2, 0.5, 1.0, None):
        x = rng.uniform(-1, 1, size=(n, 2))
        if radius is None:
            x2 = rng.uniform(-1, 1, size=(n, 2))  # independent partner
        else:
            x2 = x + rng.uniform(-radius, radius, size=(n, 2))
            keep = np.all(np.abs(x2) <= 1, axis=1)
            x, x2 = x[keep], x2[keep]
        f, f2 = np.sign(x[:, 0]) * np.sign(x[:, 1]), np.sign(x2[:, 0]) * np.sign(x2[:, 1])
        t = 0.5 * (f - f2) ** 2
        c = (np.sign(x) != np.sign(x2)).astype(float)
        A = np.column_stack([np.ones(len(t)), c])
        slope = np.linalg.lstsq(A, t, rcond=None)[0][1:]
        p = c.mean(axis=0)
        rows.append({"pairs": "random" if radius is None else f"radius {radius}", "p": float(p.mean()), "slope_simulated": float(slope.mean()), "slope_theory": float(2 * (1 - 2 * p.mean()))})
        print(f"[Prop 6] pairs={rows[-1]['pairs']:>11s}  crossing prob p={p.mean():.3f}  slope simulated={slope.mean():+.3f}  theory 2(1-2p)={2 * (1 - 2 * p.mean()):+.3f}")
    OUT["xor_slope"] = rows


def _local_pairs(rng, m, d, r, g):
    v = rng.dirichlet(np.ones(d + 1), size=m)[:, :d]  # |u| for u uniform in the l1 unit ball
    u = v * rng.choice([-1.0, 1.0], size=(m, d))
    return r * u / g


def check_local_linear_map():
    """Proposition 7: population slopes for f = a^T z and pairs uniform in the g-ball."""
    rng = np.random.default_rng(0)
    d, r = 4, 0.3
    a = np.array([4.0, 2.0, 1.0, 0.0])
    g = np.array([1.0, 2.0, 0.5, 1.5])
    m = 4_000_000
    res = {}

    # (a) free intercept, noise variance large enough for the intercept to be positive
    sigma2 = 0.05
    delta = _local_pairs(rng, m, d, r, g)
    eps = rng.normal(scale=np.sqrt(sigma2), size=(m, 2))
    t = 0.5 * (delta @ a + eps[:, 0] - eps[:, 1]) ** 2
    A = np.column_stack([np.ones(m), np.abs(delta)])
    coef = np.linalg.lstsq(A, t, rcond=None)[0]
    resid = t - A @ coef
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * resid.var())
    slope_theory = 2 * r / (d + 3) * a**2 / g
    icpt_theory = sigma2 - r**2 * np.sum((a / g) ** 2) / ((d + 2) * (d + 3))
    res["with_intercept"] = {"slopes_simulated": coef[1:].tolist(), "slopes_theory": slope_theory.tolist(), "slopes_standard_error": se[1:].tolist(), "intercept_simulated": float(coef[0]), "intercept_theory": float(icpt_theory)}
    print("[Prop 7] free intercept: slopes simulated", np.round(coef[1:], 4), " theory 2r/(d+3) a^2/g", np.round(slope_theory, 4), " (s.e.", np.round(se[1:], 4), ")")
    print(f"[Prop 7] free intercept: intercept simulated {coef[0]:.5f}  theory {icpt_theory:.5f}  (s.e. {se[0]:.5f})")

    # (b) no noise and no intercept (the case in which the constraint nu >= 0 binds)
    a2 = np.array([4.0, 2.0, 3.0, 2.5])
    delta = _local_pairs(rng, m, d, r, g)
    t = 0.5 * (delta @ a2) ** 2
    A = np.abs(delta)
    coef = np.linalg.lstsq(A, t, rcond=None)[0]
    resid = t - A @ coef
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * resid.var())
    theory = 0.5 * r * (4 / (d + 3) * a2**2 / g - 2 / ((d + 1) * (d + 3)) * g * np.sum(a2**2 / g**2))
    res["without_intercept"] = {"slopes_simulated": coef.tolist(), "slopes_theory": theory.tolist(), "slopes_standard_error": se.tolist()}
    print("[Prop 7] no intercept:   slopes simulated", np.round(coef, 4), " theory", np.round(theory, 4), " (s.e.", np.round(se, 4), ")")
    OUT["local_linear_map"] = res


def check_fixed_point():
    """Proposition 7 (consequence): the damped iteration converges to g proportional to |a|; the undamped one oscillates."""
    rng = np.random.default_rng(0)
    n = 4000
    a = np.array([4.0, 2.0, 1.0, 0.0])
    X = rng.uniform(size=(n, 4))
    y = X @ a + 0.3 * rng.normal(size=n)
    q = core.RankQuantizer(1).fit(X)
    Z = q.transform(X)
    res = {}
    for label, damping in (("damped", True), ("undamped", False)):
        g, info = core.learn_cut_measure(Z, y[:, None], q.bins_, n_rounds=8, damping=damping)
        hist = np.array(info["history"])
        res[label] = (hist / hist[:, :1]).tolist()
        print(f"[Prop 7] {label:8s} g_j / g_1 by round (theory at the fixed point: 1, 0.5, 0.25, 0):")
        for r, row in enumerate(hist / hist[:, :1]):
            print("          round", r + 1, np.round(row, 3))
    OUT["fixed_point_ratios"] = res


def check_irrelevant_features():
    """Proposition 5: cuts on features independent of everything else get (near) zero weight."""
    rng = np.random.default_rng(0)
    rows = []
    for n in (500, 2000):
        X = rng.uniform(size=(n, 6))
        y = np.where(X[:, 0] > 0.5, 2.0, 0.0) + np.sin(6 * X[:, 1]) + 0.2 * rng.normal(size=n)
        q = core.RankQuantizer(8).fit(X)
        g, _ = core.learn_cut_measure(q.transform(X), y[:, None], q.bins_)
        mass = np.array([g[q.offsets_[j] : q.offsets_[j + 1]].sum() for j in range(6)])
        share = mass / mass.sum()
        rows.append({"n": n, "mass_share_per_feature": share.tolist(), "exact_zero_cuts_on_irrelevant_features": int((g[q.offsets_[2] :] == 0).sum()), "cuts_on_irrelevant_features": int(g[q.offsets_[2] :].size)})
        print(f"[Prop 5] n={n:5d}  share of the cut mass per feature (2 relevant, 4 irrelevant): {np.round(share, 3)}  exact zeros among irrelevant cuts: {rows[-1]['exact_zero_cuts_on_irrelevant_features']}/{rows[-1]['cuts_on_irrelevant_features']}")
    OUT["irrelevant_features"] = rows


def check_additive_limit():
    """Theorem 9: mixed second differences of the kriging predictor decay like 1 / ell."""
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(80, 2))
    Y = (np.sin(4 * X[:, 0]) * np.cos(3 * X[:, 1]))[:, None]
    grid = np.array([[a, b] for a in (0.2, 0.7) for b in (0.3, 0.8)])
    D, Dx = core.cut_distance(X, X), core.cut_distance(grid, X)
    rows = []
    for ell in (1.0, 10.0, 1e2, 1e3, 1e4, 1e5):
        mu, alpha = core.kriging_fit(D, Y, ell, 0.05 / ell)
        f = core.kriging_predict(Dx, ell, mu, alpha)[:, 0]
        rows.append({"ell": ell, "mixed_difference": float(abs(f[3] - f[2] - f[1] + f[0]))})
        print(f"[Thm 9] ell={ell:>8.0f}  |mixed second difference| = {rows[-1]['mixed_difference']:.6f}")
    OUT["additive_limit"] = rows


def check_invariance():
    """Proposition 10: predictions do not change under strictly monotone transforms of the features."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.1, 2.0, size=(400, 5))
    y = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=400)
    p1 = CCKRegressor().fit(X[:300], y[:300]).predict(X[300:])
    inc = np.column_stack([np.log(X[:, 0]), X[:, 1] ** 5, np.exp(X[:, 2]), -1 / X[:, 3], 100 * X[:, 4]])
    dec = np.column_stack([-X[:, 0], 1 / X[:, 1], np.exp(-X[:, 2]), X[:, 3], -(X[:, 4] ** 3)])
    for label, T in (("increasing", inc), ("decreasing", dec)):
        p2 = CCKRegressor().fit(T[:300], y[:300]).predict(T[300:])
        OUT[f"invariance_max_abs_difference_{label}"] = float(np.abs(p1 - p2).max())
        print(f"[Prop 10] max |prediction difference| after strictly {label} feature transforms: {np.abs(p1 - p2).max():.2e}")
    p3 = CCKRegressor().fit(X[:300], -3.0 * y[:300] + 7.0).predict(X[300:])
    OUT["target_equivariance_max_abs_difference"] = float(np.abs(p3 - (-3.0 * p1 + 7.0)).max())
    print(f"[Prop 10] max |prediction difference| after y -> -3 y + 7 (mapped back): {np.abs(p3 - (-3.0 * p1 + 7.0)).max():.2e}")


def main():
    check_positive_definite()
    check_random_partition()
    check_xor_slope()
    check_local_linear_map()
    check_fixed_point()
    check_irrelevant_features()
    check_additive_limit()
    check_invariance()
    path = common.save_json(OUT, "theory_checks.json")
    print("saved", path)


if __name__ == "__main__":
    main()
