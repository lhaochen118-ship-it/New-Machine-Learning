"""MCX-R: post-hoc monotone rearrangement of a fitted CatBoost model (docs/mcx_theory.md).

Why: the contraction lemma behind MCX holds for a projection, but CatBoost's constrained training is not a projection
of the free fit (each tree is grown under the constraint), so a "correct" constraint can still cost accuracy, as the
round-6 runs showed. Rearrangement (Chernozhukov, Fernandez-Val & Galichon 2009) is applied to the fitted function:
along x_j, for every fixed x_{-j}, the values of f on an equal-mass grid of x_j are sorted. Their theorem: if the true
function is monotone in x_j, the rearranged estimate is never farther from it in L_p than the original, for ANY
estimator, and sequential rearrangement in several coordinates keeps this property. So the only risk is a wrong
constraint, which MCX-R guards against with a paired test on the inner early-stopping rows (same model, same rows).

Prediction: for a row x and constrained columns j1..jk (k <= MAX_K), the model is evaluated on the grid of j1 (and,
nested, of j2), the values are sorted (ascending for sign +1), and the value at the rank of x_j in the grid is read.
"""
import numpy as np

G_GRID, MAX_K = 32, 2


def grid_of(x):
    return np.unique(np.quantile(x, (np.arange(G_GRID) + 0.5) / G_GRID))


def rearranged_raw(raw_fn, X, specs):
    """specs: list of (j, sign, grid). Returns rearranged raw predictions for the rows of X.
    Each row's own x_j is added to the grid, so a function that is already monotone in x_j is returned unchanged."""
    if not specs:
        return raw_fn(X)
    (j, s, g), rest = specs[0], specs[1:]
    n, G = len(X), len(g)
    Z = np.repeat(X[None], G + 1, 0)
    Z[:G, :, j] = g[:, None]                     # last slice keeps the row's own x_j
    V = rearranged_raw(raw_fn, Z.reshape(-1, X.shape[1]), rest).reshape(G + 1, n)
    V = np.sort(s * V, axis=0) * s
    pos = np.searchsorted(g, X[:, j], side="left")  # number of grid points strictly below x_j = rank of x_j
    return V[pos, np.arange(n)]


def pointwise_loss(task, y, r):
    if task == "clf":
        p = np.clip(1 / (1 + np.exp(-r)), 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return (y - r) ** 2
