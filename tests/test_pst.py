import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pst.boost import PSTClassifier, PSTRegressor, apply_tree, build_tree  # noqa: E402


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    Xb = rng.integers(0, 8, size=(n, 3)).astype(np.int32)
    g = rng.normal(size=n) + (Xb[:, 0] > 3) * 2 - (Xb[:, 1] > 5) * (Xb[:, 0] <= 3) * 3
    return Xb, g, np.ones(n)


def _gain(g, h, lam, masks):
    return sum(g[m].sum() ** 2 / (h[m].sum() + lam) for m in masks)


def test_oblivious_matches_brute_force():
    Xb, g, h = _data()
    feats, bins, leaf, nd = build_tree(Xb, g, h, 8, 2, 1.0, np.inf, 5)
    assert nd == 0 and all(len(set(f)) == 1 for f in feats)
    # level-1 shared split must maximise the pooled gain over all (j, b)
    best = max(itertools.product(range(3), range(7)),
               key=lambda jb: _gain(g, h, 1.0, [Xb[:, jb[0]] <= jb[1], Xb[:, jb[0]] > jb[1]]))
    assert (feats[0][0], bins[0][0]) == best


def test_free_tree_deviates_and_pst_is_in_between():
    Xb, g, h = _data()
    n_free = build_tree(Xb, g, h, 8, 3, 1.0, 0.0, 5)[3]
    n_pst = build_tree(Xb, g, h, 8, 3, 1.0, 1.0, 5)[3]
    assert n_free >= n_pst >= 0 and n_free > 0


def test_leaves_are_newton_steps():
    Xb, g, h = _data()
    feats, bins, leaf, _ = build_tree(Xb, g, h, 8, 2, 2.0, 1.0, 5)
    node = apply_tree(Xb, feats, bins)
    for k in range(4):
        m = node == k
        assert np.isclose(leaf[k], -g[m].sum() / (h[m].sum() + 2.0))


def test_models_learn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1500, 4))
    y = np.sin(X[:, 0]) + (X[:, 1] > 0) * X[:, 2]
    for c in (0.0, 1.0, np.inf):
        r = PSTRegressor(c=c, max_rounds=200, random_state=0).fit(X[:1000], y[:1000])
        assert np.mean((r.predict(X[1000:]) - y[1000:]) ** 2) < 0.3 * np.var(y)
    yc = (y > 0).astype(int)
    m = PSTClassifier(max_rounds=200).fit(X[:1000], yc[:1000])
    assert (m.predict(X[1000:]) == yc[1000:]).mean() > 0.85
