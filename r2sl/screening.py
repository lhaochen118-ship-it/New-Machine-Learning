"""Replicated screening score S_j = a'W_j b (spec 2.2) and the selection rules of each variant."""
import numpy as np

from .config import RANDOM_VARIANT_SEED_OFFSET, TOP_K
from .moments import covariance_factor, energy, moments


def score_groups(bank, X0, U0, XP, UP, rP, nA, single=False):
    """Signed scores per group key. X0/U0: B0 rows (W only); XP/UP/rP: A then B rows, with nA rows of A."""
    scores, cols = {}, {}
    for g in bank:
        pp = g.transform(XP, UP)
        f = covariance_factor(g.transform(X0, U0))
        if single:
            m = moments(pp, rP)
            s = energy(m, m, f)
        else:
            s = energy(moments(pp[:nA], rP[:nA]), moments(pp[nA:], rP[nA:]), f)
        scores[g.key], cols[g.key] = s, (g, pp)
    return scores, cols


def choose(scores, variant, seed):
    keys = sorted(scores)
    if variant == "no_select":
        return keys
    if variant == "random":
        rng = np.random.default_rng(seed + RANDOM_VARIANT_SEED_OFFSET)
        return sorted(rng.choice(keys, min(TOP_K, len(keys)), replace=False).tolist())
    if variant.startswith("fixed_"):
        target = {"fixed_rff": "04_rff", "fixed_linear": "01_rank_linear"}[variant]
        return [target] if target in scores else []
    ordered = sorted(scores, key=lambda k: (-scores[k], k))   # descending score, ties by group id
    return [k for k in ordered if scores[k] > 0][:TOP_K]
