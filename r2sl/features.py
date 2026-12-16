"""Label-free feature bank, frozen on B0 (spec 2.1). Groups 00-05; each standardized by B0 mean/sd, columns with
sd<1e-8 removed, clipped to [-5, 5]; at most 128 columns, sampled with PCG64(seed+1009+group id)."""
from dataclasses import dataclass

import numpy as np

from .config import CLIP, GROUP_SEED_OFFSET, GROUPS, HINGES, MAX_COLUMNS, RFF


def midrank(x, sorted_train):
    x = np.asarray(x, float)
    out = np.empty_like(x, dtype=float)
    n = sorted_train.shape[0]
    for j in range(x.shape[1]):
        s = sorted_train[:, j]
        out[:, j] = (np.searchsorted(s, x[:, j], "left") + np.searchsorted(s, x[:, j], "right")) / (2.0 * n)
    return out


def _sample_indices(total, k, rng):
    return np.arange(total) if total <= k else np.sort(rng.choice(total, k, replace=False))


def pair_decode(k, d):
    """Lexicographic index k -> (i, j), i<j, without listing all d(d-1)/2 pairs."""
    lo, hi = 0, d - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid * (2 * d - mid - 1) // 2 <= k:
            lo = mid
        else:
            hi = mid
    return lo, lo + 1 + k - lo * (2 * d - lo - 1) // 2


class _Map:
    """Raw (pre-standardization) map of one group; plain parameters instead of closures so it can be hashed."""

    def __init__(self, gid, d, rng):
        self.gid = gid
        if gid in (1, 5):
            self.idx = _sample_indices(d, MAX_COLUMNS, rng)
        elif gid == 2:
            idx = _sample_indices(3 * d, MAX_COLUMNS, rng)
            self.col, self.q = idx // 3, np.array(HINGES)[idx % 3]
        elif gid == 3:
            total = d * (d - 1) // 2
            self.pairs = (np.array([pair_decode(int(k), d) for k in _sample_indices(total, MAX_COLUMNS, rng)])
                          if total else np.zeros((0, 2), int))
        elif gid == 4:
            self.omega = rng.normal(0, 2 / np.sqrt(d), (d, RFF))
            self.phase = rng.uniform(0, 2 * np.pi, RFF)

    @property
    def empty(self):
        return self.gid == 3 and len(self.pairs) == 0

    def __call__(self, x, u):
        g = self.gid
        if g == 0:
            return np.ones((len(x), 1))
        if g == 1:
            return u[:, self.idx]
        if g == 5:
            return x[:, self.idx]
        if g == 2:
            return np.maximum(u[:, self.col] - self.q, 0)
        if g == 3:
            return (u[:, self.pairs[:, 0]] - 0.5) * (u[:, self.pairs[:, 1]] - 0.5)
        return np.sqrt(2 / RFF) * np.cos(u @ self.omega + self.phase)

    def params(self):
        return [a for a in (getattr(self, k, None) for k in ("idx", "col", "q", "pairs", "omega", "phase"))
                if a is not None]


@dataclass
class Group:
    key: str
    mapping: object
    center: np.ndarray
    scale: np.ndarray
    mask: np.ndarray

    @property
    def p(self):
        return int(self.mask.sum())

    def transform(self, X, U):
        p = self.mapping(X, U)[:, self.mask]
        return np.clip((p - self.center) / self.scale, -CLIP, CLIP)


def fit_bank(X, seed):
    """Returns (sorted B0 columns, groups, skipped) where skipped lists (key, reason) for empty groups."""
    X = np.asarray(X, float)
    d = X.shape[1]
    sorted_x = np.sort(X, axis=0)
    U = midrank(X, sorted_x)
    groups, skipped = [], []
    for gid, name in enumerate(GROUPS):
        key = f"{gid:02d}_{name}"
        rng = np.random.default_rng(seed + GROUP_SEED_OFFSET + gid)
        mapping = _Map(gid, d, rng)
        if mapping.empty:
            skipped.append((key, "no feature pairs (d<2)"))
            continue
        phi = mapping(X, U)
        center, scale = phi.mean(0), phi.std(0)
        mask = scale >= 1e-8
        if gid == 0:   # intercept kept uncentered
            center, scale, mask = np.zeros(1), np.ones(1), np.ones(1, dtype=bool)
        if mask.any():
            groups.append(Group(key, mapping, center[mask], scale[mask], mask))
        else:
            skipped.append((key, "all columns constant on B0"))
    return sorted_x, groups, skipped
