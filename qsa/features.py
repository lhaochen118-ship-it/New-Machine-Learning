"""Finite feature maps of the quantile-Sobolev kernels (Lemmas 1-2 of the CSAK report).

Lemma 1:  6 R(u,v) = int_0^1 [sqrt6 phi_s(u)] [sqrt6 phi_s(v)] ds,  phi_s(u) = 1[u>s] - (1-s)
Lemma 2:  360 H(u,v) = int_0^1 [sqrt360 psi_s(u)] [sqrt360 psi_s(v)] ds,
          psi_s(u) = (u-s)_+ - (1-s) u + s(1-s)/2
The midpoint rule with M nodes s_m = (m - 1/2)/M turns each integral into an inner
product of M explicit features (Proposition Q1 in docs/qsa_theory.md bounds the error).
"""
from __future__ import annotations

import numpy as np

COMPONENTS = ("stump", "hinge", "linear")


def nodes(M: int) -> np.ndarray:
    return (np.arange(M) + 0.5) / M


def stump_features(u: np.ndarray, M: int) -> np.ndarray:
    s = nodes(M)
    return np.sqrt(6.0 / M) * ((u[:, None] > s[None, :]) - (1.0 - s[None, :]))


def hinge_features(u: np.ndarray, M: int) -> np.ndarray:
    s = nodes(M)[None, :]
    u = u[:, None]
    psi = np.maximum(u - s, 0.0) - (1.0 - s) * u + 0.5 * s * (1.0 - s)
    return np.sqrt(360.0 / M) * psi


def linear_features(u: np.ndarray) -> np.ndarray:
    return np.sqrt(12.0) * (u[:, None] - 0.5)


def component_features(u, comp, M):
    if comp == "stump":
        return stump_features(u, M)
    if comp == "hinge":
        return hinge_features(u, M)
    if comp == "linear":
        return linear_features(u)
    raise ValueError(comp)


class QuantileSobolevMap:
    """Phi(U) = [blocks (feature j, component c)], with a group index per column.

    Column blocks are ordered feature-major.  ``groups_`` holds the block id of
    every column; ``group_info_`` lists (feature, component, size).
    """

    def __init__(self, M: int = 16, components=COMPONENTS):
        self.M = M
        self.components = tuple(components)

    def fit(self, d: int):
        self.d_ = d
        info, g = [], []
        for j in range(d):
            for c in self.components:
                size = 1 if c == "linear" else self.M
                g += [len(info)] * size
                info.append((j, c, size))
        self.groups_ = np.asarray(g)
        self.group_info_ = info
        return self

    def transform(self, U):
        blocks = [component_features(U[:, j], c, self.M) for (j, c, _) in self.group_info_]
        return np.hstack(blocks)


def random_pair_features(U, pairs, s, t, comps, components=COMPONENTS):
    """Random centred interaction features z_r(u) = g_{c1}(u_j; s) g_{c2}(u_k; t).

    pairs: (R, 2) int; s, t: (R,) thresholds in (0,1); comps: (R, 2) component ids.
    Each factor g_c is the single-node version of the component feature
    (sqrt6 phi_s, sqrt360 psi_s, sqrt12 (u-1/2)), times sqrt(#components) so that
    E_{c,s}[g(u) g(v)] = a(u,v) = 6R + 360H + 12 lin  (sum of the three component
    kernels, mean diagonal 3; checked in tests/test_qsa.py).
    """
    k = np.sqrt(len(components))
    out = np.empty((U.shape[0], len(s)))

    def g(u, c, thr):
        name = components[c]
        if name == "stump":
            return np.sqrt(6.0) * ((u > thr) - (1.0 - thr))
        if name == "hinge":
            return np.sqrt(360.0) * (np.maximum(u - thr, 0.0) - (1.0 - thr) * u + 0.5 * thr * (1.0 - thr))
        return np.sqrt(12.0) * (u - 0.5)

    for r in range(len(s)):
        j, l = pairs[r]
        out[:, r] = k * g(U[:, j], comps[r, 0], s[r]) * k * g(U[:, l], comps[r, 1], t[r])
    return out
