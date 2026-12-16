"""Construction split inside the outer training rows: B0 (backbone, feature bank, W), A and B (replicated
moments; candidate fit on A+B), C (certification only)."""
import hashlib

import numpy as np

from .config import MIN_N, SPLIT, SPLIT_SEED_OFFSET


def split_indices(n, seed):
    if n < MIN_N:
        raise ValueError(f"n must be >={MIN_N}")
    order = np.random.default_rng(seed + SPLIT_SEED_OFFSET).permutation(n)
    p, q = int(SPLIT["B0"] * n), int(SPLIT["A"] * n)
    return dict(B0=order[:p], A=order[p:p + q], B=order[p + q:p + 2 * q], C=order[p + 2 * q:])


def split_hash(ids):
    return hashlib.sha256(np.concatenate([ids[k] for k in ("B0", "A", "B", "C")]).tobytes()).hexdigest()
