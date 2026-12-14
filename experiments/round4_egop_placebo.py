"""Placebo control for round4_egop_sanity.py: same pipeline, but V = K random orthonormal directions
(seeded), so any gain here is the generic effect of extra oblique features, not EGOP."""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import round4_egop_sanity as E


def rand_dirs(pred, Xtr, seed):
    p = Xtr.shape[1]
    Q, _ = np.linalg.qr(np.random.default_rng(1000 + seed).normal(size=(p, E.K)))
    return Q, np.ones(p)


E.egop_dirs = rand_dirs

if __name__ == "__main__":
    ddir, out = sys.argv[1], sys.argv[2]
    jobs = [(ddir, r, s) for r in E.REAL for s in (0, 1)]
    with Pool(4) as pool, open(out, "w") as fh:
        for r in pool.imap_unordered(E.job, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
