"""Fingerprints for the leakage firewall (U15): everything built before C is hashed."""
import hashlib

import numpy as np

from .config import GAMMAS, LAM


def candidate_hash(seed, variant, mode, X0, t0, XP, rP, base0, frozen, U0):
    h = hashlib.sha256()
    h.update(repr((seed, variant, mode, LAM, GAMMAS)).encode())
    for a in (X0, t0, XP, rP, base0):
        h.update(np.ascontiguousarray(a).tobytes())
    for key, (g, w) in sorted(frozen.items()):
        h.update(repr(key).encode())
        h.update(w.tobytes())
        h.update(g.center.tobytes())
        h.update(g.scale.tobytes())
        for prm in g.mapping.params():
            h.update(np.ascontiguousarray(prm).tobytes())
        h.update(g.transform(X0, U0).tobytes())
    return h.hexdigest()


def peak_rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
