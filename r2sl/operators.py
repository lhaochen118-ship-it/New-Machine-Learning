"""Fit and freeze candidate corrections on P = A u B (spec 2.3): h_j = Phi_j w_j, ridge lambda=.1, amplitudes in
the fixed grid. Nothing here reads C."""
from .config import GAMMAS
from .moments import ridge


def freeze_candidates(chosen, cols, rP):
    frozen = {}
    for k in chosen:
        g, pp = cols[k]
        w = ridge(pp, rP)
        for gamma in GAMMAS:
            frozen[(k, gamma)] = (g, w.copy())
    return frozen
