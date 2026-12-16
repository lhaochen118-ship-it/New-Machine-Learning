"""Ridge moments and energies (spec 2.2, T02-T04). Cholesky solves only, no explicit inverse."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .config import LAM


def ridge(phi, r, lam=LAM):
    n, p = phi.shape
    if n == 0 or p == 0 or lam <= 0:
        raise ValueError("empty matrix or nonpositive lambda")
    return cho_solve(cho_factor(phi.T @ phi / n + lam * np.eye(p)), phi.T @ r / n)


def covariance_factor(phi, lam=LAM):
    n, p = phi.shape
    return cho_factor(phi.T @ phi / n + lam * np.eye(p))


def moments(phi, r):
    return phi.T @ r / len(r)


def energy(a, b, factor):
    return float(a @ cho_solve(factor, b))


def replicated_variance(m, W, CA, CB):
    """T04: Var(a'Wb) for a=m+u, b=m+v, independent zero-mean u, v with covariances CA, CB."""
    return float(m @ W @ CA @ W @ m + m @ W @ CB @ W @ m + np.trace(W @ CB @ W @ CA))


def effective_dimension(phi, lam=LAM):
    """tr(Sigma (Sigma + lam I)^-1) from the eigenvalues of Sigma = phi'phi/n."""
    ev = np.clip(np.linalg.eigvalsh(phi.T @ phi / len(phi)), 0, None)
    return float(np.sum(ev / (ev + lam)))
