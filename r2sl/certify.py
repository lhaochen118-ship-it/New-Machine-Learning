"""Certification on C (spec 2.4, T05-T07) and the exploratory selector."""
import numpy as np

from .config import CAP, DELTA, MIN_C


def scalar_gate(a_lower, b_upper):
    return 0.0 if b_upper <= 0 else float(np.clip(a_lower / b_upper, 0, 1))


def capped_loss(y, pred, cap=CAP):
    with np.errstate(over="ignore", invalid="ignore"):
        return np.minimum(np.abs(np.asarray(y, float) - np.asarray(pred, float)), np.sqrt(cap)) ** 2


def radius(var, n, M, cap=CAP, delta=DELTA, method="bernstein"):
    if method == "bernstein":
        z = np.log(2 * M / delta)
        return float(np.sqrt(2 * var * z / n) + 14 * cap * z / (3 * (n - 1)))
    if method == "hoeffding":
        return float(cap * np.sqrt(2 * np.log(M / delta) / n))
    raise ValueError("unknown method")


def certify(y, base, candidates, cap=CAP, delta=DELTA, method="bernstein"):
    """candidates: list of (key, frozen prediction). Returns (selected key or None, rows). Computed once; never
    refits. Ties in LCB go to the lexicographically smallest key (group id, then ascending gamma)."""
    if not 0 < delta < 1 or cap <= 0 or len(y) < MIN_C:
        raise ValueError("invalid certification configuration")
    y = np.asarray(y, float)
    base = np.asarray(base, float)
    if y.ndim != 1 or base.shape != y.shape or not np.isfinite(y).all() or not np.isfinite(base).all():
        raise ValueError("invalid calibration arrays")
    if not candidates:
        return None, []
    if len({key for key, _ in candidates}) != len(candidates):
        raise ValueError("duplicate candidate keys")
    n, M = len(y), len(candidates)
    baseline = capped_loss(y, base, cap)
    rows = []
    for key, pred in sorted(candidates, key=lambda z: z[0]):
        pred = np.asarray(pred, float)
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError("invalid candidate")
        d = baseline - capped_loss(y, pred, cap)
        mean, var = float(d.mean()), float(d.var(ddof=1))
        rad = radius(var, n, M, cap, delta, method)
        rows.append(dict(key=key, mean=mean, variance=var, radius=rad, lcb=mean - rad, n_c=n, M=M))
    best = max(rows, key=lambda row: row["lcb"])   # max keeps the first (smallest key) on ties
    return (best["key"] if best["lcb"] > 0 else None), rows


def explore_select(y, base, candidates):
    """R2SL-E: best mean raw squared-loss improvement on C; fallback if <=0. No statistical claim."""
    y = np.asarray(y, float)
    rows = [dict(key=k, mean=float(np.mean((y - base) ** 2 - (y - np.asarray(p)) ** 2)))
            for k, p in sorted(candidates, key=lambda z: z[0])]
    if not rows:
        return None, rows
    best = max(rows, key=lambda z: z["mean"])
    return (best["key"] if best["mean"] > 0 else None), rows
