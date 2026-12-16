"""R2SL Wave 0: unit (U), synthetic mechanism (S) and scale/integration (L) tests of TEST_REGISTRY.json.

    python -m experiments.r2sl.wave0 --all --jobs 2          # every test, each in its own subprocess
    python -m experiments.r2sl.wave0 --test U01              # one test, prints one JSON row

Each test writes one row to results/r2sl/wave0/test_results.jsonl with status PASS / FAIL / BLOCKED / ERROR /
SKIPPED, observed values, the registry threshold, seeds, runtime, peak RSS, git SHA and config hash. Thresholds are
the registry's; nothing is tuned after seeing outcomes. Mechanism tests use the fixed oracle backbone b=2x0+x1.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import zlib
from itertools import combinations, product

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import cho_solve
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from r2sl import R2SLRegressor, config_hash  # noqa: E402
from r2sl import config as C  # noqa: E402
from r2sl.backbone import OracleBackbone, RidgeBackbone  # noqa: E402
from r2sl.certify import capped_loss, certify, radius, scalar_gate  # noqa: E402
from r2sl.features import midrank  # noqa: E402
from r2sl.moments import covariance_factor, energy, replicated_variance, effective_dimension  # noqa: E402

OUT = os.path.join(ROOT, "results", "r2sl", "wave0")
REGISTRY = json.load(open(os.path.join(ROOT, "docs", "r2sl", "spec_v1.0", "TEST_REGISTRY.json")))
REG = {t["id"]: t for t in REGISTRY["tests"] if t["wave"] == 0}
# Branches implemented in this round. HG (local partitions), SG (sparse forest GP) and ORL (orthogonal
# calibration) are optional extensions that are not implemented: their simulation tests are SKIPPED, while their
# pure theory unit tests (closed-form checks of T08, T10, T11, T16) are still run.
SKIPPED = {"U12": "SG extension (sparse random-partition GP) not implemented in this round",
           "S06": "HG extension (local partition candidates) not implemented in this round",
           "S08": "ORL extension (orthogonalized features) not implemented in this round",
           "S11": "SG extension (sparse random-partition GP) not implemented in this round",
           "L02": "SG extension (sparse random-partition GP) not implemented in this round"}


def git_sha():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def stream(tid, *keys):
    return np.random.default_rng(np.random.SeedSequence([zlib.crc32(tid.encode()), *keys]))


# ----------------------------------------------------------------------------------------------- synthetic data
def b_oracle(X):
    return 2 * X[:, 0] + X[:, 1]


def draw(rng, n, d, g, noise):
    X = rng.uniform(-1, 1, (n, d))
    sd = noise(X) if callable(noise) else noise
    return X, b_oracle(X) + g(X) + sd * rng.normal(size=n)


def oracle_energies(model, g, X_or, chunk=50000, need_sigma=True):
    """Per group: m = E[(g/sigma) phi], Sigma = E[phi phi'] on the independent oracle rows, feature map frozen on
    B0; returns E_j = m'(Sigma+.1I)^-1 m (when need_sigma) and m (for the S09 target m'W_B0 m)."""
    acc = {grp.key: [np.zeros(grp.p), np.zeros((grp.p, grp.p)) if need_sigma else None] for grp in model.bank_}
    for s in range(0, len(X_or), chunk):
        Xc = X_or[s:s + chunk]
        Uc = midrank(Xc, model.sorted_)
        gc = g(Xc) / model.sigma_
        for grp in model.bank_:
            ph = np.ascontiguousarray(grp.transform(Xc, Uc))
            acc[grp.key][0] += ph.T @ gc
            if need_sigma:
                acc[grp.key][1] += ph.T @ ph
    out = {}
    for k, (m, S) in acc.items():
        m = m / len(X_or)
        E = float(m @ np.linalg.solve(S / len(X_or) + C.LAM * np.eye(len(m)), m)) if need_sigma else None
        out[k] = dict(E=E, m=m)
    return out


def raw_gain(model, Xt, yt):
    """Test MSE of the frozen B0 backbone minus test MSE of the model (original units); >0 means improvement."""
    return float(np.mean((yt - model.predict_base(Xt)) ** 2) - np.mean((yt - model.predict(Xt)) ** 2))


def mech_rep(tid, rep, g, noise=0.2, n=4000, d=12, variants=(("explore", "full"), ("strict", "full")),
             oracle=True, n_test=20000, n_oracle=200000):
    rng = stream(tid, rep, 0)
    X, y = draw(rng, n, d, g, noise)
    Xt, yt = draw(stream(tid, rep, 1), n_test, d, g, noise)
    res = {}
    for mode, var in variants:
        m = R2SLRegressor(seed=rep, backbone_factory=lambda: OracleBackbone(b_oracle), mode=mode, variant=var)
        m.fit(X, y)
        res[(mode, var)] = dict(model=m, gain=raw_gain(m, Xt, yt), chosen=list(m.chosen_), selected=m.selected_,
                                scores=dict(m.scores_))
    if oracle:
        m = res[variants[0]]["model"]
        Xo = stream(tid, rep, 2).uniform(-1, 1, (n_oracle, d))
        orc = oracle_energies(m, g, Xo)
        gnorm = float(np.mean((g(Xo) / m.sigma_) ** 2))
        res["oracle"] = dict(E={k: v["E"] for k, v in orc.items()}, gnorm=gnorm)
    return res


def recovery_ratio(chosen, E):
    top = max(E.values())
    if top <= 0:
        return None
    return max([E[k] for k in chosen], default=0.0) / top


def summarize_mechanism(tid, g, reps=40, extra_variants=(), track=None):
    variants = (("explore", "full"), ("strict", "full")) + tuple(extra_variants)
    rows = []
    for rep in range(reps):
        r = mech_rep(tid, rep, g, variants=variants)
        E = r["oracle"]["E"]
        row = dict(rep=rep, ratio=recovery_ratio(r[("explore", "full")]["chosen"], E),
                   gain_E=r[("explore", "full")]["gain"], gain_S=r[("strict", "full")]["gain"],
                   S_accept=r[("strict", "full")]["selected"] is not None, chosen=r[("explore", "full")]["chosen"],
                   best_group=max(E, key=E.get), bank_approx_error=1 - max(E.values()) / r["oracle"]["gnorm"])
        for mode, var in extra_variants:
            row[f"gain_{var}"] = r[(mode, var)]["gain"]
            row[f"ratio_{var}"] = recovery_ratio(r[(mode, var)]["chosen"], E)
        if track:
            row["tracked_selected"] = track in row["chosen"]
        rows.append(row)
    ratios = [r["ratio"] for r in rows if r["ratio"] is not None]
    obs = dict(reps=reps, median_ratio=float(np.median(ratios)) if ratios else None,
               omitted_zero_denominator=reps - len(ratios), median_gain_E=float(np.median([r["gain_E"] for r in rows])),
               mean_gain_E=float(np.mean([r["gain_E"] for r in rows])),
               median_gain_S=float(np.median([r["gain_S"] for r in rows])),
               strict_accept_rate=float(np.mean([r["S_accept"] for r in rows])),
               median_bank_approx_error=float(np.median([r["bank_approx_error"] for r in rows])),
               best_group_counts=_counts([r["best_group"] for r in rows]))
    for _, var in extra_variants:
        obs[f"median_gain_{var}"] = float(np.median([r[f"gain_{var}"] for r in rows]))
        rr = [r[f"ratio_{var}"] for r in rows if r[f"ratio_{var}"] is not None]
        obs[f"median_ratio_{var}"] = float(np.median(rr)) if rr else None
    if track:
        obs["tracked_group"] = track
        obs["tracked_selected_rate"] = float(np.mean([r["tracked_selected"] for r in rows]))
    ok = obs["median_ratio"] is not None and obs["median_ratio"] >= 0.8 and obs["median_gain_E"] > 0
    return ok, obs, rows


def _counts(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


# ------------------------------------------------------------------------------------------------- unit tests
def U01():
    rng = np.random.default_rng(0)
    N = 10000
    X = rng.normal(size=(N, 3))
    f = np.sin(X[:, 0]) + X[:, 1] * X[:, 2]
    b = 0.5 * X[:, 0]
    h = np.tanh(X[:, 1]) - 0.3
    g = f - b
    errs = []
    for eps in (np.zeros(N), 0.5 * rng.normal(size=N)):
        y = f + eps
        lhs = np.mean((y - b - h) ** 2) - np.mean((y - b) ** 2)
        rhs = np.mean((h - g) ** 2) - np.mean(g ** 2) - 2 * np.mean(eps * h)   # cross term is 0 in population
        errs.append(abs(lhs - rhs))
    obs = dict(discrepancy_eps0=errs[0], discrepancy_with_noise_cross_term=errs[1])
    return max(errs) <= 1e-10, obs


def U02():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(8, 8))
    S = A @ A.T + 0.5 * np.eye(8)
    m = rng.normal(size=8)
    w = np.linalg.solve(S, m)
    G = lambda v: 2 * v @ m - v @ S @ v
    diff = abs(G(w) - m @ w)
    others = [G(w + rng.normal(size=8)) for _ in range(100)]
    return diff <= 1e-10 and max(others) <= G(w), dict(abs_difference=float(diff), optimum=float(G(w)),
                                                       max_random=float(max(others)))


def U03():
    rng = np.random.default_rng(2)
    P = rng.normal(size=(300, 6))
    P = np.c_[P, P[:, 0], P[:, 1]]           # p=8 with duplicate columns
    r = P @ rng.normal(size=8) + rng.normal(size=300)
    S, m = P.T @ P / 300, P.T @ r / 300
    w = np.linalg.solve(S + 0.1 * np.eye(8), m)
    E = m @ w
    G = 2 * w @ m - w @ S @ w
    ident = abs(G - (E + 0.1 * w @ w))
    proj = m @ np.linalg.pinv(S) @ m
    ok = ident <= 1e-10 and np.isfinite(w).all() and G >= 0 and G <= proj + 1e-10
    return ok, dict(identity_error=float(ident), ridge_gain=float(G), pinv_projection_gain=float(proj),
                    finite=bool(np.isfinite(w).all()))


def _cross_mc(m, reps, nA, nB, W, seed):
    rng = np.random.default_rng(seed)
    d = len(m)
    a = m + rng.normal(size=(reps, d)) / np.sqrt(nA)       # mean of nA iid N(m, I) draws
    b = m + rng.normal(size=(reps, d)) / np.sqrt(nB)
    return a, b


def U04():
    m, W = 0.2 * np.ones(5), np.diag([1.0, 2.0, 0.5, 1.5, 3.0])
    a, b = _cross_mc(m, 5000, 100, 100, W, 3)
    cross = np.einsum("ij,jk,ik->i", a, W, b)
    se = cross.std(ddof=1) / np.sqrt(len(cross))
    disc = abs(cross.mean() - m @ W @ m)
    return disc <= 4 * se, dict(mc_mean=float(cross.mean()), exact=float(m @ W @ m), discrepancy=float(disc),
                                mc_se=float(se))


def U05():
    m, W = np.zeros(5), np.diag([1.0, 2.0, 0.5, 1.5, 3.0])
    a, b = _cross_mc(m, 5000, 100, 100, W, 3)
    cross = np.einsum("ij,jk,ik->i", a, W, b)
    pooled = (a + b) / 2                                          # mean of the 200 pooled rows
    single = np.einsum("ij,jk,ik->i", pooled, W, pooled)
    trace_bias = np.trace(W) / 200
    se_c, se_s = cross.std(ddof=1) / np.sqrt(5000), single.std(ddof=1) / np.sqrt(5000)
    ok = abs(cross.mean()) <= 4 * se_c and abs(single.mean() - trace_bias) <= 4 * se_s
    return ok, dict(cross_mean=float(cross.mean()), cross_se=float(se_c), single_mean=float(single.mean()),
                    exact_single_bias=float(trace_bias), single_bias_discrepancy=float(single.mean() - trace_bias),
                    single_se=float(se_s))


def U06():
    rng = np.random.default_rng(6)
    m = np.array([0.3, -0.2, 0.1, 0.4, -0.1])
    CA, CB = np.diag(np.linspace(0.02, 0.06, 5)), np.diag(np.linspace(0.03, 0.07, 5))
    A = rng.normal(size=(5, 5))
    W = A @ A.T / 5 + 0.5 * np.eye(5)
    a = rng.multivariate_normal(m, CA, 20000)
    b = rng.multivariate_normal(m, CB, 20000)
    s = np.einsum("ij,jk,ik->i", a, W, b)
    ratio = s.var(ddof=1) / replicated_variance(m, W, CA, CB)
    return 0.9 <= ratio <= 1.1, dict(ratio=float(ratio), analytic=replicated_variance(m, W, CA, CB))


def U07():
    expect = [(-0.1, 0.8, 0.0), (0.0, 0.8, 0.0), (0.4, 0.8, 0.5), (2.0, 0.8, 1.0), (0.4, 0.0, 0.0)]
    grid = np.linspace(0, 1, 10001)
    got, disc = [], 0.0
    for aL, bU, want in expect:
        gam = scalar_gate(aL, bU)
        got.append(gam)
        if bU > 0:
            val = lambda gg: 2 * gg * aL - gg ** 2 * bU
            disc = max(disc, abs(val(grid).max() - val(gam)))
    ok = got == [e[2] for e in expect] and disc <= 1e-8
    return ok, dict(gates=got, expected=[e[2] for e in expect], optimum_discrepancy=float(disc))


def U08():
    n = 4000
    y, base = np.zeros(n), np.full(n, 4.0)
    sel_p, rows_p = certify(y, base, [(("00", 1.0), np.zeros(n))])
    sel_h, _ = certify(y, base, [(("00", 1.0), np.full(n, 8.0))])
    sel_t, _ = certify(y, base, [(("00", 1.0), base.copy())])
    # manual Bernstein: D = 16 - 0 = 16 for every row, variance 0, M = 1
    z = np.log(2 * 1 / 0.05)
    manual = 16.0 - (0.0 + 14 * 16 * z / (3 * (n - 1)))
    lcb_err = abs(rows_p[0]["lcb"] - manual)
    ok = sel_p is not None and sel_h is None and sel_t is None and lcb_err <= 1e-12
    return ok, dict(perfect_accepted=sel_p is not None, harmful_rejected=sel_h is None, tie_rejected=sel_t is None,
                    lcb=rows_p[0]["lcb"], manual_lcb=manual, lcb_error=float(lcb_err))


def U09():
    rng = np.random.default_rng(9)
    n = 1000
    y = rng.normal(size=n)
    base = y + 1.0
    cands = [(("01_a", 0.5), y + 0.2), (("01_a", 1.0), y + 0.2), (("02_b", 0.25), y + 0.5), (("03_c", 1.0), y + 0.9)]
    sel1, rows1 = certify(y, base, cands)
    order = rng.permutation(4)
    sel2, rows2 = certify(y, base, [cands[i] for i in order])
    tie_ok = sel1 == ("01_a", 0.5)                                   # equal gains -> lexicographic first
    invariant = sel1 == sel2 and [r["lcb"] for r in rows1] == [r["lcb"] for r in rows2]
    dup_rejected = False
    try:
        certify(y, base, [cands[0], cands[0]])
    except ValueError:
        dup_rejected = True
    nonfinite_rejected = False
    try:
        certify(y, base, [(("01_a", 1.0), np.r_[np.nan, y[1:]])])
    except ValueError:
        nonfinite_rejected = True
    small_rejected = False
    try:
        certify(y[:29], base[:29], cands[:1])
    except ValueError:
        small_rejected = True
    big = capped_loss(np.array([1e308, -1e308, 0.0]), np.array([-1e308, 1e308, 1e9]))
    m_ok = abs(rows1[0]["radius"] - radius(rows1[0]["variance"], n, 4)) <= 1e-15 and rows1[0]["M"] == 4
    ok = tie_ok and invariant and dup_rejected and nonfinite_rejected and small_rejected and big.max() <= 16 and m_ok
    return ok, dict(selected=list(sel1) if sel1 else None, order_invariant=invariant, tie_lexicographic=tie_ok,
                    duplicate_rejected=dup_rejected, nonfinite_rejected=nonfinite_rejected,
                    n_lt_30_rejected=small_rejected, max_capped_loss=float(big.max()), radius_uses_M=m_ok)


def U10():
    trueG, r = np.array([0.1, 0.2, -0.1]), 0.05
    worst = np.inf
    for dev in product((-r, 0.0, r), repeat=3):
        est = trueG + np.array(dev)
        lcb = est - r
        selG = trueG[int(np.argmax(lcb))] if lcb.max() > 0 else 0.0
        worst = min(worst, selG - (max(0.0, trueG.max() - 2 * r) - 1e-12))
    return worst >= 0, dict(min_slack=float(worst), arrays=27)


def U11():
    """T08 with a fixed 3-region partition: global gain = sum P(C_j) * regional gain; region with n<30 falls
    back; the multiple-testing count is (regions with n>=30) x candidates."""
    counts = np.array([29, 30, 100])
    probs = counts / counts.sum()
    gains = np.array([0.4, -0.2, 0.1])                     # known conditional gains of one fixed candidate
    rng = np.random.default_rng(11)
    region = np.repeat(np.arange(3), counts)
    d = gains[region] + 0.0 * rng.normal(size=len(region))
    global_gain = d.mean()
    weighted = float(np.sum(probs * gains))
    n_cands = 2
    tested = [j for j in range(3) if counts[j] >= C.MIN_C]
    fallback = [j for j in range(3) if counts[j] < C.MIN_C]
    ok = abs(global_gain - weighted) <= 1e-10 and fallback == [0] and len(tested) * n_cands == 4
    return ok, dict(global_gain=float(global_gain), weighted=weighted, fallback_regions=fallback,
                    tests_count=len(tested) * n_cands)


def U13():
    pts = np.array(list(product((-1, 1), repeat=2)), float)       # 4 equiprobable (X1, X2)
    b = pts[:, 0]
    g = 2 * pts[:, 0] + 3 * pts[:, 1]
    mB = np.array([g[b == v].mean() for v in b])                   # E[g | b]
    q = g - mB
    phi = pts[:, 0] * pts[:, 1] + pts[:, 1] ** 2 + pts[:, 0]      # any feature
    phi_t = phi - np.array([phi[b == v].mean() for v in b])
    cond0 = max(abs(phi_t[b == v].mean()) for v in (-1, 1))
    ok = np.mean(g ** 2) == 13 and np.mean(mB ** 2) == 4 and np.mean(q ** 2) == 9 and cond0 == 0
    return ok, dict(norm2=float(np.mean(g ** 2)), calibration=float(np.mean(mB ** 2)),
                    structural=float(np.mean(q ** 2)), max_cond_mean_phi_tilde=float(cond0))


def U14():
    g = np.array([3.0, 4.0])
    steps, gains = [np.array([1.0, 0.0]), np.array([0.0, 1.0])], []
    cur = g.copy()
    for h in steps:
        gam = cur @ h / (h @ h)
        gains.append(float((cur @ h) ** 2 / (h @ h)))
        cur = cur - gam * h
    # clipping counterexample: gamma restricted to [0, 1] -> first step gain 2*3*1 - 1 = 5 < 9
    clip_gain = float(2 * g[0] * 1.0 - 1.0)
    ok = gains[0] == 9 and np.linalg.norm(cur) == 0 and clip_gain < gains[0]
    return ok, dict(first_gain=gains[0], final_norm=float(np.linalg.norm(cur)), clipped_first_gain=clip_gain)


def U17():
    budget, costs, gains = 2, np.array([2, 1, 1]), np.array([3.0, 2.0, 2.0])
    best = max(((s, gains[list(s)].sum()) for k in range(4) for s in combinations(range(3), k)
                if costs[list(s)].sum() <= budget), key=lambda z: z[1])
    spent, greedy = 0, []
    for j in np.argsort(-gains, kind="stable"):                     # greedy by gain
        if spent + costs[j] <= budget:
            greedy.append(int(j))
            spent += costs[j]
    deltas = [0.05 / 3] * 3                                           # alpha spending over 3 rounds
    ok = spent <= budget and costs[list(best[0])].sum() <= budget and sum(deltas) <= 0.05 + 1e-15
    return ok, dict(greedy=greedy, greedy_gain=float(gains[greedy].sum()), optimum=list(best[0]),
                    optimum_gain=float(best[1]), greedy_caveat="greedy picks 3 while the optimum is 4",
                    sum_delta=float(sum(deltas)))


def U15():
    import r2sl.operators as ops
    rng = np.random.default_rng(15)
    n, d = 500, 5
    X = rng.uniform(-1, 1, (n, d))
    y = b_oracle(X) + 0.8 * np.sin(3 * X[:, 2]) + 0.2 * rng.normal(size=n)
    Xt = rng.uniform(-1, 1, (200, d))
    orig, holder, after = ops.ridge, {}, []

    def counted(*a, **k):
        after.append("read_C" in holder["m"].trace_)
        return orig(*a, **k)

    out = {}
    for name in ("orig", "mutC"):
        yy = y.copy()
        if name == "mutC":
            from r2sl.splits import split_indices
            yy[split_indices(n, 0)["C"]] += 5.0
        m = holder["m"] = R2SLRegressor(seed=0, mode="strict")
        ops.ridge = counted
        try:
            m.fit(X, yy)
        finally:
            ops.ridge = orig
        out[name] = m
    a, b = out["orig"], out["mutC"]
    after_c = ([e for e in a.trace_[a.trace_.index("read_C") + 1:] if e != "select"] if "read_C" in a.trace_ else [])
    after_c += ["ridge"] * int(sum(after))
    same = (a.split_hash_ == b.split_hash_ and a.candidate_hash_ == b.candidate_hash_ and a.scores_ == b.scores_
            and a.chosen_ == b.chosen_ and np.array_equal(a.base_.predict(Xt), b.base_.predict(Xt)))
    # outer test labels never enter fit(): refitting with any test labels gives identical predictions
    c = R2SLRegressor(seed=0, mode="strict").fit(X, y)
    test_ok = np.array_equal(a.predict(Xt), c.predict(Xt)) and a.candidate_hash_ == c.candidate_hash_
    ok = same and test_ok and not after_c
    return ok, dict(construction_identical_under_C_mutation=same, selection_orig=str(a.selected_),
                    selection_mutC=str(b.selected_), test_label_independent=test_ok,
                    fits_after_reading_C=after_c, trace=a.trace_)


def U16():
    res = {}
    rng = np.random.default_rng(16)
    X = rng.uniform(-1, 1, (300, 3))
    m = R2SLRegressor(seed=0).fit(X, np.full(300, 7.0))
    res["constant_target_exact_baseline"] = bool(m.gamma_ == 0 and np.all(m.predict(X) == 7.0))
    errs = 0
    for bad in (np.r_[np.nan, np.zeros(299)], np.zeros(150)):
        try:
            R2SLRegressor(seed=0).fit(X[:len(bad)], bad)
        except ValueError:
            errs += 1
    res["invalid_inputs_raise"] = errs == 2
    y = X[:, 0] + 0.3 * rng.normal(size=300)
    Xdup = np.c_[X, X[:, 0]]
    m1, m2 = R2SLRegressor(seed=4).fit(Xdup, y), R2SLRegressor(seed=4).fit(Xdup, y)
    res["duplicate_feature_finite"] = bool(np.isfinite(m1.predict(Xdup)).all())
    res["deterministic"] = bool(np.array_equal(m1.predict(Xdup), m2.predict(Xdup)) and m1.scores_ == m2.scores_)
    m3 = R2SLRegressor(seed=0).fit(X[:, :1], y)
    res["d1_pair_skipped"] = any(k.startswith("03_") for k, _ in m3.skipped_groups_)
    v = np.array([[0.0], [1.0], [1.0], [3.0]])
    res["ranks"] = midrank(v, np.sort(v, axis=0)).ravel().tolist()
    ok = all(res[k] for k in res if k != "ranks") and res["ranks"] == [0.125, 0.5, 0.5, 0.875]
    return ok, res


# ----------------------------------------------------------------------------------------- mechanism (S) tests
def S01():
    reps, acc, orc_gain = 200, 0, []
    for rep in range(reps):
        r = mech_rep("S01", rep, lambda X: np.zeros(len(X)), variants=(("strict", "full"),), oracle=False)
        acc += r[("strict", "full")]["selected"] is not None
        orc_gain.append(r[("strict", "full")]["gain"])
    bt = binomtest(acc, reps, 0.05, alternative="greater")
    ci = binomtest(acc, reps).proportion_ci(0.95, method="exact")
    obs = dict(reps=reps, acceptances=acc, rate=acc / reps, pvalue_greater_than_005=float(bt.pvalue),
               exact_95ci=[float(ci.low), float(ci.high)], mean_test_gain_of_fits=float(np.mean(orc_gain)))
    return bt.pvalue >= 0.05, obs


def S02():
    ok, obs, _ = summarize_mechanism("S02", lambda X: 0.8 * X[:, 3],
                                     extra_variants=(("explore", "fixed_linear"), ("explore", "single")))
    return ok, obs


def S03():
    ok, obs, _ = summarize_mechanism("S03", lambda X: 0.8 * np.sin(3 * np.pi * X[:, 2]) + 0.4 * np.cos(np.pi * X[:, 4]),
                                     extra_variants=(("explore", "single"),))
    return ok, obs


def S04():
    ok, obs, _ = summarize_mechanism("S04", lambda X: 0.8 * (X[:, 3] > 0) - 0.4, extra_variants=(("explore", "single"),))
    obs["partition_extension"] = "not implemented (HG); hinge bank only"
    return ok, obs


def S05():
    ok, obs, _ = summarize_mechanism("S05", lambda X: 1.2 * X[:, 4] * X[:, 5], extra_variants=(("explore", "single"),),
                                     track="03_pair")
    return ok, obs


def S07():
    noise = lambda X: 0.1 + np.abs(X[:, 0])
    null_scores, gains, accept, finite = {}, [], [], True
    for rep in range(40):
        r = mech_rep("S07n", rep, lambda X: np.zeros(len(X)), noise=noise, oracle=False)
        for k, v in r[("explore", "full")]["scores"].items():
            null_scores.setdefault(k, []).append(v)
            finite &= bool(np.isfinite(v))
    for rep in range(40):
        r = mech_rep("S07a", rep, lambda X: 0.5 * X[:, 4], noise=noise, oracle=False)
        gains.append(r[("explore", "full")]["gain"])
        accept.append(r[("strict", "full")]["selected"] is not None)
        finite &= bool(np.isfinite(r[("explore", "full")]["gain"]))
    z = {k: float(np.mean(v) / (np.std(v, ddof=1) / np.sqrt(len(v)))) if np.std(v) > 0 else 0.0
         for k, v in null_scores.items()}
    ok = finite and all(abs(v) <= 4 for v in z.values()) and np.median(gains) > 0
    return ok, dict(null_score_z_by_group=z, nonnull_median_gain_E=float(np.median(gains)),
                    strict_power=float(np.mean(accept)), all_finite=finite)


def S09():
    reps, n, d = 200, 800, 100
    mse = {"S": [], "NS": []}
    rank = {"S": [], "NS": []}
    null_scores = {}
    for rep in range(reps):
        nonnull = rep % 2 == 1
        g = (lambda X: 0.2 * X[:, 2]) if nonnull else (lambda X: np.zeros(len(X)))
        X, y = draw(stream("S09", rep, 0), n, d, g, 0.2)
        mods = {v: R2SLRegressor(seed=rep, backbone_factory=lambda: OracleBackbone(b_oracle), mode="explore",
                                 variant=v).fit(X, y) for v in ("full", "single")}
        m = mods["full"]
        if nonnull:
            Xo = stream("S09", rep, 2).uniform(-1, 1, (200000, d))
            orc = oracle_energies(m, g, Xo, need_sigma=False)
        else:                                   # g = 0 exactly, so m_oracle = 0 and the target is 0
            orc = {grp.key: dict(m=np.zeros(grp.p)) for grp in m.bank_}
        from r2sl.splits import split_indices
        i = split_indices(n, rep)["B0"]
        U0 = midrank(X[i], m.sorted_)
        target = {}
        for grp in m.bank_:
            mo = orc[grp.key]["m"]
            target[grp.key] = energy(mo, mo, covariance_factor(grp.transform(X[i], U0)))
        keys = sorted(target)
        for lab, v in (("S", "full"), ("NS", "single")):
            est = mods[v].scores_
            mse[lab].extend((est[k] - target[k]) ** 2 for k in keys)
            if nonnull:
                pairs = [(a, b) for a, b in combinations(keys, 2) if target[a] != target[b]]
                inv = 0.0
                for a, b in pairs:
                    hi, lo = (a, b) if target[a] > target[b] else (b, a)
                    inv += 1.0 if est[hi] < est[lo] else (0.5 if est[hi] == est[lo] else 0.0)
                rank[lab].append(inv / len(pairs))
        if not nonnull:
            for k in keys:
                null_scores.setdefault(k, []).append(m.scores_[k])
    z = {k: float(np.mean(v) / (np.std(v, ddof=1) / np.sqrt(len(v)))) for k, v in null_scores.items() if np.std(v) > 0}
    obs = dict(score_mse_S=float(np.mean(mse["S"])), score_mse_NS=float(np.mean(mse["NS"])),
               rank_error_S=float(np.mean(rank["S"])), rank_error_NS=float(np.mean(rank["NS"])),
               null_score_z_by_group=z, reps=reps, n=n, d=d)
    ok = (obs["score_mse_S"] < obs["score_mse_NS"] and obs["rank_error_S"] < obs["rank_error_NS"]
          and all(abs(v) <= 4 for v in z.values()))
    return ok, obs


def S10():
    g = lambda X: 0.5 * X[:, 3] + 0.4 * X[:, 5] * X[:, 7]
    obs, finite, maxp = {}, True, 0
    for d in (12, 100, 500):
        gains, effd, gaps = [], [], []
        for rep in range(40):
            r = mech_rep(f"S10_{d}", rep, g, d=d, oracle=False, variants=(("explore", "full"),))
            m = r[("explore", "full")]["model"]
            gains.append(r[("explore", "full")]["gain"])
            finite &= bool(np.isfinite(gains[-1])) and all(np.isfinite(v) for v in m.scores_.values())
            maxp = max(maxp, max(m.group_p_.values()))
            s = sorted(m.scores_.values(), reverse=True)
            gaps.append(float(s[0] - s[min(3, len(s) - 1)]))
            if rep < 5:
                from r2sl.splits import split_indices
                X, _ = draw(stream(f"S10_{d}", rep, 0), 4000, d, g, 0.2)
                i = split_indices(4000, rep)["B0"]
                U0 = midrank(X[i], m.sorted_)
                effd.append({grp.key: effective_dimension(grp.transform(X[i], U0)) for grp in m.bank_})
        obs[f"d{d}"] = dict(median_gain_E=float(np.median(gains)), mean_gain_E=float(np.mean(gains)),
                            median_score_gap_top1_vs_4th=float(np.median(gaps)),
                            effective_dimension_first5=effd)
    ok = finite and maxp <= 128 and obs["d12"]["median_gain_E"] > 0 and obs["d100"]["median_gain_E"] > 0
    obs.update(all_finite=finite, max_group_width=int(maxp))
    return ok, obs


def S12():
    amps = (0, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
    curve, viol = {}, 0
    for a in amps:
        acc, gains, v = [], [], 0
        for rep in range(40):
            gfun = lambda X, a=a: a * X[:, 3]
            rng = stream(f"S12_{a}", rep, 0)
            X, y = draw(rng, 4000, 12, gfun, 0.2)
            Xt, yt = draw(stream(f"S12_{a}", rep, 1), 20000, 12, gfun, 0.2)
            mods = {mode: R2SLRegressor(seed=rep, backbone_factory=lambda: OracleBackbone(b_oracle), mode=mode)
                    .fit(X, y) for mode in ("strict", "explore")}
            s = mods["strict"]
            acc.append(s.selected_ is not None)
            gains.append(raw_gain(mods["explore"], Xt, yt))
            if s.selected_ is not None:
                tt = (yt - s.mu_) / s.sigma_
                harm = np.mean(capped_loss(tt, s.predict_std(Xt))) > np.mean(capped_loss(tt, s.base_.predict(Xt)))
                v += int(harm)
        viol += v
        curve[str(a)] = dict(strict_accept_rate=float(np.mean(acc)), median_gain_E=float(np.median(gains)),
                             mean_gain_E=float(np.mean(gains)), no_harm_violations_on_test=v,
                             accepted=int(np.sum(acc)))
    strong = [str(a) for a in amps if a >= 0.25]
    s01 = _load_status("S01")
    n_acc = sum(c["accepted"] for c in curve.values())
    obs = dict(curve=curve, strong_amplitudes=strong, total_accepted=n_acc, total_test_violations=viol,
               violation_binom_p=float(binomtest(viol, max(n_acc, 1), 0.05, alternative="greater").pvalue),
               S01_status=s01,
               low_signal_misses={k: 40 - c["accepted"] for k, c in curve.items() if float(k) < 0.25})
    ok = all(curve[a]["median_gain_E"] > 0 for a in strong) and s01 == "PASS" and obs["violation_binom_p"] >= 0.05
    return ok, obs


# ------------------------------------------------------------------------------------------- scale / integration
_L01_CHILD = r"""
import os, sys, json, time, tracemalloc, resource
sys.path.insert(0, sys.argv[2])
import numpy as np
from r2sl import R2SLRegressor
n = int(sys.argv[1]); rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (n, 20)); y = 2*X[:,0] + X[:,1] + 0.5*X[:,3]*X[:,4] + 0.2*rng.normal(size=n)
tracemalloc.start(); t0 = time.perf_counter()
m = R2SLRegressor(seed=0, mode="strict").fit(X, y)
p = m.predict(X[:1000]); fit_s = time.perf_counter() - t0
cur, peak = tracemalloc.get_traced_memory()
print(json.dumps(dict(n=n, fit_s=fit_s, traced_peak_mb=peak/2**20,
      peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, finite=bool(np.isfinite(p).all()),
      selected=str(m.selected_))))
"""


def L01():
    rows = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for n in (1000, 5000, 20000, 100000):
        out = subprocess.check_output([sys.executable, "-c", _L01_CHILD, str(n), ROOT], env=env, text=True)
        rows.append(json.loads(out.strip().splitlines()[-1]))
    big = rows[-1]
    expo = float(np.log(rows[-1]["traced_peak_mb"] / rows[-2]["traced_peak_mb"]) / np.log(5))
    n2_mb = 8 * 100000 ** 2 / 2 ** 20
    ok = (big["peak_rss_mb"] <= 2048 and all(r["finite"] for r in rows) and big["traced_peak_mb"] < n2_mb / 100
          and expo < 1.5)
    return ok, dict(runs=rows, traced_peak_scaling_exponent_20k_to_100k=expo,
                    one_nxn_float64_mb_at_100k=n2_mb)


def L03():
    from experiments.r2sl.wave1 import run_job, protocol_hash
    import benchmark.protocol as P
    dsets, out = ["cpu_act", "elevators", "wine_quality"], []
    P.verify_data(dsets)
    for ds in dsets:
        for seed in (0, 1):
            out.extend(run_job(ds, seed, models=("CB_FULL", "R2SL_S", "R2SL_E")))
    rep = run_job("cpu_act", 0, models=("CB_FULL", "R2SL_S", "R2SL_E"))
    first = [r for r in out if r["dataset"] == "cpu_act" and r["seed"] == 0]
    repeat_ok = all(a["test_mse"] == b["test_mse"] and a["split_hash"] == b["split_hash"] for a, b in zip(first, rep))
    injected = run_job("cpu_act", 0, models=("R2SL_S",), inject_failure=True)
    inj_ok = (len(injected) == 1 and injected[0]["status"] == "error" and injected[0].get("test_mse") is None)
    schema = {"dataset", "seed", "model", "status", "test_mse", "split_hash", "protocol_hash", "fit_s"}
    schema_ok = all(r["status"] == "ok" and schema <= set(r) and np.isfinite(r["test_mse"]) for r in out)
    ph = {protocol_hash(ds) for ds in dsets}
    ok = repeat_ok and inj_ok and schema_ok and len(out) == 18
    summary = {f"{r['dataset']}/{r['seed']}/{r['model']}": round(r["test_mse"], 6) for r in out}
    return ok, dict(jobs=len(out), schema_valid=schema_ok, repeatable=repeat_ok, injected_failure_logged=inj_ok,
                    injected_error=injected[0].get("error"), protocol_hashes=sorted(ph), test_mse=summary)


TESTS = {k: v for k, v in globals().items() if k in REG}
ORDER = [t["id"] for t in REGISTRY["tests"] if t["wave"] == 0]


def _load_status(tid):
    path = os.path.join(OUT, "test_results.jsonl")
    st = None
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if r["test_id"] == tid:
                st = r["status"]
    return st


def run_one(tid):
    t0 = time.perf_counter()
    row = dict(test_id=tid, branch=REG[tid]["branch"], dependencies=REG[tid]["dependencies"],
               theorems=REG[tid]["theorems"], metric=REG[tid]["metric"], threshold=REG[tid]["pass_if"],
               git_sha=git_sha(), config_hash=config_hash(), r2sl_version=C.VERSION)
    if tid in SKIPPED:
        row.update(status="SKIPPED", reason=SKIPPED[tid])
    else:
        blocked = [d for d in REG[tid]["dependencies"] if d not in SKIPPED and _load_status(d) != "PASS"]
        if blocked:
            row.update(status="BLOCKED", reason=f"dependencies not PASS: {blocked}")
        else:
            try:
                ok, obs = TESTS[tid]()
                row.update(status="PASS" if ok else "FAIL", observed=obs)
            except Exception as e:  # logged, never filled in
                row.update(status="ERROR", error=repr(e)[:500], traceback=traceback.format_exc()[-2000:])
    row.update(runtime_s=round(time.perf_counter() - t0, 3), peak_rss_mb=round(rss_mb(), 1),
               finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--test")
    ap.add_argument("--tests", help="comma list, run in this order, each in its own subprocess")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if args.test:
        row = run_one(args.test)
        with open(os.path.join(OUT, "test_results.jsonl"), "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        print(json.dumps({k: row[k] for k in ("test_id", "status", "runtime_s")}), flush=True)
        return
    ids = ORDER if args.all else args.tests.split(",")
    for tid in ids:
        subprocess.run([sys.executable, "-m", "experiments.r2sl.wave0", "--test", tid], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()
