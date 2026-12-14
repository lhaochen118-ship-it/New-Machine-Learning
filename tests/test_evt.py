"""Unit tests for the round-3 evidence-tree module (evtrees)."""
import itertools

import numpy as np
import pytest
from scipy import integrate
from scipy.special import logsumexp
from scipy.stats import t as student_t
from sklearn.base import clone

from evtrees import EvidenceBoostClassifier, EvidenceBoostRegressor, EvidenceForestClassifier, EvidenceForestRegressor
from evtrees.binning import Binner
from evtrees.leafmodels import Dirichlet, NormalInvGamma, TaylorGaussian
from evtrees.tree import EvidenceTree


# ---------------------------------------------------------------- binning
def test_binner_monotone_and_nan():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3)); X[:, 2] = rng.integers(0, 4, 500)
    b = Binner(16).fit(X)
    Xb = b.transform(X)
    assert Xb.max() < 16 and b.n_bins_[2] == 4
    for j in range(3):
        o = np.argsort(X[:, j]); assert np.all(np.diff(Xb[o, j].astype(int)) >= 0)
    Xn = X.copy(); Xn[0, 0] = np.nan
    assert b.transform(Xn)[0, 0] == 0


# ---------------------------------------------------------------- evidence of the leaf models
@pytest.mark.parametrize("G,H,lam,beta", [(3.0, 5.0, 1.0, 1.0), (-2.0, 0.5, 2.0, 3.0), (0.0, 10.0, 0.5, 0.7)])
def test_taylor_evidence_matches_integral(G, H, lam, beta):
    f = lambda x: np.exp(-beta * (G * x + 0.5 * H * x * x)) * np.sqrt(lam / (2 * np.pi)) * np.exp(-0.5 * lam * x * x)
    Z, _ = integrate.quad(f, -50, 50)
    m = TaylorGaussian(lam, beta)
    assert np.isclose(m.score(np.array([G, H]), None), np.log(Z), atol=1e-8)
    mean, _ = integrate.quad(lambda x: x * f(x), -50, 50)
    assert np.isclose(m.value(np.array([G, H]), None)[0], mean / Z, atol=1e-8)


def test_dirichlet_evidence_is_polya_urn():
    m = Dirichlet(3, strength=2.0); a = m.root_ctx()
    seq = [0, 2, 2, 1, 0, 2]
    lp, cnt = 0.0, np.zeros(3)
    for k in seq:
        lp += np.log((a[k] + cnt[k]) / (a.sum() + cnt.sum())); cnt[k] += 1
    assert np.isclose(m.score(cnt, a), lp)


def test_nig_evidence_is_student_t_chain():
    m = NormalInvGamma(kappa0=1.5, a0=2.0, b0=0.7)
    ctx = (0.3, 1.5, 2.0, 0.7)
    y = np.array([0.1, -0.4, 1.2, 0.8, 0.05])
    lp = 0.0
    for i, yi in enumerate(y):
        A = np.array([i, y[:i].sum(), (y[:i] ** 2).sum()], float)
        n, kn, mun, an, bn = m._post(A, ctx)
        scale = np.sqrt(bn * (kn + 1) / (an * kn))
        lp += student_t.logpdf(yi, 2 * an, loc=mun, scale=scale)
    A = np.array([len(y), y.sum(), (y ** 2).sum()])
    assert np.isclose(m.score(A, ctx), lp)


# ---------------------------------------------------------------- tree mechanics
def _data(n=300, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d)); y = np.sin(4 * X[:, 0]) + (X[:, 1] > 0.5) + 0.2 * rng.normal(size=n)
    b = Binner(32).fit(X)
    S = np.column_stack([-(y - y.mean()), np.ones(n)])  # G = -residual, H = 1
    return X, b.transform(X), b.n_bins_, S


def test_stump_soft_routing_is_exact_cut_posterior():
    X, Xb, nb, S = _data()
    m = TaylorGaussian(1.0, 2.0)
    t = EvidenceTree(m, max_depth=1, min_leaf=10, keep_mass=1.0, max_support=10 ** 6, split_rule="always").fit(Xb, S, nb)
    j = t.feat[0]
    A = S.sum(0)
    sc, cuts = [], []
    for c in range(1, nb[j]):
        L = Xb[:, j] < c
        if L.sum() >= 10 and (~L).sum() >= 10:
            sc.append(m.score(S[L].sum(0), None) + m.score(S[~L].sum(0), None)); cuts.append(c)
    p = np.exp(np.array(sc) - logsumexp(sc))
    p_left = (Xb[:, j][:, None] < np.array(cuts)[None, :]) @ p
    Mem = t.memberships(Xb, "soft")
    assert np.allclose(Mem[:, t.left[0]], p_left, atol=1e-10)
    assert np.allclose(Mem.sum(1), 1.0)
    assert j == np.argmax([max(m.score(S[Xb[:, jj] < c].sum(0), None) + m.score(S[Xb[:, jj] >= c].sum(0), None)
                               for c in range(1, nb[jj]) if 10 <= (Xb[:, jj] < c).sum() <= len(S) - 10)
                           for jj in range(Xb.shape[1])])


def _prunings(t, v):
    """Brute force: list of (log prior, log evidence, set of leaves) over all prunings below v."""
    ps = t.split_alpha * (1.0 + t.depth[v]) ** (-t.split_beta)
    if t.left[v] < 0:
        return [(0.0, t.logev[v], (v,))]
    out = [(np.log1p(-ps), t.logev[v], (v,))]
    for (pl, el, ll), (pr, er, lr) in itertools.product(_prunings(t, t.left[v]), _prunings(t, t.right[v])):
        out.append((np.log(ps) + pl + pr, el + er, ll + lr))
    return out


def test_ctw_pruning_average_is_exact():
    X, Xb, nb, S = _data(n=200)
    t = EvidenceTree(TaylorGaussian(1.0, 1.0), max_depth=3, min_leaf=15, split_rule="always").fit(Xb, S, nb)
    prs = _prunings(t, 0)
    lw = np.array([a + b for a, b, _ in prs])
    assert np.isclose(t.logP[0], logsumexp(lw))
    w = np.exp(lw - logsumexp(lw))
    hard_leaf = t.memberships(Xb, "hard")
    pred = np.zeros(len(Xb))
    anc = {}
    for v in range(len(t.feat)):  # ancestors (incl. self) of every node
        for c in (t.left[v], t.right[v]):
            if c >= 0:
                anc[c] = anc.get(v, (v,)) + (c,)
    anc[0] = (0,)
    leaf_of = np.argmax(hard_leaf, 1)
    for wi, (_, _, leaves) in zip(w, prs):
        for i, lf in enumerate(leaf_of):
            stop = [u for u in leaves if u in anc[lf]][0]
            pred[i] += wi * t.value[stop, 0]
    assert np.allclose(t.predict(Xb, "prune")[:, 0], pred, atol=1e-10)


def test_soft_refit_is_newton_step():
    X, Xb, nb, S = _data()
    m = TaylorGaussian(0.7, 1.3)
    t = EvidenceTree(m, max_depth=3, min_leaf=20, split_rule="always").fit(Xb, S, nb)
    Mem = t.memberships(Xb, "soft")
    t.refit_leaves(Xb, S, "soft")
    for v in np.where(t.left < 0)[0]:
        G, H = Mem[:, v] @ S[:, 0], Mem[:, v] @ S[:, 1]
        assert np.isclose(t.value[v, 0], -1.3 * G / (1.3 * H + 0.7))


def test_hard_refit_is_identity_and_single_support_soft_equals_hard():
    X, Xb, nb, S = _data()
    t = EvidenceTree(TaylorGaussian(), max_depth=4, min_leaf=10, split_rule="always").fit(Xb, S, nb)
    before = t.predict(Xb, "hard").copy()
    t.refit_leaves(Xb, S, "hard")
    assert np.allclose(t.predict(Xb, "hard"), before)
    t1 = EvidenceTree(TaylorGaussian(), max_depth=4, min_leaf=10, split_rule="always", max_support=1).fit(Xb, S, nb)
    assert np.allclose(t1.predict(Xb, "soft"), t1.predict(Xb, "hard"))


# ---------------------------------------------------------------- estimators
def test_estimators_api_and_determinism():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(240, 5)); y = (X[:, 0] + X[:, 1] ** 2 > 1).astype(int); yr = X[:, 0] * 2 + X[:, 2]
    y3 = np.digitize(X[:, 0], [-0.5, 0.5])
    for est, yy in [(EvidenceBoostClassifier(max_rounds=40, random_state=0), y),
                    (EvidenceBoostClassifier(mode="prune", max_rounds=30, random_state=0), y3),
                    (EvidenceForestClassifier(n_estimators=10, random_state=0), y3)]:
        P = clone(est).fit(X, yy).predict_proba(X)
        assert P.shape == (len(X), len(np.unique(yy))) and np.allclose(P.sum(1), 1) and (P >= 0).all()
        assert np.allclose(P, clone(est).fit(X, yy).predict_proba(X))
    for est in [EvidenceBoostRegressor(max_rounds=40, random_state=0), EvidenceForestRegressor(n_estimators=10, random_state=0)]:
        p = clone(est).fit(X, yr).predict(X)
        assert p.shape == (len(X),) and np.corrcoef(p, yr)[0, 1] > 0.8


def test_nan_inputs_are_accepted():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 4)); y = X[:, 0] + rng.normal(size=200) * 0.1
    X[rng.random(X.shape) < 0.1] = np.nan
    p = EvidenceBoostRegressor(max_rounds=30, random_state=0).fit(X, y).predict(X)
    assert np.all(np.isfinite(p))


def test_smoothing_tau0_is_exact_and_widths():
    import lightgbm as lgb
    from evtrees.smooth import raw_to_output, robust_scale, soft_raw_lgbm
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 4)); X[:, 3] = rng.integers(0, 2, 400)
    y = (X[:, 0] + X[:, 3] > 0.5).astype(int)
    m = lgb.LGBMClassifier(n_estimators=30, verbose=-1).fit(X, y)
    s = robust_scale(X)
    assert s[3] == 0 and (s[:3] > 0).all()
    assert np.allclose(soft_raw_lgbm(m, X, 0 * s)[:, 0], m.predict(X, raw_score=True))
    P = raw_to_output(soft_raw_lgbm(m, X, 0.3 * s), "clf")
    assert np.allclose(P.sum(1), 1) and not np.allclose(P[:, 1], m.predict_proba(X)[:, 1])


def test_catboost_smoothing_tau0_is_exact():
    from catboost import CatBoostClassifier, CatBoostRegressor
    from evtrees.smooth import soft_raw_catboost
    rng = np.random.default_rng(4)
    X = rng.normal(size=(300, 4))
    m = CatBoostClassifier(iterations=30, depth=4, verbose=0, allow_writing_files=False).fit(X, (X[:, 0] * X[:, 1] > 0).astype(int))
    assert np.allclose(soft_raw_catboost(m, X, np.zeros(4))[:, 0], m.predict(X, prediction_type="RawFormulaVal"))
    r = CatBoostRegressor(iterations=30, depth=6, verbose=0, allow_writing_files=False).fit(X, X[:, 0] ** 2)
    assert np.allclose(soft_raw_catboost(r, X, np.zeros(4))[:, 0], r.predict(X))


def test_generic_smoothing_tau0_is_exact():
    import xgboost as xgb
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier
    from evtrees.smooth_generic import fit_offset, flatten, soft_predict
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 3))
    yc = (X[:, 0] + X[:, 1] ** 2 > 1).astype(int)
    z = np.zeros(3)
    dt = DecisionTreeClassifier(random_state=0).fit(X, yc)
    assert np.allclose(soft_predict(flatten(dt), X, z)[0], dt.predict_proba(X))
    rf = RandomForestRegressor(n_estimators=20, random_state=0).fit(X, X[:, 0] ** 2)
    assert np.allclose(soft_predict(flatten(rf), X, z)[0][:, 0], rf.predict(X))
    for m in (HistGradientBoostingClassifier(max_iter=30).fit(X, yc),
              xgb.XGBClassifier(n_estimators=30, max_depth=3).fit(X, yc)):
        F = flatten(m)
        assert fit_offset(F, m, X) < 1e-4
    # smoothing with a positive width changes the output but keeps probabilities valid
    p = soft_predict(flatten(dt), X, 0.3 * np.ones(3))[0]
    assert np.allclose(p.sum(1), 1) and not np.allclose(p, dt.predict_proba(X))
