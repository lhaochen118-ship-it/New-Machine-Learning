"""Round 10 variants (graft/variants.py)."""
import numpy as np

from graft.model import GRAFTModel
from graft.variants import GRAFTX, GRIDS, NystromSmoother, laplace_correction, raw_base
from graft.core import ResidualSmoother


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    f = np.sin(2 * X[:, 0]) + (X[:, 1] > 0)
    return X, f + 0.3 * rng.normal(size=n), (f + rng.logistic(size=n) > 0.7).astype(int), rng.normal(size=(100, 4))


def test_default_is_graft():
    X, y, yc, Xt = _data()
    for task, yy in [("reg", y), ("clf", yc)]:
        a = GRAFTModel(task=task, seed=0, cfg=GRIDS["catboost"][0]).fit(X, yy)
        b = GRAFTX(task=task, seed=0, cfg=GRIDS["catboost"][0]).fit(X, yy)
        assert np.max(np.abs(a.margin(Xt) - b.margin(Xt))) < 1e-10


def test_nystrom_full_rank_is_exact():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(60, 60))
    K = A @ A.T / 60
    w, V = np.linalg.eigh(K)
    Q = V * np.sqrt(np.clip(w, 0, None))
    z, dv = rng.normal(size=60), rng.uniform(0.5, 2, 60)
    e = ResidualSmoother(K, 0.7, dv).fit(z)
    n = NystromSmoother(Q, 0.7, dv).fit(z)
    assert np.allclose(e.a, n.a) and np.allclose(e.diag_inv, n.diag_inv) and abs(e.gamma - n.gamma) < 1e-8


def test_laplace_mode_is_stationary():
    rng = np.random.default_rng(2)
    U = rng.uniform(size=(80, 2))
    K = np.exp(-3 * np.abs(U[:, None, 0] - U[None, :, 0])) + 1e-8 * np.eye(80)
    b = rng.normal(size=80)
    y = (rng.uniform(size=80) < 0.5).astype(float)
    f, a, zs, ds = laplace_correction(K, b, y)
    p = 1 / (1 + np.exp(-(b + f)))
    assert np.max(np.abs(f - K @ (y - p))) < 1e-6  # stationarity of the log posterior: f = K (y - p)
    assert np.allclose(a, y - p)


def test_variants_run_and_gamma_zero_gives_base():
    X, y, yc, Xt = _data()
    for kw in [dict(residuals="ref", m_fit=200, approx="auto", nystrom_m=100, nystrom_threshold=-1), dict(backfit=1),
               dict(base="lightgbm", cfg=GRIDS["lightgbm"][0]), dict(base="xgboost", cfg=GRIDS["xgboost"][0]),
               dict(mode="stack"), dict(kernel="rbf")]:
        kw = {"cfg": GRIDS["catboost"][0], **kw}
        m = GRAFTX(task="reg", seed=0, **kw).fit(X, y)
        assert np.all(np.isfinite(m.predict(Xt)))
        if m.gamma_ == 0.0 and m.mode == "graft":
            assert np.allclose(m.margin(Xt), raw_base(m.base, m.model_, Xt))
    m = GRAFTX(task="clf", seed=0, cfg=GRIDS["catboost"][0], laplace=True).fit(X, yc)
    assert m.predict_proba(Xt).shape == (100, 2)


def test_xgb_raw_base_uses_early_stopped_trees():
    import xgboost as xgb
    from graft.variants import fit_base, raw_base
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 4)); y = X[:, 0] + rng.normal(size=1500)
    m = fit_base("xgboost", "reg", 0, dict(learning_rate=0.3, max_depth=6), X[:1200], y[:1200], X[1200:], y[1200:])
    assert m.get_booster().num_boosted_rounds() > m.best_iteration + 1
    assert np.allclose(raw_base("xgboost", m, X[:50]), m.predict(X[:50]), atol=1e-5)
    yc = (y > 0).astype(int)
    mc = fit_base("xgboost", "clf", 0, dict(learning_rate=0.3, max_depth=6), X[:1200], yc[:1200], X[1200:], yc[1200:])
    p = 1 / (1 + np.exp(-raw_base("xgboost", mc, X[:50])))
    assert np.allclose(p, mc.predict_proba(X[:50])[:, 1], atol=1e-5)
