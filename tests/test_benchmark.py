"""Checks for the benchmark package that need no dataset files."""
import numpy as np
import pandas as pd

from benchmark import protocol as P
from benchmark.evaluate import compare
from benchmark.registry import all_registered


def test_ten_baselines_with_equal_budget():
    from benchmark.baselines import BASELINES
    reg = all_registered()
    assert len(BASELINES) == 10
    assert all(len(reg[b].grid) == P.GRID_SIZE for b in BASELINES)


def test_split_is_deterministic_and_disjoint():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 3))
    X[:, 0] = np.arange(1000)
    y = (rng.random(1000) > 0.5).astype(int)
    a = P.split("clf", X, y, 3)
    b = P.split("clf", X, y, 3)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))
    ids = [set(a[i][:, 0]) for i in (0, 2, 4)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def _runs(algo, scores):
    rows = []
    for ds, vals in scores.items():
        task = P.DATASETS[ds][0]
        for s, v in enumerate(vals):
            rows.append({"benchmark_version": P.BENCHMARK_VERSION, "dataset": ds, "algorithm": algo, "seed": s,
                         "status": "ok", f"test_{P.MAIN[task]}": v, "best_cfg": {"a": 1}, "train_time_s": 1.0,
                         "predict_time_s": 0.1, "tuning_time_s": 8.0})
    return pd.DataFrame(rows)


def test_compare_counts_wins():
    base = pd.concat([_runs("B1", {"pol": [0.90, 0.92], "cpu_act": [0.94, 0.96]}),
                      _runs("B2", {"pol": [0.80, 0.82], "cpu_act": [0.99, 0.99]})])
    new = _runs("New", {"pol": [0.95, 0.95], "cpu_act": [0.96, 0.96]})
    res = compare(new, base, "New")
    D = res["per_dataset"].set_index("Dataset")
    assert D.loc["pol", "Rank among 11"] == 1 and bool(D.loc["pol", "Beats best baseline"])
    assert D.loc["cpu_act", "Best baseline"] == "B2" and D.loc["cpu_act", "Rank among 11"] == 2
    V = res["vs_baseline"].set_index("Baseline")
    assert V.loc["B1", "Wins"] == 2 and V.loc["B2", "Wins"] == 1


def test_new_plugins_have_8_configs_and_wos_rho1_is_l2():
    from benchmark.plugins import ega_plugin, mcx_plugin, wos_plugin
    for a in (ega_plugin.EGA, mcx_plugin.MCX, wos_plugin.WOS):
        a.check()
        assert len(a.grid) == 8
    assert wos_plugin.selfcheck()


def test_ega_with_k0_is_catboost_and_mcx_finds_monotone_sign():
    import numpy as np
    from benchmark.baselines import _ESBoost
    from benchmark.plugins.ega_plugin import EGAModel
    from benchmark.plugins.mcx_plugin import MCXModel
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 4))
    y = 2 * X[:, 0] - np.tanh(3 * X[:, 1]) + 0.5 * X[:, 2] * X[:, 3] + 0.1 * rng.normal(size=1200)
    cfg = dict(learning_rate=0.1, depth=4, l2_leaf_reg=3)
    a = _ESBoost("catboost", "reg", 0, cfg).fit(X, y).predict(X)
    b = EGAModel("reg", 0, cfg, k=0).fit(X, y).predict(X)
    assert np.max(np.abs(a - b)) == 0.0
    m = MCXModel("reg", 0, cfg).fit(X, y)
    assert m.candidates_[0] == 1 and m.candidates_[1] == -1
