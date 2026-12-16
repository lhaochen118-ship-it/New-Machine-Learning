"""Reference table, multiclass evaluation and the job chunks (2026-12-16)."""
import numpy as np

from benchmark import jobs, protocol as P, reference
from benchmark.registry import get


def test_new_baselines_registered():
    for name in ("HistGB", "Dummy"):
        a = get(name)
        assert len(a.grid) == 8 and set(a.tasks) == {"clf", "reg"}


def test_multiclass_metrics():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.argmax(X[:, :3] + 0.3 * rng.normal(size=(300, 3)), 1)
    m = LogisticRegression(max_iter=500).fit(X, y)
    out = P.evaluate("clf", m, X, y)
    assert 0.7 < out["accuracy"] <= 1 and 0.8 < out["roc_auc"] <= 1 and np.isfinite(out["log_loss"])


def test_chunks_unique_outputs_and_known_algorithms():
    C = jobs._chunks()
    outs = [c[6] for c in C if c[0] != "ref-r11-catboost"]
    assert len(outs) == len(set(outs))
    for c in C:
        for a in c[3]:
            get(a)


def test_sheet_names_unique():
    used = set()
    names = [reference._sheet_name(d, used) for d in ["ba:credit_g", "gc:clf_cat/credit_g", "credit_g", "x" * 40]]
    assert len(set(n.lower() for n in names)) == 4 and all(len(n) <= 31 for n in names)
