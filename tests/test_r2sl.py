"""R2SL production modules reproduce the normative reference exactly, and the reference's own checks hold."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "docs", "r2sl", "spec_v1.0"))

from reference.r2sl_reference import R2SLRegressor as Ref  # noqa: E402
from r2sl import R2SLRegressor  # noqa: E402
from r2sl.certify import capped_loss, certify, scalar_gate  # noqa: E402
from r2sl.features import midrank, pair_decode  # noqa: E402
from itertools import combinations  # noqa: E402


@pytest.mark.parametrize("n,d", [(400, 1), (1000, 5), (2500, 12)])
@pytest.mark.parametrize("mode", ["strict", "explore"])
@pytest.mark.parametrize("variant", ["full", "single", "random", "no_select", "fixed_rff", "fixed_linear"])
def test_matches_reference(n, d, mode, variant):
    rng = np.random.default_rng(n + d)
    X = rng.uniform(-1, 1, (n, d))
    y = 2 * X[:, 0] + np.sin(3 * X[:, -1]) + 0.2 * rng.normal(size=n)
    Xt = rng.uniform(-1, 1, (300, d))
    r = Ref(seed=3, mode=mode, variant=variant).fit(X, y)
    p = R2SLRegressor(seed=3, mode=mode, variant=variant).fit(X, y)
    assert r.scores_ == p.scores_ and r.selected_ == p.selected_ and r.split_hash_ == p.split_hash_
    np.testing.assert_allclose(r.predict(Xt), p.predict(Xt), atol=1e-12, rtol=0)


def test_pairs_and_ranks():
    for d in (2, 3, 7, 20):
        assert [pair_decode(k, d) for k in range(d * (d - 1) // 2)] == list(combinations(range(d), 2))
    v = np.array([[0.0], [1.0], [1.0], [3.0]])
    assert midrank(v, np.sort(v, axis=0)).ravel().tolist() == [0.125, 0.5, 0.5, 0.875]


def test_gate_and_certificate():
    assert scalar_gate(0.4, 0.8) == 0.5 and scalar_gate(1.0, 0) == 0
    assert capped_loss([1e308], [-1e308])[0] == 16.0
    n = 4000
    y, base = np.zeros(n), np.full(n, 4.0)
    assert certify(y, base, [(("00", 1.0), y)])[0] == ("00", 1.0)
    assert certify(y, y, [(("00", 1.0), base)])[0] is None
    with pytest.raises(ValueError):
        certify(y, base, [(("00", 1.0), y), (("00", 1.0), y)])


def test_no_fit_after_C():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (600, 4))
    m = R2SLRegressor(seed=0, mode="explore").fit(X, X[:, 0] + 0.3 * np.sin(4 * X[:, 1]))
    assert m.trace_[-2:] == ["read_C", "select"]
