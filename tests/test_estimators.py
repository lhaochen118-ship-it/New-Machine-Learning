"""Tests of the scikit-learn style estimators."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_friedman1
from sklearn.model_selection import cross_val_score

from cck import CCKClassifier, CCKRegressor


@pytest.fixture(scope="module")
def friedman():
    X, y = make_friedman1(n_samples=500, n_features=8, noise=0.5, random_state=0)
    return X[:300], y[:300], X[300:], y[300:]


def test_regressor_beats_the_mean_predictor_clearly(friedman):
    Xtr, ytr, Xte, yte = friedman
    model = CCKRegressor().fit(Xtr, ytr)
    assert model.score(Xte, yte) > 0.85
    assert model.predict(Xte).shape == yte.shape
    assert model.feature_importances_.shape == (8,)
    assert model.feature_importances_[5:].sum() < 0.1  # features 6-8 are pure noise


@pytest.mark.parametrize("metric", ["uniform", "feature", "cut", "auto"])
def test_all_metric_families_run(friedman, metric):
    Xtr, ytr, Xte, yte = friedman
    model = CCKRegressor(metric=metric).fit(Xtr[:150], ytr[:150])
    assert np.isfinite(model.predict(Xte)).all()
    assert model.metric_ in ("uniform", "feature", "cut")


def test_predictions_invariant_to_monotone_feature_transforms(friedman):
    Xtr, ytr, Xte, _ = friedman
    f = lambda X: np.column_stack([np.exp(3 * X[:, 0]), X[:, 1] ** 3, -1.0 / (X[:, 2] + 1.0)] + [X[:, j] for j in range(3, 8)])
    p1 = CCKRegressor().fit(Xtr, ytr).predict(Xte)
    p2 = CCKRegressor().fit(f(Xtr), ytr).predict(f(Xte))
    np.testing.assert_allclose(p1, p2, rtol=1e-8, atol=1e-8)


def test_predictions_invariant_to_decreasing_feature_transforms(friedman):
    # A strictly decreasing transform mirrors the rank axis (z -> B - z), which
    # permutes the cuts of that feature and leaves every cut distance unchanged.
    Xtr, ytr, Xte, _ = friedman
    f = lambda X: np.column_stack([-X[:, 0], np.exp(-2 * X[:, 1]), 1.0 / (X[:, 2] + 1.0)] + [X[:, j] for j in range(3, 8)])
    for metric in ("cut", "feature"):
        p1 = CCKRegressor(metric=metric).fit(Xtr, ytr).predict(Xte)
        p2 = CCKRegressor(metric=metric).fit(f(Xtr), ytr).predict(f(Xte))
        np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


def test_predictions_equivariant_to_affine_target_transforms(friedman):
    Xtr, ytr, Xte, _ = friedman
    p1 = CCKRegressor().fit(Xtr, ytr).predict(Xte)
    p2 = CCKRegressor().fit(Xtr, -2.5 * ytr + 40.0).predict(Xte)
    np.testing.assert_allclose(p2, -2.5 * p1 + 40.0, rtol=1e-6, atol=1e-6)


def test_fit_is_deterministic(friedman):
    Xtr, ytr, Xte, _ = friedman
    p1 = CCKRegressor(random_state=3).fit(Xtr, ytr).predict(Xte)
    p2 = CCKRegressor(random_state=3).fit(Xtr, ytr).predict(Xte)
    np.testing.assert_array_equal(p1, p2)


def test_multi_output_regression(friedman):
    Xtr, ytr, Xte, _ = friedman
    Y = np.column_stack([ytr, np.sin(ytr)])
    pred = CCKRegressor().fit(Xtr, Y).predict(Xte)
    assert pred.shape == (Xte.shape[0], 2)


def test_constant_feature_and_duplicate_rows_are_handled(friedman):
    Xtr, ytr, Xte, _ = friedman
    Xc = np.column_stack([Xtr, np.ones(Xtr.shape[0])])
    Xc = np.vstack([Xc, Xc[:20]])
    yc = np.concatenate([ytr, ytr[:20] + 0.1])
    model = CCKRegressor().fit(Xc, yc)
    assert np.isfinite(model.predict(np.column_stack([Xte, np.ones(Xte.shape[0])]))).all()
    assert model.feature_importances_[-1] == 0.0


def test_constant_target_predicts_the_constant():
    X = np.random.default_rng(0).normal(size=(40, 3))
    model = CCKRegressor().fit(X, np.full(40, 2.0))
    np.testing.assert_allclose(model.predict(X[:5] + 0.1), 2.0, atol=1e-8)


def test_classifier_binary_and_multiclass():
    for n_classes in (2, 4):
        X, y = make_classification(n_samples=400, n_features=10, n_informative=5, n_classes=n_classes, random_state=0)
        labels = np.array(["a", "b", "c", "d"])[y]
        model = CCKClassifier().fit(X[:300], labels[:300])
        proba = model.predict_proba(X[300:])
        assert proba.shape == (100, n_classes)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        assert proba.min() >= 0.0
        assert set(model.predict(X[300:])) <= set(model.classes_)
        assert model.score(X[300:], labels[300:]) > 1.0 / n_classes + 0.2


def test_classifier_solves_noisy_xor_with_irrelevant_features():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(900, 6))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    model = CCKClassifier().fit(X[:600], y[:600])
    assert model.score(X[600:], y[600:]) > 0.9
    assert model.feature_importances_[:2].sum() > 0.9


def test_sklearn_plumbing(friedman):
    Xtr, ytr, _, _ = friedman
    model = CCKRegressor(n_bins=4, n_neighbors=8)
    twin = clone(model)
    assert twin.get_params() == model.get_params()
    scores = cross_val_score(model, Xtr[:150], ytr[:150], cv=3)
    assert scores.shape == (3,)
    with pytest.raises(ValueError):
        CCKRegressor(metric="nope").fit(Xtr, ytr)
    with pytest.raises(ValueError):
        CCKRegressor().fit(Xtr, ytr).predict(Xtr[:, :3])


def test_subsampling_paths(friedman):
    Xtr, ytr, Xte, yte = friedman
    model = CCKRegressor(max_points=200, calibration_points=100).fit(Xtr, ytr)
    assert model.U_train_.shape[0] == 200
    assert model.score(Xte, yte) > 0.6
