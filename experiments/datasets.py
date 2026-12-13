"""Dataset loaders for the smoke tests.

Every loader returns ``(X, y, task)`` with ``X`` a float array (categorical
columns one-hot encoded, rows with missing values dropped), ``y`` a float
vector (regression) or an integer label vector (classification), and
``task`` in ``{"regression", "classification"}``.

All data is either synthetic or read from files bundled with public Python
packages, so no network access is needed at run time:

* scikit-learn: diabetes, breast_cancer, wine, digits
* ISLP (data of "An Introduction to Statistical Learning"): Auto, Carseats,
  College, Credit, Hitters, Wage, Bikeshare, OJ
* river: phishing, segment (UCI image segmentation), banana

``ISLP`` and ``river`` are optional; a dataset whose package is missing is
reported as unavailable by :func:`available`.
"""
from __future__ import annotations

import importlib.util
import os
import zipfile

import numpy as np

MAX_ROWS = 2000  # larger tables are subsampled once, with a fixed seed


def _pkg_dir(name):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise ImportError(f"package {name!r} is not installed")
    return os.path.dirname(spec.origin)


def _encode(df, target, drop=()):
    import pandas as pd

    df = df.drop(columns=list(drop)).dropna()
    y = df[target]
    X = pd.get_dummies(df.drop(columns=[target]), drop_first=False, dtype=float)
    return X.to_numpy(dtype=float), y


def _cap(X, y, max_rows=MAX_ROWS):
    if X.shape[0] > max_rows:
        idx = np.random.default_rng(12345).permutation(X.shape[0])[:max_rows]
        X, y = X[idx], y[idx]
    return X, y


def _labels(y):
    _, inv = np.unique(np.asarray(y), return_inverse=True)
    return inv.astype(int)


# ----------------------------------------------------------------- synthetic
def friedman1():
    from sklearn.datasets import make_friedman1

    X, y = make_friedman1(n_samples=1500, n_features=10, noise=1.0, random_state=0)
    return X, y, "regression"


def friedman2():
    from sklearn.datasets import make_friedman2

    X, y = make_friedman2(n_samples=1500, noise=0.0, random_state=0)
    rng = np.random.default_rng(0)
    y = y + rng.normal(scale=0.3 * y.std(), size=y.shape)
    return X, y, "regression"


def friedman3():
    from sklearn.datasets import make_friedman3

    X, y = make_friedman3(n_samples=1500, noise=0.0, random_state=0)
    rng = np.random.default_rng(0)
    y = y + rng.normal(scale=0.3 * y.std(), size=y.shape)
    return X, y, "regression"


def steps():
    """Piecewise-constant target (tree-like): 3 relevant of 8 features."""
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(1500, 8))
    f = (
        2.0 * (X[:, 0] > 0.7)
        - 1.5 * (X[:, 1] < 0.2)
        + 3.0 * (X[:, 0] > 0.7) * (X[:, 2] > 0.5)
        + 1.0 * (X[:, 2] > 0.85)
    )
    y = f + rng.normal(scale=0.5, size=f.shape)
    return X, y, "regression"


def checkerboard():
    """4x4 checkerboard on 2 features, 6 irrelevant features, 5% label noise."""
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(1500, 8))
    y = ((np.floor(4 * X[:, 0]) + np.floor(4 * X[:, 1])) % 2).astype(int)
    flip = rng.uniform(size=y.shape) < 0.05
    y = np.where(flip, 1 - y, y)
    return X, y, "classification"


# -------------------------------------------------------------- scikit-learn
def diabetes():
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True)
    return X, y.astype(float), "regression"


def breast_cancer():
    from sklearn.datasets import load_breast_cancer

    X, y = load_breast_cancer(return_X_y=True)
    return X, y.astype(int), "classification"


def wine():
    from sklearn.datasets import load_wine

    X, y = load_wine(return_X_y=True)
    return X, y.astype(int), "classification"


def digits():
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    return X.astype(float), y.astype(int), "classification"


# ---------------------------------------------------------------------- ISLP
def _islp(name):
    import pandas as pd

    return pd.read_csv(os.path.join(_pkg_dir("ISLP"), "data", f"{name}.csv"))


def auto_mpg():
    df = _islp("Auto")
    df["origin"] = df["origin"].astype(str)
    X, y = _encode(df, "mpg", drop=["name"])
    return X, y.to_numpy(float), "regression"


def carseats():
    X, y = _encode(_islp("Carseats"), "Sales")
    return X, y.to_numpy(float), "regression"


def college():
    X, y = _encode(_islp("College"), "Outstate")
    return X, y.to_numpy(float), "regression"


def credit():
    X, y = _encode(_islp("Credit"), "Balance", drop=["ID"])
    return X, y.to_numpy(float), "regression"


def hitters():
    X, y = _encode(_islp("Hitters"), "Salary")
    return X, np.log(y.to_numpy(float)), "regression"


def wage():
    X, y = _encode(_islp("Wage"), "wage", drop=["logwage", "region"])
    X, y = _cap(X, y.to_numpy(float))
    return X, y, "regression"


def bikeshare():
    df = _islp("Bikeshare")
    for col in ("mnth", "weathersit"):
        df[col] = df[col].astype(str)
    X, y = _encode(df, "bikers", drop=["casual", "registered", "day"])
    X, y = _cap(X, np.log1p(y.to_numpy(float)))
    return X, y, "regression"


def orange_juice():
    df = _islp("OJ")
    X, y = _encode(df, "Purchase")
    return X, _labels(y), "classification"


# --------------------------------------------------------------------- river
def phishing():
    import pandas as pd

    df = pd.read_csv(os.path.join(_pkg_dir("river"), "datasets", "phishing.csv.gz"))
    y = df.pop("is_phishing")
    return df.to_numpy(float), _labels(y), "classification"


def segment():
    import pandas as pd

    path = os.path.join(_pkg_dir("river"), "datasets", "segment.csv.zip")
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open("segment.csv.zip"))
    y = df.pop("category")
    X, y = _cap(df.to_numpy(float), _labels(y))
    return X, y, "classification"


def banana():
    path = os.path.join(_pkg_dir("river"), "datasets", "banana.zip")
    rows, labels = [], []
    with zipfile.ZipFile(path) as z:
        for line in z.open("banana.all.txt").read().decode().splitlines():
            parts = line.split()
            if len(parts) != 3:
                continue
            labels.append(int(parts[0]))
            rows.append([float(p.split(":")[1]) for p in parts[1:]])
    X, y = _cap(np.array(rows), _labels(labels))
    return X, y, "classification"


LOADERS = {
    # regression
    "friedman1": friedman1,
    "friedman2": friedman2,
    "friedman3": friedman3,
    "steps": steps,
    "diabetes": diabetes,
    "auto_mpg": auto_mpg,
    "carseats": carseats,
    "college": college,
    "credit": credit,
    "hitters": hitters,
    "wage": wage,
    "bikeshare": bikeshare,
    # classification
    "checkerboard": checkerboard,
    "breast_cancer": breast_cancer,
    "wine": wine,
    "digits": digits,
    "orange_juice": orange_juice,
    "phishing": phishing,
    "segment": segment,
    "banana": banana,
}


def load(name):
    return LOADERS[name]()


def available():
    """Names of the datasets that can be loaded in this environment."""
    names = []
    for name, fn in LOADERS.items():
        try:
            fn()
        except Exception as exc:  # pragma: no cover - environment dependent
            print(f"[datasets] {name} unavailable: {type(exc).__name__}: {exc}")
        else:
            names.append(name)
    return names


if __name__ == "__main__":
    for name in available():
        X, y, task = load(name)
        extra = f"classes={np.unique(y).size}" if task == "classification" else f"std(y)={y.std():.3g}"
        print(f"{name:14s} {task:14s} n={X.shape[0]:5d} d={X.shape[1]:3d} {extra}")
