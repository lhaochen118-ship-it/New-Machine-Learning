"""Wave-1 datasets: every tabular dataset reachable from the experiment environment.

OpenML, UCI and PMLB were not reachable (proxy refused the hosts).  We use the
scikit-learn bundled datasets, the seaborn example datasets (CSV copies in
data/seaborn/, fetched by experiments/fetch_seaborn_data.py from github.com/mwaskom/seaborn-data) and three synthetic problems.
Preprocessing is identical for every method: categoricals one-hot, missing numeric
values imputed by the median of the full column (the target is never used), rows with a
missing target dropped.  Large datasets are subsampled with a seed-dependent sample.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

from datasets import DATASETS as BASE, mixed_smoothness

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "seaborn")


def _frame(name):
    return pd.read_csv(os.path.join(DATA, name + ".csv"))


def _design(df, num, cat):
    X = df[num].astype(float)
    X = X.fillna(X.median())
    if cat:
        X = pd.concat([X, pd.get_dummies(df[cat].astype(str), drop_first=True).astype(float)], axis=1)
    return X.to_numpy(float)


def _sub(X, y, n, seed):
    if len(y) <= n:
        return X, y
    idx = np.random.default_rng(30_000 + seed).choice(len(y), n, replace=False)
    return X[idx], y[idx]


def titanic(seed):
    df = _frame("titanic")
    return _design(df, ["pclass", "age", "sibsp", "parch", "fare"], ["sex", "embarked"]), df["survived"].to_numpy()


def penguins(seed):
    df = _frame("penguins").dropna(subset=["species"])
    num = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    df = df.dropna(subset=num)
    return _design(df, num, ["island", "sex"]), df["species"].to_numpy()


def mpg(seed):
    df = _frame("mpg")
    num = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    return _design(df, num, ["origin"]), df["mpg"].to_numpy(float)


def diamonds(seed):
    df = _frame("diamonds")
    X = _design(df, ["carat", "depth", "table", "x", "y", "z"], ["cut", "color", "clarity"])
    return _sub(X, np.log(df["price"].to_numpy(float)), 3000, seed)


def tips(seed):
    df = _frame("tips")
    return _design(df, ["total_bill", "size"], ["sex", "smoker", "day", "time"]), df["tip"].to_numpy(float)


def healthexp(seed):
    df = _frame("healthexp")
    return _design(df, ["Year", "Spending_USD"], ["Country"]), df["Life_Expectancy"].to_numpy(float)


def taxis(seed):
    df = _frame("taxis").dropna(subset=["fare"])
    t0 = pd.to_datetime(df["pickup"])
    df = df.assign(hour=t0.dt.hour + t0.dt.minute / 60, dow=t0.dt.dayofweek,
                   minutes=(pd.to_datetime(df["dropoff"]) - t0).dt.total_seconds() / 60)
    X = _design(df, ["passengers", "distance", "hour", "dow", "minutes"], ["color", "pickup_borough", "dropoff_borough"])
    return _sub(X, df["fare"].to_numpy(float), 2000, seed)


def mixed_clf(seed, n=600):
    """Binary version of mixed_smoothness (label = 1[f + logistic noise > median f]).
    Synthetic, designed for the CSAK hypothesis; reported separately from real data."""
    X, y = mixed_smoothness(seed, n)
    rng = np.random.default_rng(40_000 + seed)
    z = y + rng.logistic(scale=0.5, size=n)
    return X, (z > np.median(z)).astype(int)


DATASETS = {
    "breast_cancer": BASE["breast_cancer"], "wine": BASE["wine"], "digits": BASE["digits"],
    "titanic": ("clf", titanic), "penguins": ("clf", penguins), "mixed_clf": ("clf", mixed_clf),
    "diabetes": BASE["diabetes"], "mpg": ("reg", mpg), "diamonds": ("reg", diamonds),
    "tips": ("reg", tips), "healthexp": ("reg", healthexp), "taxis": ("reg", taxis),
    "friedman1": BASE["friedman1"], "mixed_smoothness": BASE["mixed_smoothness"],
}
SYNTHETIC = {"mixed_clf", "friedman1", "mixed_smoothness"}
