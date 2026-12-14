"""Do CSAK's closed-form total Sobol indices recover the true ones?

Ground truth: Jansen pick-freeze estimates on the noise-free generating function
(2e6 samples) with independent inputs, which is exactly the setting in which the
Hoeffding decomposition w.r.t. the product of marginals is the classical one.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from csak import CSAKRegressor
from datasets import DATASETS


def f_friedman(Z):
    return (10 * np.sin(np.pi * Z[:, 0] * Z[:, 1]) + 20 * (Z[:, 2] - 0.5) ** 2
            + 10 * Z[:, 3] + 5 * Z[:, 4])


def f_mixed(Z):  # on latent quantiles, see datasets.mixed_smoothness
    return (1.5 * (Z[:, 0] > 0.5) + 2.0 * np.sin(2 * np.pi * Z[:, 1])
            + 3.0 * Z[:, 2] * (Z[:, 3] > 0.7) + 1.0 * Z[:, 4])


def true_total(f, d, N=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    A, B = rng.random((N, d)), rng.random((N, d))
    fA = f(A); V = fA.var(); T = []
    for j in range(d):
        AB = A.copy(); AB[:, j] = B[:, j]
        T.append(0.5 * np.mean((fA - f(AB)) ** 2) / V)
    return np.array(T)


rows = []
for name, f, d in [("friedman1", f_friedman, 10), ("mixed_smoothness", f_mixed, 8)]:
    truth = true_total(f, d)
    rows.append({"dataset": name, "source": "truth", **{f"T{j+1}": t for j, t in enumerate(truth)}})
    for seed in range(5):
        X, y = DATASETS[name][1](seed)
        X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.3, random_state=seed)
        T = CSAKRegressor(max_iter=150, random_state=seed).fit(X_tr, y_tr).sobol_indices()["total"]
        rows.append({"dataset": name, "source": f"CSAK seed {seed}",
                     **{f"T{j+1}": t for j, t in enumerate(T)},
                     "max_abs_err": np.max(np.abs(T - truth))})
df = pd.DataFrame(rows)
out = os.path.join(os.path.dirname(__file__), "..", "results", "sobol_recovery.csv")
df.to_csv(out, index=False)
print(df.round(3).to_string())
