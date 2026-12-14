"""Stage 1: check the 14 datasets (no change to the data). Writes benchmark/results/dataset_audit.csv.

    python -m benchmark.audit
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import protocol as P

OUT = os.path.join(os.path.dirname(__file__), "results", "dataset_audit.csv")


def audit_one(name):
    task, sub, _ = P.DATASETS[name]
    d = pd.read_csv(P.path_of(name))
    Xdf, ydf = d.iloc[:, :-1], d.iloc[:, -1]
    _, X, y, _ = P.load(name)
    tr = P.split(task, X, y, 0)
    X_tr, X_te = tr[0], tr[4]
    train_rows = set(map(bytes, np.ascontiguousarray(X_tr).view(np.uint8).reshape(len(X_tr), -1)))
    te_dup = np.mean([bytes(r) in train_rows for r in np.ascontiguousarray(X_te).view(np.uint8).reshape(len(X_te), -1)])
    row = {
        "dataset": name, "task": "Classification" if task == "clf" else "Regression", "source_folder": sub,
        "n_rows": len(d), "n_features": Xdf.shape[1], "target_column": d.columns[-1],
        "missing_values": int(d.isna().sum().sum()),
        "non_numeric_features": sum(not pd.api.types.is_numeric_dtype(Xdf[c]) for c in Xdf),
        "categorical_features": 0,
        "discrete_features_<=10_values": int(sum(Xdf[c].nunique() <= 10 for c in Xdf)),
        "duplicate_rows": int(d.duplicated().sum()), "duplicate_feature_rows": int(Xdf.duplicated().sum()),
        "n_train": len(tr[1]), "n_val": len(tr[3]), "n_test": len(tr[5]),
        "test_rows_with_identical_train_X_(seed0)": round(float(te_dup), 4),
        "main_metric": P.METRIC_LABEL[P.MAIN[task]],
        "secondary_metrics": ", ".join(P.METRIC_LABEL[m] for m in P.METRICS[task] if m != P.MAIN[task]),
        "sha256": P.DATASETS[name][2],
    }
    if task == "clf":
        vc = ydf.value_counts(normalize=True).sort_index()
        row["label_distribution"] = ", ".join(f"{k}: {v:.1%}" for k, v in vc.items())
    else:
        row["label_distribution"] = (f"mean {ydf.mean():.4g}, sd {ydf.std():.4g}, min {ydf.min():.4g}, "
                                     f"max {ydf.max():.4g}, skew {ydf.skew():.2f}")
    return row


def main():
    P.verify_data()
    df = pd.DataFrame([audit_one(n) for n in P.DATASETS])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.drop(columns=["sha256"]).to_string())


if __name__ == "__main__":
    main()
