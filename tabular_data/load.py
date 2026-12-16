"""Load the datasets stored under ``tabular_data/``.

    from tabular_data.load import load, list_datasets
    X, y, task = load("credit_g")            # BeyondArena: by name
    X, y, task = load("clf_cat/electricity")  # Grinsztajn categorical: folder/name

``task`` is the BeyondArena task metadata (target, problem_type, time_on, group_on, ...);
for the Grinsztajn files it only holds the target (the last column, as in the original benchmark).
``load_splits(name)`` returns BeyondArena's official train/test index splits.
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))


def list_datasets(group=None):
    cat = json.load(open(os.path.join(ROOT, "catalog.json")))
    out = [r for r in cat if group is None or r["group"] == group]
    if group in (None, "categorical"):
        for f in sorted(glob.glob(os.path.join(ROOT, "categorical", "*", "*.csv.gz"))):
            sub = os.path.basename(os.path.dirname(f))
            out.append({"group": "categorical", "name": f"{sub}/{os.path.basename(f)[:-7]}"})
    return out


def _dir(name):
    hits = glob.glob(os.path.join(ROOT, "*", name))
    if len(hits) != 1:
        raise KeyError(f"dataset {name!r} not found (matches: {hits})")
    return hits[0]


def load(name, return_frame=False):
    if "/" in name:  # Grinsztajn categorical CSV
        df = pd.read_csv(os.path.join(ROOT, "categorical", name + ".csv.gz"))
        task = {"target_column_name": df.columns[-1]}
    else:
        d = _dir(name)
        parts = sorted(glob.glob(os.path.join(d, "dataset*.parquet")))  # large files are split into parts
        df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        task = json.load(open(os.path.join(d, "task_metadata.predictive-ml-task-mold-v1.json")))
    if return_frame:
        return df, task
    t = task["target_column_name"]
    return df.drop(columns=[t]), df[t], task


def load_splits(name):
    d = _dir(name)
    return json.load(open(os.path.join(d, "experiment_metadata.predictive-ml-splits-mold-v1.json")))
