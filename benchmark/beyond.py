"""Round 11 fresh datasets (docs/round11_plan.md): the BeyondArena and Grinsztajn-categorical sets that Long uploaded
to tabular_data/ on main (55 core datasets after the audit). Dataset names are prefixed:

    ba:<name>        BeyondArena (official train/test split: repeat = seed, fold 0)
    gc:<dir>/<name>  Grinsztajn categorical CSV (benchmark v1.0 random split)

Preprocessing is label-free and identical for every model: the group_on column is dropped, datetimes become days,
categorical/string columns become frequency-ordered integer codes (missing = -1), numeric missing values become the
column median plus a missing indicator (at most 50 indicators), constant columns are dropped. Splits: official repeat = seed, fold 0 (or repeat 0, fold = seed when only one repeat exists); validation =
20% of the training fold (latest rows when time_on is set, whole groups when group_on is set, stratified otherwise);
then the usual caps (train 5000, validation 2500, test 5000), keeping the latest training rows for time_on data.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# tabular_data/ lives on the main branch. Set BEYOND_DATA, or check main out next to this repo (docs/RUNBOOK.md).
TAB = os.environ.get("BEYOND_DATA") or next(
    (p for p in (os.path.join(_ROOT, "tabular_data"), os.path.join(_ROOT, "..", "nml-main", "tabular_data"),
                 "/home/claude/nml-main/tabular_data") if os.path.isdir(p)), os.path.join(_ROOT, "tabular_data"))
CACHE = os.environ.get("BEYOND_CACHE", os.path.join(_ROOT, "data", "beyond_cache"))
N_TRAIN_MAX, N_VAL_MAX, N_TEST_MAX = 5000, 2500, 5000
MAX_INDICATORS = 50


def is_beyond(name):
    return name.startswith(("ba:", "gc:"))


def _dir(n):
    hits = glob.glob(os.path.join(TAB, "*", n))
    if len(hits) != 1:
        raise KeyError(f"{n}: {hits}")
    return hits[0]


def _raw(name):
    kind, n = name.split(":", 1)
    if kind == "gc":
        df = pd.read_csv(os.path.join(TAB, "categorical", n + ".csv.gz"))
        return df, {"target_column_name": df.columns[-1], "problem_type": None}
    d = _dir(n)
    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(os.path.join(d, "dataset*.parquet")))], ignore_index=True)
    return df, json.load(open(os.path.join(d, "task_metadata.predictive-ml-task-mold-v1.json")))


def _features(df):
    cols, names, ind = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            v = (s.astype("int64") // 86_400_000_000_000).astype(float).where(s.notna())
        elif pd.api.types.is_bool_dtype(s):
            v = s.astype(float)
        elif pd.api.types.is_numeric_dtype(s):
            v = s.astype(float)
        else:
            codes = {k: i for i, k in enumerate(s.value_counts(dropna=True).index)}
            v = s.map(codes).astype(float).fillna(-1.0)
        v = v.replace([np.inf, -np.inf], np.nan)
        if v.isna().any():
            ind.append((float(v.isna().mean()), c, v.isna().to_numpy(float)))
            v = v.fillna(v.median() if v.notna().any() else 0.0)
        if v.nunique() > 1:
            cols.append(v.to_numpy(float))
            names.append(str(c))
    for _, c, m in sorted(ind, key=lambda t: -t[0])[:MAX_INDICATORS]:
        cols.append(m)
        names.append(f"{c}__missing")
    return np.column_stack(cols), names


def load(name):
    """Returns task ('clf' or 'reg'), X, y, feature names, meta (time column values, groups, task metadata)."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, name.replace("/", "__").replace(":", "_") + ".npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        return str(z["task"]), z["X"], z["y"], list(z["names"]), z["meta"].item()
    df, tm = _raw(name)
    t = tm["target_column_name"]
    y = df[t]
    pt = tm.get("problem_type")
    task = "reg" if pt == "regression" or (pt is None and name.startswith("gc:reg_cat")) else "clf"
    if task == "clf" and y.nunique() != 2 and not os.environ.get("BENCH_MULTICLASS"):
        raise ValueError(f"{name}: {y.nunique()} classes, round 11 uses binary tasks only")
    yv = pd.factorize(y, sort=True)[0] if task == "clf" else y.to_numpy(float)
    meta = {"time": None, "groups": None, "task_meta": tm}
    if tm.get("time_on"):
        tc = df[tm["time_on"]]
        meta["time"] = (pd.to_datetime(tc).astype("int64").to_numpy() if not pd.api.types.is_numeric_dtype(tc)
                        else tc.to_numpy(float))
    drop = [t]
    if tm.get("group_on"):
        meta["groups"] = pd.factorize(df[tm["group_on"]])[0]
        drop.append(tm["group_on"])
    X, names = _features(df.drop(columns=drop))
    np.savez(f, task=task, X=X, y=yv, names=np.array(names, dtype=object), meta=np.array(meta, dtype=object))
    return task, X, yv, names, meta


def split_indices(name, task, y, seed, meta):
    rng = np.random.default_rng(seed)
    if name.startswith("gc:"):
        from .protocol import _random_indices
        return _random_indices(task, y, seed)
    sp = json.load(open(os.path.join(_dir(name.split(":", 1)[1]), "experiment_metadata.predictive-ml-splits-mold-v1.json")))
    S = sp["splits"]
    rep, fold = (str(seed), "0") if str(seed) in S else ("0", str(seed))  # porto_seguro has one repeat, 3 folds
    tr, te = (np.asarray(a, int) for a in S[rep][fold])
    if meta["time"] is not None:
        tr = tr[np.argsort(meta["time"][tr], kind="stable")]
        n_va = int(min(N_VAL_MAX, 0.2 * len(tr)))
        va, tr = tr[len(tr) - n_va:], tr[:len(tr) - n_va]
        tr = tr[-N_TRAIN_MAX:]
    else:
        if meta["groups"] is not None:
            g = meta["groups"][tr]
            a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tr, groups=g))
            tr, va = tr[a], tr[b]
        else:
            tr, va = train_test_split(tr, test_size=0.2, random_state=seed, stratify=y[tr] if task == "clf" else None)
        if len(tr) > N_TRAIN_MAX:
            tr = rng.choice(tr, N_TRAIN_MAX, replace=False)
        if len(va) > N_VAL_MAX:
            va = rng.choice(va, N_VAL_MAX, replace=False)
    if len(te) > N_TEST_MAX:
        te = rng.choice(te, N_TEST_MAX, replace=False)
    return np.sort(tr), np.sort(va), np.sort(te)
