"""The fixed benchmark protocol (version BENCHMARK_VERSION).

Everything that decides whether two results are comparable lives here: the 14 datasets and their
SHA-256, the split, the seeds, the tuning budget, the selection rule and the metrics. Changing any
of it means a new BENCHMARK_VERSION, and the stored baselines must be re-run for that version.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

# 1.0: random (stratified) split. 1.1: 1.0 with three measurement fixes (docs/next_directions_round5.md, section 5):
#   - validation and test rows whose X is identical to a training row are dropped (every dataset);
#   - eye_movements is split by contiguous blocks of lineNo, electricity by time (date, period).
# Pick the version with the environment variable BENCH_VERSION (default 1.0, so stored v1.0 results stay reproducible).
VERSIONS = ("1.0", "1.1")
BENCHMARK_VERSION = os.environ.get("BENCH_VERSION", "1.0")
assert BENCHMARK_VERSION in VERSIONS, f"BENCH_VERSION must be one of {VERSIONS}"
EYE_BLOCKS = 20  # v1.1: eye_movements sorted by lineNo and cut into 20 contiguous blocks (12 train / 4 val / 4 test)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.environ.get("BENCH_DATA", os.path.join(ROOT, "data", "grinsztajn"))

# name -> (task, sub-folder, sha256 of the csv). Source: inria-soda/tabular-benchmark, clf_num / reg_num.
DATASETS = {
    "electricity": ("clf", "clf_num", "d6005007c4b1f7ba88cf91cb1f231969cce3e49c98d445338c0ab0342ead5d7e"),
    "MagicTelescope": ("clf", "clf_num", "67d05a42c20136481420e4df91722e6057a71e992b2fa83e6099a693e3d3d26e"),
    "house_16H": ("clf", "clf_num", "5e266b8534c894c805a40c413da05e02ac989a7b6d6a6b8bbeb6ca6c48e1d09c"),
    "pol": ("clf", "clf_num", "29b47a780c3b4b746dbd2f93648cfc2b20a97649fe82b2fe9ffae64e08de75b1"),
    "credit": ("clf", "clf_num", "22a759296600c39a56884dafd84eb346be018c537ff096adc8c2ae7e0520f2a9"),
    "eye_movements": ("clf", "clf_num", "46b2b7749acc21a3838b55e21df1838916b2da128fe80d05b7cbff987f3f8135"),
    "california": ("clf", "clf_num", "0aeeed42d3a451767b44c8f8af6973eb9874a58c5bbe5a3732fb526f926a35be"),
    "cpu_act": ("reg", "reg_num", "27c53365c8067ecfa273191c8b065946ec9519358d27cc753c64cee884400324"),
    "elevators": ("reg", "reg_num", "07c912ee2e9718ab0ae7783ea8751d4fa74417b7c5e90c991a66e2adcf894cb8"),
    "Ailerons": ("reg", "reg_num", "101a966b48a2bb0831a3471f1abef296661e7c5a7e031c607c2820a07eecedfe"),
    "houses": ("reg", "reg_num", "452b89f7a546bb4d714edb1174d919a0146b2812a8fe1a266a85bb225f939ce1"),
    "wine_quality": ("reg", "reg_num", "676ad3f1ff02fa4dc26d43d4af84a6dc165fd1801742f7db1ec706fcaa77acb2"),
    "Bike_Sharing_Demand": ("reg", "reg_num", "b2937bf530822ac4c64189e2e401e1e3dd11636243f7d971bac265f7402a9237"),
    "diamonds": ("reg", "reg_num", "f468dbda6e6b870180e02077e4d4b0c3c8aab82a82b2e7e20b1af268ab0351cd"),
}
# Extra numeric datasets from the same source folder. They are not part of the fixed 14; the EGA study
# (benchmark/ega_study) uses them. name -> (task, sub-folder, sha256, file stem). "pol_reg" and "house_16H_reg"
# are the regression versions of pol and house_16H.
EXTRA = {
    "Bioresponse": ("clf", "clf_num", "bd3d277821eb949df41219363f0386549019249776fccf7a9f08d3bec10b8727", "Bioresponse"),
    "Diabetes130US": ("clf", "clf_num", "9be384ad7edbb9a98b509adb9cc08578e63bd87545b05d97d5147aa15b71385a", "Diabetes130US"),
    "Higgs": ("clf", "clf_num", "fc6eeaa6806da38dd272537c2d1d3646e1615c7e234f4eeea8920a4a7b719f24", "Higgs"),
    "MiniBooNE": ("clf", "clf_num", "3f080afdc4b5fc29e29156bef893546a430e7ee8e89298416a46ccc92577279e", "MiniBooNE"),
    "bank-marketing": ("clf", "clf_num", "3433fecd416ce949692442882669881746e8a6b24b904a5f808cdcb196443e7e", "bank-marketing"),
    "covertype": ("clf", "clf_num", "9d5a30a42f555ef8789f6511a2be15297335364336529bba28fb31d281f9068a", "covertype"),
    "default-of-credit-card-clients": ("clf", "clf_num", "186ec333a9d81da4f62d66ff5ea17e1fa8dcf14b0e95be94fe95c04af3502c5f", "default-of-credit-card-clients"),
    "heloc": ("clf", "clf_num", "656c893ddc6447de22786db47ce79530ac607c772b326f396bb11768ef25cd91", "heloc"),
    "jannis": ("clf", "clf_num", "2ec0a6d60f4fc6025eb8b1ad678f196d8c662982486f8a7dd91ee6a129e28b80", "jannis"),
    "Brazilian_houses": ("reg", "reg_num", "f69669170ea4d52ceace102cc384ae3c3af1162c06a9138e1282d05278335947", "Brazilian_houses"),
    "MiamiHousing2016": ("reg", "reg_num", "cef8279f1feda2528bb76ac7a997eaf7f2b9f1de10c1a33c7b0e3f1c91fa6078", "MiamiHousing2016"),
    "abalone": ("reg", "reg_num", "5c61a3fb40d36dc0f61a20ac84c1d03b4974ab29183ef16bfcaabc2b10bdcbbd", "abalone"),
    "delays_zurich_transport": ("reg", "reg_num", "79c991c2efa98dae23b75942bc9bd4f71f8661e23137c27839d540f94752c347", "delays_zurich_transport"),
    "house_16H_reg": ("reg", "reg_num", "28af8dd373ea714fb5996afac55714529cbef97f7b1d8d72f35cb7aeeb0d9e37", "house_16H"),
    "house_sales": ("reg", "reg_num", "4716a05f7dc26511d5a4675a467943e8dd67e547b64c4ac36b1b4dfbdb47ce00", "house_sales"),
    "medical_charges": ("reg", "reg_num", "231871f4fd79522aed5d3a971d0158a4f8a278902b6f39e5a3b12eff916d0118", "medical_charges"),
    "nyc-taxi-green-dec-2016": ("reg", "reg_num", "ae249d3a8633667d92d482e4be2e14beaf24da62efd1a0d50263efec5c8ea433", "nyc-taxi-green-dec-2016"),
    "pol_reg": ("reg", "reg_num", "3c409033e3a743c1805c5f061d882cdf007bd474671a9b6417fb1e394a1865d8", "pol"),
    "sulfur": ("reg", "reg_num", "96ee1b36004a8da66d562b59db89fdd4689e2627dc7fba5c7aafe0ac259da45b", "sulfur"),
    "superconduct": ("reg", "reg_num", "09dee7a23407bba32c31f711cf6608720a8baaeec91f415cda94877bbb5d7c47", "superconduct"),
    "yprop_4_1": ("reg", "reg_num", "ca84f4824f025b11a6f3415b9b447ac93a3ddb6e819b79a51a6bf684d2782645", "yprop_4_1"),
}
ALL = {**DATASETS, **EXTRA}
CLF = [d for d, v in DATASETS.items() if v[0] == "clf"]
REG = [d for d, v in DATASETS.items() if v[0] == "reg"]

SEEDS = [0, 1, 2, 3, 4]
# split sizes: train = min(5000, 60%), validation = min(2500, 20%), test = min(5000, rest)
N_TRAIN_MAX, N_VAL_MAX, N_TEST_MAX = 5000, 2500, 5000
GRID_SIZE = 8  # every algorithm gets exactly 8 configurations

# main metric used for selection on validation and for ranking on test
MAIN = {"clf": os.environ.get("BENCH_CLF_MAIN", "accuracy"), "reg": "r2"}  # round 11 sets roc_auc
METRICS = {
    "clf": ["accuracy", "roc_auc", "f1", "precision", "recall", "log_loss"],
    "reg": ["r2", "rmse", "mae"],
}
HIGHER_IS_BETTER = {"accuracy": True, "roc_auc": True, "f1": True, "precision": True, "recall": True,
                    "log_loss": False, "r2": True, "rmse": False, "mae": False}
METRIC_LABEL = {"accuracy": "Accuracy", "roc_auc": "ROC-AUC", "f1": "F1", "precision": "Precision",
                "recall": "Recall", "log_loss": "Log loss", "r2": "R²", "rmse": "RMSE", "mae": "MAE"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def path_of(name):
    v = ALL[name]
    return os.path.join(DATA_DIR, v[1], (v[3] if len(v) > 3 else name) + ".csv")


def verify_data(names=None):
    """Raise if any dataset file is missing or differs from the benchmark's copy."""
    bad = []
    for n in names or DATASETS:
        if n.startswith(("ba:", "gc:")):  # round 11 fresh datasets: checked by benchmark/beyond.py
            continue
        p = path_of(n)
        if not os.path.exists(p):
            bad.append(f"{n}: missing ({p})")
        elif sha256(p) != ALL[n][2]:
            bad.append(f"{n}: sha256 differs from benchmark v{BENCHMARK_VERSION}")
    if bad:
        raise RuntimeError("Data check failed:\n" + "\n".join(bad))


def load(name):
    """Returns task, X (float), y (int labels 0/1 for clf, float for reg), feature names. The last column is
    the target; every feature is numeric and there are no missing values (checked by audit)."""
    if name.startswith(("ba:", "gc:")):
        from . import beyond
        task, X, y, names, _ = beyond.load(name)
        return task, X, y, names
    task = ALL[name][0]
    d = pd.read_csv(path_of(name))
    X = d.iloc[:, :-1].to_numpy(float)
    y = d.iloc[:, -1]
    y = pd.factorize(y, sort=True)[0] if task == "clf" else y.to_numpy(float)
    return task, X, y, list(d.columns[:-1])


def _random_indices(task, y, seed):
    """v1.0 split, as row indices (identical rows to splitting X and y directly)."""
    N = len(y)
    n_tr, n_va = int(min(N_TRAIN_MAX, 0.6 * N)), int(min(N_VAL_MAX, 0.2 * N))
    n_te = int(min(N_TEST_MAX, N - n_tr - n_va))
    idx = np.arange(N)
    st = y if task == "clf" else None
    tr, r, _, y_r = train_test_split(idx, y, train_size=n_tr, random_state=seed, stratify=st)
    st = y_r if task == "clf" else None
    va, r, _, y_r = train_test_split(r, y_r, train_size=n_va, random_state=seed, stratify=st)
    if n_te < len(r):
        st = y_r if task == "clf" else None
        te, _, _, _ = train_test_split(r, y_r, train_size=n_te, random_state=seed, stratify=st)
    else:
        te = r
    return tr, va, te


def _block_indices(X, names, seed):
    """v1.1, eye_movements: sort by lineNo, cut into EYE_BLOCKS contiguous blocks, shuffle the blocks per seed and
    give 60% / 20% / 20% of them to train / validation / test (sizes stay under the caps)."""
    order = np.argsort(X[:, names.index("lineNo")], kind="stable")
    blocks = np.array_split(order, EYE_BLOCKS)
    perm = np.random.default_rng(seed).permutation(EYE_BLOCKS)
    a, b = int(0.6 * EYE_BLOCKS), int(0.8 * EYE_BLOCKS)
    tr, va, te = (np.sort(np.concatenate([blocks[i] for i in perm[s]])) for s in (slice(0, a), slice(a, b), slice(b, None)))
    assert len(tr) <= N_TRAIN_MAX and len(va) <= N_VAL_MAX and len(te) <= N_TEST_MAX
    return tr, va, te


def _time_indices(X, names, seed):
    """v1.1, electricity: order rows by (date, period); the first 60% are the training pool, the next 20% the
    validation pool, the last 20% the test pool; each pool is subsampled to the usual caps with the seed."""
    order = np.lexsort((X[:, names.index("period")], X[:, names.index("date")]))
    N = len(order)
    a, b = int(0.6 * N), int(0.8 * N)
    rng = np.random.default_rng(seed)
    out = []
    for pool, cap in ((order[:a], N_TRAIN_MAX), (order[a:b], N_VAL_MAX), (order[b:], N_TEST_MAX)):
        out.append(np.sort(rng.choice(pool, size=min(cap, len(pool)), replace=False)))
    return tuple(out)


def _drop_train_copies(X, tr, idx):
    """v1.1: drop rows of idx whose feature vector is identical to some training row."""
    seen = {r.tobytes() for r in np.ascontiguousarray(X[tr])}
    keep = np.array([X[i].tobytes() not in seen for i in idx], bool) if len(idx) else np.zeros(0, bool)
    return idx[keep]


def split_indices(task, X, y, seed, name=None, names=None, version=None):
    """Row indices (train, validation, test) for one seed under the given benchmark version."""
    version = version or BENCHMARK_VERSION
    if name is not None and name.startswith(("ba:", "gc:")):
        from . import beyond
        return beyond.split_indices(name, task, y, seed, beyond.load(name)[4])
    if version == "1.0":
        return _random_indices(task, y, seed)
    if name == "eye_movements":
        tr, va, te = _block_indices(X, names, seed)
    elif name == "electricity":
        tr, va, te = _time_indices(X, names, seed)
    else:
        tr, va, te = _random_indices(task, y, seed)
    X = np.ascontiguousarray(X)
    return tr, _drop_train_copies(X, tr, va), _drop_train_copies(X, tr, te)


def split(task, X, y, seed, name=None, names=None, version=None):
    """Train / validation / test split for one seed (stratified for classification in the random split).
    Version 1.1 needs the dataset name and feature names."""
    v = version or BENCHMARK_VERSION
    if v != "1.0" and name is None and not (name or "").startswith(("ba:", "gc:")):
        raise ValueError("benchmark v1.1 split needs name= (and names= for eye_movements / electricity)")
    tr, va, te = split_indices(task, X, y, seed, name, names, v)
    return X[tr], y[tr], X[va], y[va], X[te], y[te]


def _scores(model, X):
    """Positive-class score for ROC-AUC, and probabilities when the model has them."""
    P = None
    if hasattr(model, "predict_proba"):
        try:
            P = np.asarray(model.predict_proba(X), float)
        except Exception:  # e.g. SVC without probability=True
            P = None
    if P is not None:
        return P[:, 1], P
    return np.asarray(model.decision_function(X), float), None


def _n_classes(model):
    c = getattr(model, "classes_", None)
    if c is None and hasattr(model, "steps"):
        c = getattr(model.steps[-1][1], "classes_", None)
    if c is None and hasattr(model, "model_"):
        c = getattr(model.model_, "classes_", None)
    return 2 if c is None else len(c)


def _evaluate_multiclass(model, X, y):
    """Multiclass (added 2026-12-16 for the reference table): accuracy is the main metric; ROC-AUC is the macro
    one-vs-rest AUC from predicted probabilities (NaN for a model without them, e.g. SVC); F1, precision and recall
    are macro averages."""
    pred = np.asarray(model.predict(X)).astype(int).ravel()
    k = _n_classes(model)
    out = {"accuracy": accuracy_score(y, pred), "roc_auc": float("nan"),
           "f1": f1_score(y, pred, average="macro", zero_division=0),
           "precision": precision_score(y, pred, average="macro", zero_division=0),
           "recall": recall_score(y, pred, average="macro", zero_division=0), "log_loss": float("nan")}
    if hasattr(model, "predict_proba"):
        try:
            P = np.clip(np.asarray(model.predict_proba(X), float), 1e-15, 1)
            P = P / P.sum(1, keepdims=True)
            out["log_loss"] = log_loss(y, P, labels=list(range(k)))
            out["roc_auc"] = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(k)))
        except Exception:
            pass
    return {kk: float(v) for kk, v in out.items()}


def evaluate(task, model, X, y):
    """All metrics of one fitted model on one set. Prediction time is measured by the caller."""
    if task == "clf" and _n_classes(model) > 2:
        return _evaluate_multiclass(model, X, y)
    if task == "clf":
        pred = np.asarray(model.predict(X)).astype(int)
        s, P = _scores(model, X)
        out = {"accuracy": accuracy_score(y, pred), "roc_auc": roc_auc_score(y, s),
               "f1": f1_score(y, pred, zero_division=0), "precision": precision_score(y, pred, zero_division=0),
               "recall": recall_score(y, pred, zero_division=0), "log_loss": float("nan")}
        if P is not None:
            P = np.clip(P, 1e-15, 1)
            out["log_loss"] = log_loss(y, P / P.sum(1, keepdims=True), labels=[0, 1])
        return {k: float(v) for k, v in out.items()}
    p = np.asarray(model.predict(X), float)
    return {"r2": float(r2_score(y, p)), "rmse": float(mean_squared_error(y, p) ** 0.5),
            "mae": float(mean_absolute_error(y, p))}


def better(metric, a, b):
    """True if value a is strictly better than b for this metric."""
    return a > b if HIGHER_IS_BETTER[metric] else a < b
