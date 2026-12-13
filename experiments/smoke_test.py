"""CPU smoke test: CCK against SVM, XGBoost, LightGBM and Random Forest.

Usage (from the repository root)::

    python -m experiments.smoke_test                 # all datasets in config.json
    python -m experiments.smoke_test --datasets steps wine --seeds 0

Protocol: for every dataset and seed one stratified 70/30 split is drawn and
shared by all methods.  Nothing is fitted on test data: scaling for the SVM
lives inside its pipeline and every hyper-parameter choice (SVM grid, the two
booster configurations, CCK's leave-one-out calibration) uses the training
part only.  Scores: regression nRMSE = RMSE / std(y_train); classification
error rate.  Lower is better for both.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time

import numpy as np

from . import common, datasets

METHODS = ["CCK", "SVM", "XGBoost", "LightGBM", "RandomForest"]


def build(method, task, cfg, seed, n_features):
    if method == "CCK":
        return common.make_cck(task, cfg, seed)
    if method == "SVM":
        return common.make_svm(task, cfg, seed, n_features)
    if method == "XGBoost":
        return common.make_xgboost(task, cfg, seed)
    if method == "LightGBM":
        return common.make_lightgbm(task, cfg, seed)
    if method == "RandomForest":
        return common.make_random_forest(task, cfg, seed)
    raise ValueError(method)


def run(dataset_names, seeds, cfg, methods=METHODS, verbose=True):
    records = []
    for name in dataset_names:
        X, y, task = datasets.load(name)
        for seed in seeds:
            Xtr, Xte, ytr, yte = common.split(X, y, task, seed, cfg["test_size"])
            for method in methods:
                model = build(method, task, cfg, seed, X.shape[1])
                rec = common.evaluate(model, Xtr, ytr, Xte, yte, task)
                rec.update(dataset=name, task=task, seed=seed, method=method, n_train=int(Xtr.shape[0]), n_test=int(Xte.shape[0]), n_features=int(X.shape[1]))
                if hasattr(model, "chosen_"):
                    rec["chosen_config"] = model.chosen_
                if method == "CCK":
                    rec["cck_ell"] = float(model.ell_)
                    rec["cck_nugget"] = float(model.nugget_)
                records.append(rec)
                if verbose:
                    print(f"{name:14s} seed={seed} {method:13s} score={rec['score']:.4f} fit={rec['fit_seconds']:.2f}s predict={rec['predict_seconds']:.3f}s", flush=True)
    return records


def summarise(records, methods=METHODS, development=()):
    """Markdown tables: mean +- std over seeds, wins, average rank, timings."""
    names = list(dict.fromkeys(r["dataset"] for r in records))
    lines = []
    table = {}
    for task, label in (("regression", "nRMSE"), ("classification", "error rate")):
        task_names = [n for n in names if next(r["task"] for r in records if r["dataset"] == n) == task]
        if not task_names:
            continue
        lines.append(f"### {task.capitalize()} ({label}, lower is better; mean ± std over seeds)\n")
        lines.append("| dataset | n_train | d | " + " | ".join(methods) + " |")
        lines.append("|---|---:|---:|" + "---:|" * len(methods))
        for n in task_names:
            rows = [r for r in records if r["dataset"] == n]
            means = {}
            cells = []
            for m in methods:
                vals = [r["score"] for r in rows if r["method"] == m]
                if not vals:
                    cells.append("n/a")
                    continue
                mu, sd = common.mean_std(vals)
                means[m] = mu
                cells.append((mu, sd))
            best = min(means.values())
            fmt = [c if isinstance(c, str) else (f"**{c[0]:.4f}** ± {c[1]:.4f}" if abs(c[0] - best) < 1e-12 else f"{c[0]:.4f} ± {c[1]:.4f}") for c in cells]
            lines.append(f"| {n} | {rows[0]['n_train']} | {rows[0]['n_features']} | " + " | ".join(fmt) + " |")
            table[n] = means
        lines.append("")
    # ranks and pairwise record against CCK, on all datasets and on the two subsets
    if table and all(len(v) == len(methods) for v in table.values()):
        dev = set(development)
        subsets = [("all datasets", list(table))]
        if dev & set(table) and set(table) - dev:
            subsets.append(("development datasets (looked at while the method was designed)", [n for n in table if n in dev]))
            subsets.append(("held-out datasets (first run only after the design was frozen)", [n for n in table if n not in dev]))
        lines.append("### Average rank (1 = best)\n")
        lines.append("| subset | #datasets | " + " | ".join(methods) + " |")
        lines.append("|---|---:|" + "---:|" * len(methods))
        for label, subset in subsets:
            ranks = {m: [] for m in methods}
            for n in subset:
                vals = np.array([table[n][m] for m in methods])
                for i, m in enumerate(methods):
                    ranks[m].append(1 + np.sum(vals < vals[i] - 1e-12) + 0.5 * (np.sum(np.abs(vals - vals[i]) <= 1e-12) - 1))
            lines.append(f"| {label} | {len(subset)} | " + " | ".join(f"{np.mean(ranks[m]):.2f}" for m in methods) + " |")
        lines.append("")
        if "CCK" in methods:
            lines.append("### CCK against each baseline (number of datasets where the mean score of CCK is better / equal / worse)\n")
            lines.append("| subset | " + " | ".join(m for m in methods if m != "CCK") + " |")
            lines.append("|---|" + "---:|" * (len(methods) - 1))
            for label, subset in subsets:
                cells = []
                for m in methods:
                    if m == "CCK":
                        continue
                    w = sum(table[n]["CCK"] < table[n][m] - 1e-12 for n in subset)
                    l = sum(table[n]["CCK"] > table[n][m] + 1e-12 for n in subset)
                    cells.append(f"{w} / {len(subset) - w - l} / {l}")
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
            lines.append("")
            lines.append("### CCK relative to the best baseline (ratio of mean scores; above 1 means CCK is worse)\n")
            lines.append("| dataset | best baseline | its score | CCK | ratio |")
            lines.append("|---|---|---:|---:|---:|")
            for n in table:
                best = min((m for m in methods if m != "CCK"), key=lambda m: table[n][m])
                ratio = f"{table[n]['CCK'] / table[n][best]:.2f}" if table[n][best] > 0 else "n/a"
                lines.append(f"| {n} | {best} | {table[n][best]:.4f} | {table[n]['CCK']:.4f} | {ratio} |")
            lines.append("")
    chosen = {}
    for r in records:
        if "chosen_config" in r:
            chosen.setdefault(r["method"], {}).setdefault(r["chosen_config"], 0)
            chosen[r["method"]][r["chosen_config"]] += 1
    if chosen:
        lines.append("### Configuration picked by inner cross-validation (number of fits)\n")
        for m, counts in chosen.items():
            lines.append(f"* {m}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        lines.append("")
    lines.append("### Time in seconds (mean over seeds; fit includes each method's own model selection)\n")
    lines.append("| dataset | " + " | ".join(f"{m} fit | {m} predict" for m in methods) + " |")
    lines.append("|---|" + "---:|---:|" * len(methods))
    for n in names:
        rows = [r for r in records if r["dataset"] == n]
        cells = []
        for m in methods:
            f = [r["fit_seconds"] for r in rows if r["method"] == m]
            p = [r["predict_seconds"] for r in rows if r["method"] == m]
            cells.append(f"{np.mean(f):.2f} | {np.mean(p):.3f}" if f else "n/a | n/a")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def environment():
    import lightgbm
    import scipy
    import sklearn
    import xgboost

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
    }


def main(argv=None):
    cfg = common.load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=cfg["datasets"]["regression"] + cfg["datasets"]["classification"])
    parser.add_argument("--seeds", nargs="*", type=int, default=cfg["seeds"])
    parser.add_argument("--methods", nargs="*", default=METHODS)
    parser.add_argument("--tag", default="smoke_test")
    args = parser.parse_args(argv)
    t0 = time.time()
    records = run(args.datasets, args.seeds, cfg, args.methods)
    md = summarise(records, args.methods, cfg.get("development_datasets", ()))
    common.save_json({"config": cfg, "environment": environment(), "records": records}, f"{args.tag}.json")
    with open(f"{common.RESULTS_DIR}/{args.tag}.md", "w") as fh:
        fh.write(f"# Smoke test results ({args.tag})\n\n" + md)
    print(md)
    print(f"total wall time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
