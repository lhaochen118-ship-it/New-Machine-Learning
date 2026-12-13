"""Reference run: Gaussian-process regression with an ARD Matern kernel.

This is the standard way to learn an anisotropic kernel (gradient ascent on
the marginal likelihood, one length-scale per feature).  It is not one of the
required baselines; it is here to show what the cut-measure learning step of
CCK buys or loses against the obvious alternative inside the same model
family.  Regression datasets only, same splits as the smoke test.  The
marginal-likelihood fits are slow (up to about two minutes each here), which
is why this is a separate script.

Usage::

    python -m experiments.gp_reference
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from . import common, datasets

METHODS = ["CCK", "GP-ARD Matern-1/2", "GP-ARD Matern-5/2"]


def make_gp(nu, n_features, seed):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(
        length_scale=np.full(n_features, np.sqrt(n_features)), length_scale_bounds=(1e-1, 1e3), nu=nu
    ) + WhiteKernel(0.1, (1e-4, 1e1))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0, random_state=seed))


def cck_records(names, seeds, cfg):
    """CCK on the same splits: reuse the smoke-test records when they exist, otherwise fit."""
    path = os.path.join(common.RESULTS_DIR, "smoke_test.json")
    have = {}
    if os.path.exists(path):
        with open(path) as fh:
            for r in json.load(fh)["records"]:
                if r["method"] == "CCK":
                    have[(r["dataset"], r["seed"])] = r
    out = []
    for name in names:
        for seed in seeds:
            if (name, seed) in have:
                out.append(dict(have[(name, seed)]))
                continue
            X, y, task = datasets.load(name)
            Xtr, Xte, ytr, yte = common.split(X, y, task, seed, cfg["test_size"])
            rec = common.evaluate(common.make_cck(task, cfg, seed), Xtr, ytr, Xte, yte, task)
            rec.update(dataset=name, task=task, seed=seed, method="CCK", n_train=int(Xtr.shape[0]), n_features=int(X.shape[1]))
            out.append(rec)
    return out


def summarise(records):
    lines = ["nRMSE (mean ± std over seeds, lower is better) and mean fit time in seconds.", ""]
    lines.append("The CCK column is taken from the smoke test (same splits and seeds) when its results file exists.")
    lines.append("")
    lines.append("| dataset | n_train | d | " + " | ".join(f"{m} | fit s" for m in METHODS) + " |")
    lines.append("|---|---:|---:|" + "---:|---:|" * len(METHODS))
    wins = {m: 0 for m in METHODS}
    for name in dict.fromkeys(r["dataset"] for r in records):
        rows = [r for r in records if r["dataset"] == name]
        stats = {m: common.mean_std([r["score"] for r in rows if r["method"] == m]) for m in METHODS}
        best = min(s[0] for s in stats.values())
        cells = []
        for m in METHODS:
            mu, sd = stats[m]
            wins[m] += abs(mu - best) < 1e-12
            fit = np.mean([r["fit_seconds"] for r in rows if r["method"] == m])
            cells.append((f"**{mu:.4f}**" if abs(mu - best) < 1e-12 else f"{mu:.4f}") + f" ± {sd:.4f} | {fit:.1f}")
        lines.append(f"| {name} | {rows[0]['n_train']} | {rows[0]['n_features']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Datasets on which each method has the best mean score: " + ", ".join(f"{m} {wins[m]}" for m in METHODS) + ".")
    return "\n".join(lines) + "\n"


def main(argv=None):
    cfg = common.load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=cfg["datasets"]["regression"])
    parser.add_argument("--seeds", nargs="*", type=int, default=cfg["seeds"])
    parser.add_argument("--tag", default="gp_reference")
    args = parser.parse_args(argv)
    t0 = time.time()
    records = []
    for name in args.datasets:
        X, y, task = datasets.load(name)
        for seed in args.seeds:
            Xtr, Xte, ytr, yte = common.split(X, y, task, seed, cfg["test_size"])
            models = {"GP-ARD Matern-1/2": make_gp(0.5, X.shape[1], seed), "GP-ARD Matern-5/2": make_gp(2.5, X.shape[1], seed)}
            for method, model in models.items():
                rec = common.evaluate(model, Xtr, ytr, Xte, yte, task)
                rec.update(dataset=name, task=task, seed=seed, method=method, n_train=int(Xtr.shape[0]), n_features=int(X.shape[1]))
                records.append(rec)
                print(f"{name:14s} seed={seed} {method:18s} score={rec['score']:.4f} fit={rec['fit_seconds']:.2f}s", flush=True)
    records = cck_records(args.datasets, args.seeds, cfg) + records
    md = summarise(records)
    common.save_json({"config": cfg, "records": records}, f"{args.tag}.json")
    with open(f"{common.RESULTS_DIR}/{args.tag}.md", "w") as fh:
        fh.write(f"# ARD Gaussian-process reference ({args.tag})\n\n" + md)
    print(md)
    print(f"total wall time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
