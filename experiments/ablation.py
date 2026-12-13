"""Ablations of CCK on the smoke-test datasets (same splits as smoke_test.py).

Variants:

* ``cut``            the full method (default configuration)
* ``feature``        one weight per feature instead of one per rank cell
* ``uniform``        no metric learning: kriging on the plain rank l1 distance
* ``auto``           family chosen by 3-fold cross-validation inside training data
* ``undamped``       ``cut`` without the averaging step of the fixed point
* ``one_round``      ``cut`` with a single round (pairs from the uniform metric)
* ``random_pairs``   ``cut`` with uniformly random pairs instead of near pairs

Usage::

    python -m experiments.ablation
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import common, datasets

VARIANTS = {
    "cut": {},
    "feature": {"metric": "feature"},
    "uniform": {"metric": "uniform"},
    "auto": {"metric": "auto"},
    "undamped": {"damping": False},
    "one_round": {"n_rounds": 1},
    "random_pairs": {"pairs": "random"},
}


def run(names, seeds, cfg, variants=VARIANTS, verbose=True):
    records = []
    for name in names:
        X, y, task = datasets.load(name)
        for seed in seeds:
            Xtr, Xte, ytr, yte = common.split(X, y, task, seed, cfg["test_size"])
            for variant, override in variants.items():
                model = common.make_cck(task, cfg, seed, **override)
                rec = common.evaluate(model, Xtr, ytr, Xte, yte, task)
                rec.update(dataset=name, task=task, seed=seed, method=variant, n_train=int(Xtr.shape[0]), n_features=int(X.shape[1]), chosen_metric=model.metric_)
                records.append(rec)
                if verbose:
                    print(f"{name:14s} seed={seed} {variant:13s} score={rec['score']:.4f} fit={rec['fit_seconds']:.2f}s", flush=True)
    return records


def summarise(records, variants=VARIANTS):
    names = list(dict.fromkeys(r["dataset"] for r in records))
    cols = list(variants)
    lines = ["Scores: regression nRMSE, classification error rate; mean over seeds; lower is better.\n"]
    lines.append("| dataset | task | " + " | ".join(cols) + " | auto picked |")
    lines.append("|---|---|" + "---:|" * len(cols) + "---|")
    ranks = {c: [] for c in cols}
    for n in names:
        rows = [r for r in records if r["dataset"] == n]
        means = {c: float(np.mean([r["score"] for r in rows if r["method"] == c])) for c in cols}
        best = min(means.values())
        vals = np.array([means[c] for c in cols])
        for i, c in enumerate(cols):
            ranks[c].append(1 + np.sum(vals < vals[i] - 1e-12) + 0.5 * (np.sum(np.abs(vals - vals[i]) <= 1e-12) - 1))
        picked = ",".join(r["chosen_metric"] for r in rows if r["method"] == "auto") if "auto" in cols else ""
        cells = [f"**{means[c]:.4f}**" if abs(means[c] - best) < 1e-12 else f"{means[c]:.4f}" for c in cols]
        lines.append(f"| {n} | {rows[0]['task']} | " + " | ".join(cells) + f" | {picked} |")
    lines.append("| **average rank** | | " + " | ".join(f"{np.mean(ranks[c]):.2f}" for c in cols) + " | |")
    fit = {c: float(np.mean([r["fit_seconds"] for r in records if r["method"] == c])) for c in cols}
    lines.append("| **mean fit seconds** | | " + " | ".join(f"{fit[c]:.2f}" for c in cols) + " | |")
    lines.append("")
    if "cut" in cols:
        means = {n: {c: float(np.mean([r["score"] for r in records if r["dataset"] == n and r["method"] == c])) for c in cols} for n in names}
        lines.append("Default (`cut`) against each variant: number of datasets where `cut` is better / equal / worse.\n")
        lines.append("| " + " | ".join(c for c in cols if c != "cut") + " |")
        lines.append("|" + "---:|" * (len(cols) - 1))
        cells = []
        for c in cols:
            if c == "cut":
                continue
            w = sum(means[n]["cut"] < means[n][c] - 1e-12 for n in names)
            l = sum(means[n]["cut"] > means[n][c] + 1e-12 for n in names)
            cells.append(f"{w} / {len(names) - w - l} / {l}")
        lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    cfg = common.load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="*", default=cfg["datasets"]["regression"] + cfg["datasets"]["classification"])
    parser.add_argument("--seeds", nargs="*", type=int, default=cfg["seeds"])
    parser.add_argument("--tag", default="ablation")
    args = parser.parse_args(argv)
    t0 = time.time()
    records = run(args.datasets, args.seeds, cfg)
    md = summarise(records)
    common.save_json({"config": cfg, "variants": VARIANTS, "records": records}, f"{args.tag}.json")
    with open(f"{common.RESULTS_DIR}/{args.tag}.md", "w") as fh:
        fh.write(f"# CCK ablations ({args.tag})\n\n" + md)
    print(md)
    print(f"total wall time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
