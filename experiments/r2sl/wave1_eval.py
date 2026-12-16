"""Wave 1 statistics and gate (spec section 6, Wave 1), from results/r2sl/wave1/benchmark_runs.jsonl.

    python -m experiments.r2sl.wave1_eval

Statistical unit: dataset (raw test MSE averaged over seeds). Relative = (model - reference) / reference.
Paired one-sided Wilcoxon signed-rank on dataset mean raw loss differences (ties omitted), 95% bootstrap
percentile CI of the mean relative MSE (10000 resamples, seed 0), W/T/L with |relative difference| <= 1e-10 a tie.
Stored tuned CatBoost and GRAFT (same v1.0 outer splits) are added descriptively, never as gate inputs.
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "r2sl", "wave1")


def load_rows():
    rows = [json.loads(l) for l in open(os.path.join(OUT, "benchmark_runs.jsonl"))]
    ok = [r for r in rows if r["status"] == "ok"]
    return rows, ok


def stored_reference():
    """Stored v1.0 test R2 of tuned CatBoost and GRAFT, as dataset -> seed -> 1-R2 (same outer splits)."""
    out = {}
    paths = [("CatBoost_tuned", os.path.join(ROOT, "benchmark", "results", "baselines_v1.0.jsonl"), "CatBoost"),
             ("CatBoost_tuned", os.path.join(ROOT, "benchmark", "ega_study", "results", "extended.jsonl"), "CatBoost")]
    for p in ("explore14_graft.jsonl", "confirm21_graft.jsonl"):
        paths.append(("GRAFT_tuned", os.path.join(ROOT, "benchmark", "results", "round9", p), "GRAFT"))
    for lab, p, algo in paths:
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            if r.get("status") == "ok" and r.get("algorithm") == algo and r.get("task") == "reg":
                out.setdefault(lab, {}).setdefault(r["dataset"], {})[r["seed"]] = 1 - r["test_r2"]
    return out


def compare(dmean, a, b, alt="less"):
    """a vs b on datasets present for both. Returns dict of statistics; negative relative = a better."""
    ds = sorted(d for d in dmean if a in dmean[d] and b in dmean[d])
    if not ds:
        return None
    xa = np.array([dmean[d][a] for d in ds])
    xb = np.array([dmean[d][b] for d in ds])
    rel = (xa - xb) / xb
    tie = np.abs(rel) <= 1e-10
    w, t, l = int(np.sum((rel < 0) & ~tie)), int(np.sum(tie)), int(np.sum((rel > 0) & ~tie))
    diff = (xa - xb)[~tie]
    p = float(wilcoxon(diff, alternative=alt).pvalue) if len(diff) >= 1 and np.any(diff != 0) else 1.0
    n_pos, n_neg = np.sum(diff > 0), np.sum(diff < 0)
    from scipy.stats import rankdata
    rk = rankdata(np.abs(diff)) if len(diff) else np.array([])
    rbc = float((rk[diff < 0].sum() - rk[diff > 0].sum()) / rk.sum()) if len(diff) else 0.0
    rng = np.random.default_rng(0)
    boots = rel[rng.integers(0, len(rel), (10000, len(rel)))].mean(1)
    return dict(n=len(ds), mean_rel=float(rel.mean()), median_rel=float(np.median(rel)),
                ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], W=w, T=t, L=l,
                win_rate=w / len(ds), p_one_sided=p, rank_biserial=rbc, worst_rel=float(rel.max()),
                frac_worse_2pct=float(np.mean(rel > 0.02)), per_dataset={d: float(r) for d, r in zip(ds, rel)})


def main():
    rows, ok = load_rows()
    errors = [r for r in rows if r["status"] != "ok"]
    models = sorted({r["model"] for r in ok})
    per = {}
    for r in ok:
        per.setdefault(r["dataset"], {}).setdefault(r["model"], {})[r["seed"]] = r
    # normalized error 1-R2 per seed so stored tuned models can be put alongside; raw MSE drives the gate
    dmean, dnorm, times = {}, {}, {}
    for d, mm in per.items():
        seeds = sorted(set.intersection(*[set(v) for v in mm.values()]))
        for m, v in mm.items():
            dmean.setdefault(d, {})[m] = float(np.mean([v[s]["test_mse"] for s in seeds]))
            dnorm.setdefault(d, {})[m] = float(np.mean([1 - v[s]["test_r2"] for s in seeds]))
            times.setdefault(m, []).extend(v[s]["fit_s"] for s in seeds)
    stored = stored_reference()
    for lab, dd in stored.items():
        for d in dnorm:
            seeds = sorted(per[d]["CB_FULL"])
            if d in dd and all(s in dd[d] for s in seeds):
                dnorm[d][lab] = float(np.mean([dd[d][s] for s in seeds]))
    cmp = {}
    for a, b in [("R2SL_E", "CB_FULL"), ("R2SL_S", "CB_FULL"), ("R2SL_E", "CB_B0"), ("R2SL_S", "CB_B0"),
                 ("R2SL_E", "R2SL_NS"), ("R2SL_E", "R2SL_RAND"), ("R2SL_E", "R2SL_NOSELECT"),
                 ("R2SL_E", "R2SL_FIXED_RFF"), ("R2SL_E", "R2SL_FIXED_LINEAR"), ("CB_B0", "CB_FULL")]:
        cmp[f"{a} vs {b}"] = compare(dmean, a, b)
    for lab in stored:
        cmp[f"R2SL_E vs {lab} (1-R2, stored)"] = compare(dnorm, "R2SL_E", lab)
    s_fits = [r for r in ok if r["model"] == "R2SL_S"]
    coverage = float(np.mean([r["selected"] is not None for r in s_fits])) if s_fits else 0.0
    e_fits = [r for r in ok if r["model"] == "R2SL_E"]
    e_cov = float(np.mean([r["selected"] is not None for r in e_fits])) if e_fits else 0.0
    t_ratio = float(np.median(times["R2SL_E"]) / np.median(times["CB_FULL"]))
    s_rows = [r for r in s_fits]
    min_radius = [min((c["radius"] for c in r["extra"]["certificate"]), default=None) for r in s_rows]
    e = cmp["R2SL_E vs CB_FULL"]
    gate = dict(mean_rel_le_minus_1pct=e["mean_rel"] <= -0.01, win_rate_ge_60pct=e["win_rate"] >= 0.6,
                median_lt_0=e["median_rel"] < 0, E_beats_NS=cmp["R2SL_E vs R2SL_NS"]["p_one_sided"] < 0.05,
                strict_coverage_ge_10pct=coverage >= 0.10, time_le_5x=t_ratio <= 5)
    gate_pass = all(gate.values())
    # matrix CSV
    cols = sorted({m for d in dnorm.values() for m in d})
    with open(os.path.join(OUT, "benchmark_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "metric"] + cols)
        for d in sorted(dmean):
            w.writerow([d, "mean_raw_mse"] + [dmean[d].get(m, "") for m in cols])
            w.writerow([d, "mean_1_minus_r2"] + [dnorm[d].get(m, "") for m in cols])
    with open(os.path.join(OUT, "statistics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "n", "mean_rel", "median_rel", "ci95_low", "ci95_high", "W", "T", "L",
                    "p_one_sided", "rank_biserial", "worst_rel", "frac_worse_2pct"])
        for k, c in cmp.items():
            if c:
                w.writerow([k, c["n"], c["mean_rel"], c["median_rel"], *c["ci95"], c["W"], c["T"], c["L"],
                            c["p_one_sided"], c["rank_biserial"], c["worst_rel"], c["frac_worse_2pct"]])
    res = dict(n_rows=len(rows), n_errors=len(errors), models=models, datasets=sorted(dmean), comparisons=cmp,
               strict_coverage=coverage, explore_coverage=e_cov, median_time_ratio_E_vs_CBFULL=t_ratio,
               median_strict_min_radius=float(np.median([m for m in min_radius if m is not None]))
               if any(m is not None for m in min_radius) else None,
               gate=gate, gate_pass=gate_pass)
    json.dump(res, open(os.path.join(OUT, "wave1_stats.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "comparisons"}, indent=1))
    for k, c in cmp.items():
        if c:
            print(f"{k:45s} n={c['n']:2d} mean={c['mean_rel']*100:+.2f}% med={c['median_rel']*100:+.2f}% "
                  f"W/T/L={c['W']}/{c['T']}/{c['L']} p={c['p_one_sided']:.3g} worst={c['worst_rel']*100:+.1f}%")
    return res


if __name__ == "__main__":
    main()
