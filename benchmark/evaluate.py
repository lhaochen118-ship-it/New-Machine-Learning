"""Stage 5: evaluate a NEW algorithm against the stored baselines, without re-running them.

    python -m benchmark.evaluate --algo benchmark.plugins.pst_plugin:PST
    python -m benchmark.evaluate --algo mypkg.mymod:ALGO --name MyAlgo --datasets pol,credit --seeds 0,1

Steps: (1) run the new algorithm on the 14 datasets with exactly the benchmark protocol (same data files,
splits, seeds, 8-configuration budget, validation selection, metrics) — resumable; (2) load the 10 baselines
from the stored results (the .jsonl or the Raw_Runs sheet of the Excel file); (3) check compatibility
(benchmark version, data hashes, seeds); (4) compare and write an Excel file + a Markdown report.
Use --compare-only to skip step (1) when the new algorithm's results already exist.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from . import protocol as P
from .aggregate import read_runs, summarize

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASELINE = os.path.join(HERE, "results", "baselines_v1.0.jsonl")


def error_of(task, value):
    """Error used for relative improvement: 1 - accuracy (clf) or 1 - R² (reg, = MSE / Var(y_test))."""
    return 1.0 - value


def compare(new_runs: pd.DataFrame, base_runs: pd.DataFrame, name: str):
    """Return dict of DataFrames: per_dataset, vs_baseline, per_seed, overall (dict)."""
    bad = set(base_runs["benchmark_version"].astype(str)) | set(new_runs["benchmark_version"].astype(str))
    if bad != {P.BENCHMARK_VERSION}:
        raise RuntimeError(f"Benchmark versions differ: {bad}; re-run the baselines for this protocol version.")
    new_runs = new_runs.assign(algorithm=name)
    S_base = summarize(base_runs)
    S_new = summarize(new_runs)
    baselines = sorted(S_base["algorithm"].unique())
    datasets = [d for d in P.DATASETS if d in set(S_new["dataset"])]
    per_ds, per_seed = [], []
    for ds in datasets:
        task = P.DATASETS[ds][0]
        m = P.MAIN[task]
        n = S_new[S_new.dataset == ds].iloc[0]
        b = S_base[S_base.dataset == ds].set_index("algorithm")
        hib = P.HIGHER_IS_BETTER[m]
        allv = pd.concat([b[f"{m}_mean"], pd.Series({name: n[f"{m}_mean"]})])
        rank = int(allv.rank(ascending=not hib, method="min")[name])
        best_al = b[f"{m}_mean"].idxmax() if hib else b[f"{m}_mean"].idxmin()
        bv, nv = b.loc[best_al, f"{m}_mean"], n[f"{m}_mean"]
        row = {"Dataset": ds, "Task": "Classification" if task == "clf" else "Regression", "Metric": P.METRIC_LABEL[m],
               f"{name} Mean": nv, f"{name} Std": n[f"{m}_std"], "Rank among 11": rank,
               "Best baseline": best_al, "Best baseline Mean": bv, "Best baseline Std": b.loc[best_al, f"{m}_std"],
               "Δ vs best baseline": nv - bv,
               "Relative error change vs best (%)": 100 * (error_of(task, nv) - error_of(task, bv)) / error_of(task, bv),
               f"Beats best baseline": bool(P.better(m, nv, bv)),
               "Baselines beaten (of 10)": int(sum(P.better(m, nv, v) for v in b[f"{m}_mean"])),
               f"{name} train time (s)": n["train_time_s"], "Best baseline train time (s)": b.loc[best_al, "train_time_s"],
               f"{name} predict time (s)": n["predict_time_s"],
               "Best baseline predict time (s)": b.loc[best_al, "predict_time_s"],
               f"{name} seeds OK": f"{int(n.n_seeds_ok)}/{int(n.n_seeds_ok + n.n_seeds_error)}"}
        for al in baselines:
            row[f"Δ vs {al}"] = nv - b.loc[al, f"{m}_mean"]
        per_ds.append(row)
        # per-seed paired comparison against every baseline
        nr = new_runs[(new_runs.dataset == ds) & (new_runs.status == "ok")].set_index("seed")[f"test_{m}"]
        for al in baselines:
            br = base_runs[(base_runs.dataset == ds) & (base_runs.algorithm == al) &
                           (base_runs.status == "ok")].set_index("seed")[f"test_{m}"]
            for s in sorted(set(nr.index) & set(br.index)):
                per_seed.append({"Dataset": ds, "Baseline": al, "Seed": int(s), name: nr[s], "Baseline score": br[s],
                                 "Δ": nr[s] - br[s], "Win": bool(P.better(m, nr[s], br[s]))})
    D = pd.DataFrame(per_ds)
    Q = pd.DataFrame(per_seed)
    vs = []
    for al in baselines:
        nv = np.array([S_new[(S_new.dataset == d)].iloc[0][f"{P.MAIN[P.DATASETS[d][0]]}_mean"] for d in datasets])
        bv = np.array([S_base[(S_base.dataset == d) & (S_base.algorithm == al)].iloc[0][f"{P.MAIN[P.DATASETS[d][0]]}_mean"]
                       for d in datasets])
        # both main metrics (accuracy, R²) are higher-is-better; error = 1 - metric
        assert all(P.HIGHER_IS_BETTER[P.MAIN[P.DATASETS[d][0]]] for d in datasets)
        rel = 100 * ((1 - nv) - (1 - bv)) / (1 - bv)  # negative = new algorithm has lower error
        wins = int(np.sum(nv > bv))
        try:
            p = float(wilcoxon(nv, bv).pvalue) if len(nv) >= 5 and np.any(nv != bv) else np.nan
        except ValueError:
            p = np.nan
        qs = Q[Q.Baseline == al]
        vs.append({"Baseline": al, f"{name} wins (datasets)": f"{wins}/{len(datasets)}", "Wins": wins,
                   "Losses": int(np.sum(nv < bv)), "Mean Δ main metric": float(np.mean(nv - bv)),
                   "Mean relative error change (%)": float(np.mean(rel)),
                   "Median relative error change (%)": float(np.median(rel)),
                   "Seed-level win rate": float(qs["Win"].mean()) if len(qs) else np.nan,
                   "Wilcoxon p (two-sided, 14 datasets)": p})
    V = pd.DataFrame(vs).sort_values("Wins", ascending=False)
    overall = {
        "algorithm": name, "datasets": len(datasets),
        "mean_rank_among_11": float(D["Rank among 11"].mean()),
        "rank_1_count": int((D["Rank among 11"] == 1).sum()),
        "beats_best_baseline": int(D["Beats best baseline"].sum()),
        "mean_rel_error_change_vs_best_pct": float(D["Relative error change vs best (%)"].mean()),
        "mean_std_over_seeds_new": float(D[f"{name} Std"].mean()),
        "mean_std_over_seeds_best_baseline": float(D["Best baseline Std"].mean()),
        "median_train_time_ratio_vs_best": float(np.median(D[f"{name} train time (s)"] / D["Best baseline train time (s)"])),
        "median_predict_time_ratio_vs_best": float(np.median(D[f"{name} predict time (s)"] /
                                                            D["Best baseline predict time (s)"])),
        "complete": len(datasets) == len(P.DATASETS) and bool((S_new.status == "OK").all()),
    }
    # overall ranking of all 11 algorithms
    allS = pd.concat([S_base, S_new], ignore_index=True)
    allS["rank11"] = np.nan
    for ds, g in allS[allS.dataset.isin(datasets)].groupby("dataset"):
        m = P.MAIN[P.DATASETS[ds][0]]
        allS.loc[g.index, "rank11"] = g[f"{m}_mean"].rank(ascending=not P.HIGHER_IS_BETTER[m], method="min")
    R = (allS[allS.dataset.isin(datasets)].groupby("algorithm")
         .agg(**{"Mean rank (of 11)": ("rank11", "mean"), "Wins": ("rank11", lambda r: int((r == 1).sum()))})
         .sort_values("Mean rank (of 11)").reset_index())
    return {"per_dataset": D, "vs_baseline": V, "per_seed": Q, "ranking": R, "overall": overall}


def write_outputs(res, name, out_dir):
    from .excel import table_sheet
    from openpyxl import Workbook
    from openpyxl.styles import Font
    os.makedirs(out_dir, exist_ok=True)
    o = res["overall"]
    wb = Workbook()
    ws = wb.active
    ws.title = "Overview"
    lines = [f"So sánh {name} với 10 baseline đã lưu — benchmark v{P.BENCHMARK_VERSION}",
             f"Số bộ dữ liệu: {o['datasets']}/14{'' if o['complete'] else ' (CHƯA ĐỦ — kết quả tạm)'}",
             f"Hạng trung bình trong 11 thuật toán: {o['mean_rank_among_11']:.2f}",
             f"Số bộ đứng hạng 1: {o['rank_1_count']}; số bộ thắng baseline tốt nhất: {o['beats_best_baseline']}",
             f"Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: "
             f"{o['mean_rel_error_change_vs_best_pct']:+.2f}% (âm = tốt hơn)",
             f"Độ lệch chuẩn trung bình qua seed: {name} {o['mean_std_over_seeds_new']:.4f}, "
             f"baseline tốt nhất {o['mean_std_over_seeds_best_baseline']:.4f}",
             f"Thời gian train (trung vị, so với baseline tốt nhất): ×{o['median_train_time_ratio_vs_best']:.2f}; "
             f"thời gian dự đoán: ×{o['median_predict_time_ratio_vs_best']:.2f}",
             "Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric "
             "chính đều càng cao càng tốt)."]
    for i, t in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=t).font = Font(bold=(i == 1), size=13 if i == 1 else 11)
    ws.column_dimensions["A"].width = 120
    table_sheet(wb, "Per_dataset", res["per_dataset"])
    table_sheet(wb, "Vs_baselines", res["vs_baseline"])
    table_sheet(wb, "Ranking_11", res["ranking"], number_format="0.00")
    table_sheet(wb, "Per_seed", res["per_seed"], number_format="0.000000")
    xp = os.path.join(out_dir, f"compare_{name}.xlsx")
    wb.save(xp)
    D, V, R = res["per_dataset"], res["vs_baseline"], res["ranking"]
    md = [f"# {name} so với benchmark v{P.BENCHMARK_VERSION}", "",
          *[f"- {t}" for t in lines[1:]], "",
          "## Từng bộ dữ liệu", "",
          "| Dataset | Metric | " + name + " | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |",
          "|---|---|---:|---:|---|---:|---:|---:|"]
    for _, r in D.iterrows():
        md.append(f"| {r.Dataset} | {r.Metric} | {r[f'{name} Mean']:.4f} ± {r[f'{name} Std']:.4f} | "
                  f"{r['Rank among 11']} | {r['Best baseline']} | {r['Best baseline Mean']:.4f} | "
                  f"{r['Δ vs best baseline']:+.4f} | {r['Relative error change vs best (%)']:+.2f}% |")
    md += ["", "## So với từng baseline", "",
           "| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |",
           "|---|---:|---:|---:|---:|---:|"]
    for _, r in V.iterrows():
        md.append(f"| {r.Baseline} | {r[f'{name} wins (datasets)']} | {r['Mean Δ main metric']:+.4f} | "
                  f"{r['Mean relative error change (%)']:+.2f}% | {r['Seed-level win rate']:.2f} | "
                  f"{r['Wilcoxon p (two-sided, 14 datasets)']:.4f} |")
    md += ["", "## Xếp hạng 11 thuật toán", "", "| Thuật toán | Hạng TB | Số lần hạng 1 |", "|---|---:|---:|"]
    md += [f"| {r.algorithm} | {r['Mean rank (of 11)']:.2f} | {r.Wins} |" for _, r in R.iterrows()]
    mp = os.path.join(out_dir, f"compare_{name}.md")
    open(mp, "w").write("\n".join(md) + "\n")
    json.dump(o, open(os.path.join(out_dir, f"compare_{name}_overall.json"), "w"), indent=2)
    return xp, mp


def main(argv=None):
    from . import run as runner
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, help="module.path:ATTRIBUTE of an Algorithm, or a registered name")
    ap.add_argument("--name", default=None, help="display name (default: the Algorithm's name)")
    ap.add_argument("--baseline", default=DEFAULT_BASELINE, help=".jsonl or the benchmark .xlsx (Raw_Runs)")
    ap.add_argument("--datasets", default=",".join(P.DATASETS))
    ap.add_argument("--seeds", default=",".join(map(str, P.SEEDS)))
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results", "new_algorithms"))
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args(argv)
    from .registry import get
    algo = get(a.algo)
    name = a.name or algo.name
    runs_path = os.path.join(a.out_dir, f"{name}.jsonl")
    if not a.compare_only:
        runner.main(["--algos", a.algo, "--datasets", a.datasets, "--seeds", a.seeds, "--jobs", str(a.jobs),
                     "--out", runs_path])
    new = read_runs(runs_path)
    new = new[new.dataset.isin(a.datasets.split(",")) & new.seed.isin([int(s) for s in a.seeds.split(",")])]
    base = read_runs(a.baseline)
    base = base[base.seed.isin(new.seed.unique())]
    res = compare(new, base, name)
    xp, mp = write_outputs(res, name, a.out_dir)
    print(open(mp).read())
    print("wrote", xp, mp)


if __name__ == "__main__":
    main()
