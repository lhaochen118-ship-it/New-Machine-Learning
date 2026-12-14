"""Compare several new algorithms with the stored baselines (no baseline rerun) and build one workbook with all of
them side by side.

    python -m benchmark.new_algorithms_report \
        --runs benchmark/results/new_algorithms/round4_runs.jsonl \
        --plugins benchmark.plugins.ega_plugin:EGA,benchmark.plugins.mcx_plugin:MCX,benchmark.plugins.wos_plugin:WOS \
        --also benchmark/results/new_algorithms/PST.jsonl:benchmark.plugins.pst_plugin:PST

Writes, in the runs file's folder: <NAME>.jsonl and compare_<NAME>.{md,xlsx,_overall.json} for each new algorithm,
all_algorithms_v1.0.jsonl, overview.md, and ML_Benchmark_14_Datasets_new_algorithms.xlsx (baselines + new
algorithms, same layout as the baseline workbook). The baseline workbook itself is left as it is.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from . import protocol as P
from .aggregate import leaderboard, read_runs, summarize
from .evaluate import compare, write_outputs
from .registry import get

HERE = os.path.dirname(os.path.abspath(__file__))


def _md(df):
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    out = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    out += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="jsonl with the new algorithms' runs (may hold several)")
    ap.add_argument("--plugins", required=True, help="comma list of module:ATTR for the algorithms in --runs")
    ap.add_argument("--also", default="", help="comma list of path.jsonl:module:ATTR, other new algorithms to show")
    ap.add_argument("--baseline", default=os.path.join(HERE, "results", "baselines_v1.0.jsonl"))
    a = ap.parse_args(argv)
    out_dir = os.path.dirname(os.path.abspath(a.runs))
    base = read_runs(a.baseline)
    new_runs = read_runs(a.runs)
    algos, frames, overall = [], [], {}
    for spec in a.plugins.split(","):
        al = get(spec)
        algos.append(al)
        r = new_runs[new_runs.algorithm == al.name]
        with open(os.path.join(out_dir, f"{al.name}.jsonl"), "w") as fh:
            for rec in r.to_dict("records"):
                fh.write(json.dumps({k: v for k, v in rec.items() if not (isinstance(v, float) and np.isnan(v))},
                                    default=str) + "\n")
        frames.append(r)
    for item in filter(None, a.also.split(",")):
        path, spec = item.split(":", 1)
        al = get(spec)
        algos.append(al)
        frames.append(read_runs(path))
    for al, r in zip(algos, frames):
        res = compare(r, base[base.seed.isin(r.seed.unique())], al.name)
        write_outputs(res, al.name, out_dir)
        overall[al.name] = res["overall"]
    allr = pd.concat([base] + frames, ignore_index=True)
    all_path = os.path.join(out_dir, "all_algorithms_v1.0.jsonl")
    with open(all_path, "w") as fh:
        for rec in allr.to_dict("records"):
            fh.write(json.dumps({k: v for k, v in rec.items()
                                 if not (isinstance(v, float) and np.isnan(v))}, default=str) + "\n")
    S = summarize(allr)
    L = leaderboard(S)
    names = [al.name for al in algos]
    from .excel import build
    xlsx = os.path.join(out_dir, "ML_Benchmark_14_Datasets_new_algorithms.xlsx")
    build(all_path, xlsx, extra_algos=algos, extra_readme=[
        (f"Sổ này gồm 10 baseline và {len(names)} thuật toán mới ({', '.join(names)}), cùng giao thức; baseline lấy "
         "nguyên từ kết quả đã lưu, không chạy lại. Sổ baseline gốc là ML_Benchmark_14_Datasets.xlsx.", False)])
    # overview.md: per-dataset main metric and overall ranks
    lines = ["# Thuật toán mới so với 10 baseline\n",
             "Điểm chính (Accuracy với phân loại, R² với hồi quy), trung bình 5 seed trên test. "
             "Hạng tính trong toàn bộ " + str(L.shape[0]) + " thuật toán.\n",
             "| Bộ dữ liệu | Baseline tốt nhất | " + " | ".join(names) + " |",
             "|---|---|" + "---|" * len(names)]
    for ds in P.DATASETS:
        g = S[S.dataset == ds]
        m = P.MAIN[P.DATASETS[ds][0]]
        gb = g[~g.algorithm.isin(names)].sort_values(f"{m}_mean", ascending=False).iloc[0]
        cells = []
        for n in names:
            row = g[g.algorithm == n].iloc[0]
            cells.append(f"{row[f'{m}_mean']:.4f} (hạng {int(row['rank'])})")
        lines.append(f"| {ds} | {gb.algorithm} {gb[f'{m}_mean']:.4f} | " + " | ".join(cells) + " |")
    lines += ["", "## Xếp hạng chung", "", _md(L), ""]
    with open(os.path.join(out_dir, "overview.md"), "w") as fh:
        fh.write("\n".join(lines))
    with open(os.path.join(out_dir, "overview_overall.json"), "w") as fh:
        json.dump(overall, fh, indent=1, default=str)
    print("\n".join(lines))
    print("wrote", xlsx)


if __name__ == "__main__":
    main()
