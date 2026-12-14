"""Check the benchmark workbook against the raw results, recomputing everything independently of aggregate.py.

    python -m benchmark.verify_excel
"""
from __future__ import annotations

import argparse
import json
import os
import statistics

import openpyxl

from . import protocol as P

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "results", "baselines_v1.0.jsonl"))
    ap.add_argument("--xlsx", default=os.path.join(HERE, "results", "ML_Benchmark_14_Datasets.xlsx"))
    ap.add_argument("--n-algos", type=int, default=10, help="algorithm rows expected on each dataset sheet")
    a = ap.parse_args(argv)
    raw = {}
    for line in open(a.runs):
        r = json.loads(line)
        if r["status"] == "ok":
            raw.setdefault((r["dataset"], r["algorithm"]), []).append(r)
    wb = openpyxl.load_workbook(a.xlsx)
    problems, checked = [], 0
    missing = [d for d in P.DATASETS if d not in wb.sheetnames]
    if missing or "Summary" not in wb.sheetnames:
        problems.append(f"missing sheets: {missing + ([] if 'Summary' in wb.sheetnames else ['Summary'])}")
    for ds in P.DATASETS:
        if ds not in wb.sheetnames:
            continue
        ws = wb[ds]
        head = [c.value for c in ws[1]]
        task = P.DATASETS[ds][0]
        rows = {}
        for row in ws.iter_rows(min_row=2, values_only=True):
            if row[1] is None or row[0] is None or not isinstance(row[0], (int, float)):
                break
            rows[row[1]] = dict(zip(head, row))
        if len(rows) != a.n_algos:
            problems.append(f"{ds}: {len(rows)} algorithm rows, expected {a.n_algos}")
        for al, rec in rows.items():
            runs = raw.get((ds, al), [])
            if len(runs) != len(P.SEEDS):
                problems.append(f"{ds}/{al}: {len(runs)} raw runs")
            for m in P.METRICS[task]:
                col = next(h for h in head if h and h.startswith((f"Main metric: {P.METRIC_LABEL[m]} ",
                                                                   f"{P.METRIC_LABEL[m]} ")) and h.endswith("(Mean)"))
                vals = [r.get(f"test_{m}") for r in runs if r.get(f"test_{m}") is not None and r[f"test_{m}"] == r[f"test_{m}"]]
                exp = statistics.fmean(vals) if vals else None
                got = rec[col]
                checked += 1
                if (exp is None) != (got is None) or (exp is not None and abs(exp - got) > 1e-12):
                    problems.append(f"{ds}/{al}/{m}: excel {got} vs raw {exp}")
                sc = col.replace("(Mean)", "").replace("Main metric: ", "").replace(" ↑", "").replace(" ↓", "").strip() + " Std"
                if len(vals) > 1:
                    checked += 1
                    if abs(statistics.stdev(vals) - rec[sc]) > 1e-12:
                        problems.append(f"{ds}/{al}/{m} std mismatch")
        # rank 1 must be the best main-metric mean
        m = P.MAIN[task]
        best = max(raw[(ds, al)] and statistics.fmean(r[f"test_{m}"] for r in raw[(ds, al)]) for al in rows)
        top = [al for al, rec in rows.items() if rec["Rank"] == 1]
        exp_top = [al for al in rows if statistics.fmean(r[f"test_{m}"] for r in raw[(ds, al)]) == best]
        if sorted(top) != sorted(exp_top):
            problems.append(f"{ds}: rank-1 {top} but best is {exp_top}")
    n_raw = sum(1 for _ in wb["Raw_Runs"].iter_rows(min_row=2)) if "Raw_Runs" in wb.sheetnames else 0
    if n_raw != sum(1 for _ in open(a.runs)):
        problems.append(f"Raw_Runs has {n_raw} rows, jsonl has {sum(1 for _ in open(a.runs))}")
    print(f"sheets: {wb.sheetnames}")
    print(f"checked {checked} values; problems: {len(problems)}")
    for p in problems:
        print(" -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
