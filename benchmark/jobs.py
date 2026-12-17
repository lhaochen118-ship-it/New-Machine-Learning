"""Every queued run as a named chunk, so the work can be split across machines or chats (docs/RUNBOOK.md).

    python -m benchmark.jobs list                 # chunks, in priority order, with how many jobs are done
    python -m benchmark.jobs run CHUNK [--jobs 4] # run one chunk (resumes; skips jobs already ok in any result file)
    python -m benchmark.jobs run-all [--jobs 4]   # every chunk, in order

Each chunk writes its own file, so two machines never write the same file. Run one chunk on one machine at a time.
After a chunk: commit its file, then `python -m benchmark.reference` (Excel) or the round's eval script.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

from . import protocol as P

ROOT = P.ROOT
RES = os.path.join(ROOT, "benchmark", "results")
R11 = [l.strip() for l in open(os.path.join(RES, "round11", "datasets.txt")) if l.strip()]
DEV14 = list(P.DATASETS)
EXTRA21 = list(P.EXTRA)
EX20 = [d for d in EXTRA21 if d != "Bioresponse"]  # round 10 confirmation set (Bioresponse left out, see round10_plan)
MC6 = ["ba:splice", "ba:cardiotocography", "ba:predict_students_dropout_and_academic_success", "ba:sdss_17",
       "ba:otto_group_product_classification_challenge", "ba:covertype"]
ALL12 = ["Linear", "kNN", "SVM", "MLP", "DecisionTree", "RandomForest", "ExtraTrees", "XGBoost", "LightGBM",
         "CatBoost", "HistGB", "Dummy"]
R10 = "benchmark.plugins.round10_plugin:"


def _parts(xs, k):
    n = -(-len(xs) // k)
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def _chunks():
    C = []  # (name, purpose, env, algos, datasets, seeds, out, skip-done globs)
    s5, s3 = [0, 1, 2, 3, 4], [0, 1, 2]
    roc = {"BENCH_CLF_MAIN": "roc_auc"}
    r11_files = [os.path.join(RES, "round11", "*.jsonl")]
    # 1. reference table (Long, 2026-12-16): 12 baselines on every dataset
    for i, part in enumerate(_parts(R11, 4), 1):
        C.append((f"ref-r11-{i}", "bảng baseline, 38 bộ mới", roc, [a for a in ALL12 if a != "CatBoost"], part, s3,
                  os.path.join(RES, "round11", f"ref-r11-{i}.jsonl"), r11_files))
    C.append(("ref-r11-catboost", "bảng baseline, 38 bộ mới (CatBoost, đã chạy)", roc, ["CatBoost"], R11, s3,
              os.path.join(RES, "round11", "primary.jsonl"), r11_files))
    ref = [os.path.join(RES, "reference", "*.jsonl")]
    for i, part in enumerate(_parts(EXTRA21, 3), 1):
        C.append((f"ref-extra21-{i}", "bảng baseline, 21 bộ bổ sung", {},
                  ["Linear", "kNN", "SVM", "MLP", "DecisionTree", "RandomForest", "ExtraTrees", "HistGB", "Dummy"],
                  part, s5, os.path.join(RES, "reference", f"extra21-{i}.jsonl"), ref + [
                      os.path.join(RES, "reference", "extra21.jsonl")]))
    C.append(("ref-dev14", "bảng baseline, 14 bộ cũ (2 thuật toán mới)", {}, ["HistGB", "Dummy"], DEV14, s5,
              os.path.join(RES, "reference", "dev14.jsonl"), ref))
    C.append(("ref-mc6", "bảng baseline, 6 bộ nhiều lớp", {"BENCH_MULTICLASS": "1", "BENCH_CLF_MAIN": "accuracy"},
              ALL12, MC6, s3, os.path.join(RES, "reference", "multiclass6.jsonl"), ref))
    # 2. round 11 (docs/round11_plan.md, amendment 08:20)
    for i, part in enumerate(_parts(R11, 4), 1):
        C.append((f"r11-main-{i}", "vòng 11: STACK_GP_C64 và GRAFT_C64", roc, [R10 + "STACK_GP_C64", R10 + "GRAFT_C64"],
                  part, s3, os.path.join(RES, "round11", f"main-{i}.jsonl"), r11_files))
    # 3. round 10 leftovers (docs/round10_plan.md)
    r10 = lambda f: os.path.join(RES, "round10", f)  # noqa: E731
    C += [
        ("r10-fast2", "vòng 10: Wave 0 GRAFT_FAST2", {}, [R10 + "GRAFT_FAST2"],
         ["MagicTelescope", "pol", "eye_movements", "cpu_act", "elevators", "wine_quality"], s3, r10("wave0_fast2.jsonl"), []),
        ("r10-laplace2", "vòng 10: Wave 0 GRAFT_LAPLACE2", {}, [R10 + "GRAFT_LAPLACE2"],
         ["electricity", "MagicTelescope", "house_16H", "pol", "credit", "eye_movements", "california"], s3,
         r10("wave0_laplace2.jsonl"), []),
        ("r10-confirm-lgbm", "vòng 10: xác nhận GRAFT_LGBM", {}, [R10 + "GRAFT_LGBM"], EX20, s3, r10("confirm_lgbm.jsonl"), []),
        ("r10-confirm-loogeo", "vòng 10: xác nhận GRAFT_LOOGEO", {}, [R10 + "GRAFT_LOOGEO"], EX20, s3,
         r10("confirm_loogeo.jsonl"), []),
        ("r10-confirm-bf", "vòng 10: xác nhận GRAFT_BF", {}, [R10 + "GRAFT_BF"], EX20, s3, r10("confirm_bf.jsonl"), []),
        ("r10-confirm-xgbfix", "vòng 10: xác nhận GRAFT_XGB_FIX", {}, [R10 + "GRAFT_XGB_FIX"], EX20, s3,
         r10("confirm_xgbfix.jsonl"), []),
        ("r10-ablation", "vòng 10: hướng 0d (STACK_GP, nhân RBF, nhân Laplace)", {},
         [R10 + "STACK_GP", R10 + "GRAFT_RBF", R10 + "GRAFT_LAPARD"], EX20, s3, r10("d0de_ablation_stack.jsonl"), []),
        ("r10-gpboost", "vòng 10: hướng 0c GPBoost (giới hạn 4 giờ)", {}, [R10 + "GPBoost"],
         ["MagicTelescope", "pol", "eye_movements", "cpu_act", "elevators", "wine_quality"], [0], r10("d0c_gpboost.jsonl"), []),
    ]
    return C


SPECIAL = {  # chunks that are not a plain benchmark.run
    "r10-rs100": ("vòng 10: hướng 0a CatBoost tìm ngẫu nhiên 100 cấu hình",
                  [sys.executable, "experiments/round10_catboost_rs.py", "--datasets", ",".join(EX20), "--seeds",
                   "0,1,2,3,4", "--out", os.path.join(RES, "round10", "d0a_catboost_rs100.jsonl")],
                  os.path.join(RES, "round10", "d0a_catboost_rs100.jsonl"), len(EX20) * 5),
}
# datasets, seeds and env of each special chunk (used by run_chunk and benchmark/kaggle_batch.py)
SPECIAL_META = {"r10-rs100": dict(datasets=EX20, seeds=[0, 1, 2, 3, 4], env={})}
# round 11 equal-budget check (docs/round10_11_reassessment.md): CatBoost with 100 random configs on the 38 sets
for _i, _part in enumerate(_parts(R11, 4), 1):
    _out = os.path.join(RES, "round11", f"rs100-{_i}.jsonl")
    SPECIAL[f"r11-rs100-{_i}"] = ("vòng 11: CatBoost tìm ngẫu nhiên 100 cấu hình (so ngang ngân sách)",
                                  [sys.executable, "experiments/round10_catboost_rs.py", "--datasets", ",".join(_part),
                                   "--seeds", "0,1,2", "--out", _out], _out, len(_part) * 3)
    SPECIAL_META[f"r11-rs100-{_i}"] = dict(datasets=_part, seeds=[0, 1, 2], env={"BENCH_CLF_MAIN": "roc_auc"})


def _done(files, key_algo=True):
    d = set()
    for pat in files:
        for f in glob.glob(pat):
            for line in open(f):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status") == "ok":
                    d.add((r["dataset"], r.get("algorithm_spec", r["algorithm"]), r["seed"]))
    return d


def status():
    rows = []
    for name, purpose, env, algos, ds, seeds, out, skip in _chunks():
        done = _done([out] + skip)
        tot = len(algos) * len(ds) * len(seeds)
        n = sum((d, a, s) in done for a in algos for d in ds for s in seeds)
        rows.append((name, n, tot, purpose))
    for name, (purpose, _, out, tot) in SPECIAL.items():
        n = len(_done([out]))
        rows.append((name, min(n, tot), tot, purpose))
    return rows


def run_chunk(name, jobs):
    for c in _chunks():
        if c[0] == name:
            _, _, env, algos, ds, seeds, out, skip = c
            cmd = [sys.executable, "-m", "benchmark.run", "--algos", ",".join(algos), "--datasets", ",".join(ds),
                   "--seeds", ",".join(map(str, seeds)), "--jobs", str(jobs), "--out", out]
            if skip:
                cmd += ["--skip-done-in", ",".join(skip)]
            break
    else:
        if name not in SPECIAL:
            raise SystemExit(f"unknown chunk {name}; see `python -m benchmark.jobs list`")
        env, cmd = SPECIAL_META[name]["env"], SPECIAL[name][1] + ["--jobs", str(jobs)]
    print("+", " ".join(f"{k}={v}" for k, v in env.items()), " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT, env={**os.environ, **env})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "run-all"])
    ap.add_argument("chunk", nargs="?")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for name, n, tot, purpose in status():
            print(f"{name:22s} {n:5d}/{tot:<5d} {'xong' if n >= tot else '':5s} {purpose}")
    elif a.cmd == "run":
        sys.exit(run_chunk(a.chunk, a.jobs))
    else:
        for name, n, tot, _ in status():
            if n < tot:
                run_chunk(name, a.jobs)


if __name__ == "__main__":
    main()
