"""Reference table of the 12 baselines on every dataset on hand (asked by Long, 2026-12-16).

    python -m benchmark.reference                 # rebuild benchmark/results/reference/Baseline_Reference.xlsx
    python -m benchmark.reference compare FILE.jsonl ALGO   # rank a new algorithm against the table

A new algorithm is comparable to this table only when it is run with the same protocol as the dataset's group
(GROUPS below: split, seeds, main metric, environment variables), through `python -m benchmark.run`.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from . import protocol as P

ROOT = P.ROOT
RES = os.path.join(ROOT, "benchmark", "results")
OUT_DIR = os.path.join(RES, "reference")
ALGOS = ["Linear", "kNN", "SVM", "MLP", "DecisionTree", "RandomForest", "ExtraTrees", "XGBoost", "LightGBM",
         "CatBoost", "HistGB", "Dummy"]


def _r11():
    return [l.strip() for l in open(os.path.join(RES, "round11", "datasets.txt")) if l.strip()]


MC6 = ["ba:splice", "ba:cardiotocography", "ba:predict_students_dropout_and_academic_success", "ba:sdss_17",
       "ba:otto_group_product_classification_challenge", "ba:covertype"]

GROUPS = {
    "DEV14": dict(
        datasets=lambda: list(P.DATASETS), seeds=[0, 1, 2, 3, 4], clf_main="accuracy",
        env="BENCH_DATA=<thư mục Grinsztajn> (không cần biến nào khác)",
        split="v1.0: chia ngẫu nhiên (phân tầng với phân loại), train = min(5000, 60%), validation = min(2500, 20%), "
              "test = min(5000, phần còn lại), seed = random_state.",
        source="inria-soda/tabular-benchmark (Grinsztajn và cộng sự 2022), clf_num / reg_num",
        files=["baselines_v1.0.jsonl", "reference/*.jsonl"]),
    "EXTRA21": dict(
        datasets=lambda: list(P.EXTRA), seeds=[0, 1, 2, 3, 4], clf_main="accuracy",
        env="BENCH_DATA=<thư mục Grinsztajn>",
        split="v1.0 như DEV14.",
        source="inria-soda/tabular-benchmark (Grinsztajn và cộng sự 2022), 21 bộ bổ sung",
        files=["../ega_study/results/extended.jsonl", "reference/*.jsonl"]),
    "R11": dict(
        datasets=_r11, seeds=[0, 1, 2], clf_main="roc_auc",
        env="BENCH_DATA=<thư mục Grinsztajn> BENCH_CLF_MAIN=roc_auc",
        split="benchmark/beyond.py: bộ BeyondArena dùng split chính thức (repeat = seed, fold 0; bộ chỉ có 1 repeat "
              "dùng fold = seed); validation = 20% train (mới nhất nếu có cột thời gian, nguyên nhóm nếu có cột nhóm, "
              "phân tầng nếu không); trần train 5000 / validation 2500 / test 5000. Bộ gc: dùng chia ngẫu nhiên v1.0.",
        source="tabular_data/ trên nhánh main (BeyondArena và Grinsztajn categorical), xem AUDIT.md",
        files=["round11/*.jsonl"]),
    "MC6": dict(
        datasets=lambda: MC6, seeds=[0, 1, 2], clf_main="accuracy",
        env="BENCH_DATA=<thư mục Grinsztajn> BENCH_MULTICLASS=1 BENCH_CLF_MAIN=accuracy",
        split="Như R11 (split chính thức BeyondArena). Phân loại nhiều lớp: chỉ số chính accuracy; ROC-AUC là "
              "macro one-vs-rest (để trống với SVM vì không có xác suất); F1 / precision / recall là macro.",
        source="tabular_data/ trên nhánh main (BeyondArena, bộ nhiều lớp)",
        files=["reference/*.jsonl"]),
}
HIGHER = {"accuracy": True, "roc_auc": True, "r2": True}
EXTRA_METRICS = {"clf": ["accuracy", "roc_auc", "f1", "log_loss"], "reg": ["r2", "rmse", "mae"]}


def group_of(ds):
    for g, v in GROUPS.items():
        if ds in v["datasets"]():
            return g
    return None


def load_rows():
    """rows[(dataset, algorithm, seed)] = record, only ok runs of the 12 baselines under each group's protocol."""
    rows = {}
    for g, v in GROUPS.items():
        dss = set(v["datasets"]())
        paths = sorted({p for f in v["files"] for p in glob.glob(os.path.normpath(os.path.join(RES, f)))})
        for p in paths:
            for line in open(p):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut short by a killed run
                    continue
                if r.get("status") != "ok" or r["dataset"] not in dss or r["algorithm"] not in ALGOS:
                    continue
                if r.get("benchmark_version", "1.0") != "1.0" or r["seed"] not in v["seeds"]:
                    continue
                want = v["clf_main"] if r["task"] == "clf" else "r2"
                if r["main_metric"] != want:
                    continue
                rows[(r["dataset"], r["algorithm"], r["seed"])] = r
    return rows


def summarise(rows):
    """Per dataset: task, group, sizes and per-algorithm statistics of the main test metric over seeds."""
    by = defaultdict(lambda: defaultdict(list))
    for (ds, a, s), r in rows.items():
        by[ds][a].append(r)
    out = {}
    for ds, algos in by.items():
        any_r = next(iter(next(iter(algos.values()))))
        g = group_of(ds)
        main = any_r["main_metric"]
        stats = {}
        for a, rs in algos.items():
            rs = sorted(rs, key=lambda r: r["seed"])
            vals = np.array([r[f"test_{main}"] for r in rs], float)
            st = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                  "seeds": [r["seed"] for r in rs], "per_seed": vals.tolist(),
                  "train_time_s": float(np.mean([r["train_time_s"] for r in rs])),
                  "best_cfg": [r["best_cfg_index"] for r in rs]}
            for m in EXTRA_METRICS[any_r["task"]]:
                xs = [r.get(f"test_{m}") for r in rs]
                xs = [x for x in xs if x is not None and np.isfinite(x)]
                st[m] = float(np.mean(xs)) if xs else None
            stats[a] = st
        order = sorted(stats, key=lambda a: -stats[a]["mean"] if HIGHER.get(main, True) else stats[a]["mean"])
        for i, a in enumerate(order):
            stats[a]["rank"] = i + 1
        out[ds] = dict(group=g, task=any_r["task"], main=main, n_train=any_r["n_train"], n_val=any_r["n_val"],
                       n_test=any_r["n_test"], n_features=any_r["n_features"], order=order, stats=stats)
    return out


def _sheet_name(ds, used):
    base = ds.split(":")[-1].split("/")[-1]
    base = "".join(c for c in base if c not in '[]:*?/\\')[:31]
    name, k = base, 2
    while name.lower() in used:
        suf = f"_{k}"
        name, k = base[:31 - len(suf)] + suf, k + 1
    used.add(name.lower())
    return name


def build_excel(path=None):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    rows = load_rows()
    S = summarise(rows)
    path = path or os.path.join(OUT_DIR, "Baseline_Reference.xlsx")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb = Workbook()
    bold, wrap = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    best_fill = PatternFill("solid", fgColor="C6EFCE")
    head_fill = PatternFill("solid", fgColor="DDEBF7")

    def widths(ws, w):
        for i, x in enumerate(w, 1):
            ws.column_dimensions[get_column_letter(i)].width = x

    # README
    ws = wb.active
    ws.title = "README"
    lines = [
        "Bảng tham chiếu baseline: 12 thuật toán trên mọi bộ dữ liệu đang có. Mỗi bộ một trang.",
        "Cách dùng: chạy thuật toán mới bằng `python -m benchmark.run` với đúng giao thức của nhóm (bảng dưới), rồi "
        "`python -m benchmark.reference compare <file.jsonl> <tên thuật toán>` để xếp hạng nó so với bảng này.",
        "Mỗi thuật toán có 8 cấu hình; chọn cấu hình theo chỉ số chính trên validation, chấm một lần trên test. "
        "Điểm trong bảng là trung bình trên test qua các seed của nhóm; std là độ lệch chuẩn mẫu giữa các seed.",
        "Chỉ số chính: R² với hồi quy; accuracy hoặc ROC-AUC với phân loại tuỳ nhóm. Cao hơn là tốt hơn.",
        "Ô 'Đủ seed' = số seed đã chạy / số seed của nhóm. Bộ chưa đủ seed hoặc thiếu thuật toán thì chưa nên dùng để so.",
        f"Thuật toán: {', '.join(ALGOS)}. Dummy là dự báo hằng số (mốc dưới).",
        "Nguồn mã: nhánh graft của repo New-Machine-Learning (benchmark/protocol.py, benchmark/beyond.py, "
        "benchmark/baselines.py, benchmark/reference.py).",
    ]
    for i, t in enumerate(lines, 1):
        ws.cell(i, 1, t).alignment = wrap
    r0 = len(lines) + 2
    hdr = ["Nhóm", "Số bộ", "Seed", "Chỉ số chính (phân loại / hồi quy)", "Biến môi trường khi chạy", "Cách chia",
           "Nguồn dữ liệu"]
    for j, h in enumerate(hdr, 1):
        c = ws.cell(r0, j, h)
        c.font, c.fill = bold, head_fill
    for i, (g, v) in enumerate(GROUPS.items(), 1):
        vals = [g, len(v["datasets"]()), ", ".join(map(str, v["seeds"])), f"{v['clf_main']} / r2", v["env"],
                v["split"], v["source"]]
        for j, x in enumerate(vals, 1):
            ws.cell(r0 + i, j, x).alignment = wrap
    widths(ws, [110, 8, 14, 22, 40, 70, 40])

    # Summary
    ws = wb.create_sheet("Summary")
    hdr = ["Dataset", "Trang", "Nhóm", "Task", "Chỉ số", "Train", "Đặc trưng", "Tốt nhất", "Điểm", "Thứ hai",
           "Điểm 2", "CatBoost", "Dummy", "Số thuật toán", "Đủ seed"]
    for j, h in enumerate(hdr, 1):
        c = ws.cell(1, j, h)
        c.font, c.fill = bold, head_fill
    used = {"readme", "summary", "raw_runs"}
    sheet_of = {}
    order_ds = [d for g in GROUPS.values() for d in g["datasets"]()]
    for i, ds in enumerate([d for d in order_ds if d in S], 2):
        s = S[ds]
        sheet_of[ds] = _sheet_name(ds, used)
        st, o = s["stats"], s["order"]
        nseed = len(GROUPS[s["group"]]["seeds"])
        full = sum(len(st[a]["seeds"]) == nseed for a in st)
        vals = [ds, sheet_of[ds], s["group"], s["task"], s["main"], s["n_train"], s["n_features"], o[0],
                st[o[0]]["mean"], o[1] if len(o) > 1 else None, st[o[1]]["mean"] if len(o) > 1 else None,
                st.get("CatBoost", {}).get("mean"), st.get("Dummy", {}).get("mean"), f"{len(st)}/{len(ALGOS)}",
                f"{full}/{len(st)} thuật toán đủ {nseed}"]
        for j, x in enumerate(vals, 1):
            c = ws.cell(i, j, x)
            if isinstance(x, float):
                c.number_format = "0.0000"
        ws.cell(i, 2).hyperlink = f"#'{sheet_of[ds]}'!A1"
    ws.freeze_panes = "B2"
    widths(ws, [44, 26, 9, 6, 9, 7, 9, 13, 8, 13, 8, 9, 8, 11, 24])

    # one sheet per dataset
    for ds in [d for d in order_ds if d in S]:
        s = S[ds]
        g = GROUPS[s["group"]]
        ws = wb.create_sheet(sheet_of[ds])
        info = [("Dataset", ds), ("Nhóm", s["group"]), ("Task", "phân loại" if s["task"] == "clf" else "hồi quy"),
                ("Chỉ số chính (test, cao hơn tốt hơn)", s["main"]), ("Train / validation / test",
                f"{s['n_train']} / {s['n_val']} / {s['n_test']}"), ("Số đặc trưng sau tiền xử lý", s["n_features"]),
                ("Seed", ", ".join(map(str, g["seeds"]))), ("Biến môi trường", g["env"]), ("Cách chia", g["split"]),
                ("Nguồn", g["source"]), ("Về trang Summary", "Summary")]
        for i, (k, v) in enumerate(info, 1):
            ws.cell(i, 1, k).font = bold
            c = ws.cell(i, 2, v)
            c.alignment = Alignment(wrap_text=False)
        ws.cell(len(info), 2).hyperlink = "#'Summary'!A1"
        r0 = len(info) + 2
        em = EXTRA_METRICS[s["task"]]
        seeds = g["seeds"]
        hdr = (["Hạng", "Thuật toán", f"{s['main']} TB", "Std", "Sai số TB (1 − chỉ số)", "Kém hơn tốt nhất (%)"]
               + [f"seed {x}" for x in seeds] + [f"{m} TB" for m in em if m != s["main"]]
               + ["Thời gian train TB (s)", "Cấu hình chọn (theo seed)"])
        for j, h in enumerate(hdr, 1):
            c = ws.cell(r0, j, h)
            c.font, c.fill = bold, head_fill
            c.alignment = Alignment(wrap_text=True)
        best = s["stats"][s["order"][0]]["mean"]
        for i, a in enumerate(s["order"], 1):
            st = s["stats"][a]
            err, berr = 1 - st["mean"], 1 - best
            rel = 100 * (err - berr) / berr if berr > 0 else None
            per = {sd: v for sd, v in zip(st["seeds"], st["per_seed"])}
            vals = ([st["rank"], a, st["mean"], st["std"], err, rel] + [per.get(x) for x in seeds]
                    + [st.get(m) for m in em if m != s["main"]] + [st["train_time_s"], ", ".join(map(str, st["best_cfg"]))])
            for j, x in enumerate(vals, 1):
                c = ws.cell(r0 + i, j, x)
                if isinstance(x, float):
                    c.number_format = "0.00" if j == 6 or hdr[j - 1].startswith("Thời gian") else "0.0000"
                if i == 1 and j <= 3:
                    c.fill = best_fill
        missing = [a for a in ALGOS if a not in s["stats"]]
        if missing:
            ws.cell(r0 + len(s["order"]) + 2, 1, "Chưa có kết quả: " + ", ".join(missing))
        ws.freeze_panes = ws.cell(r0 + 1, 3)
        widths(ws, [34, 14, 12, 9, 12, 12] + [9] * len(seeds) + [11] * (len(em) - 1) + [12, 22])

    # raw runs
    ws = wb.create_sheet("Raw_Runs")
    cols = ["dataset", "algorithm", "seed", "task", "main_metric", "test_accuracy", "test_roc_auc", "test_f1",
            "test_log_loss", "test_r2", "test_rmse", "test_mae", "val_main", "best_cfg_index", "train_time_s",
            "n_train", "n_val", "n_test", "n_features"]
    for j, h in enumerate(cols, 1):
        ws.cell(1, j, h).font = bold
    for i, k in enumerate(sorted(rows), 2):
        for j, cname in enumerate(cols, 1):
            v = rows[k].get(cname)
            ws.cell(i, j, None if isinstance(v, float) and not np.isfinite(v) else v)
    wb.save(path)
    with open(os.path.join(OUT_DIR, "reference_summary.json"), "w") as f:
        json.dump(S, f, indent=1)
    return path, S


def compare(path, algo):
    """Rank a new algorithm's runs against the table, dataset by dataset (same protocol required)."""
    rows = load_rows()
    S = summarise(rows)
    new = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if r.get("status") == "ok" and r["algorithm"] == algo and r["dataset"] in S:
            s = S[r["dataset"]]
            if r["main_metric"] != s["main"] or r["seed"] not in GROUPS[s["group"]]["seeds"]:
                continue
            new[r["dataset"]].append(r[f"test_{r['main_metric']}"])
    print(f"{'dataset':45s} {'new':>8s} {'best baseline':>22s} {'rank':>5s} {'vs best %':>9s} {'vs CatBoost %':>13s}")
    rels = []
    for ds, v in sorted(new.items()):
        s = S[ds]
        m = float(np.mean(v))
        b = s["order"][0]
        rank = 1 + sum(st["mean"] > m for st in s["stats"].values())
        e, eb = 1 - m, 1 - s["stats"][b]["mean"]
        ec = 1 - s["stats"].get("CatBoost", {}).get("mean", np.nan)
        rb, rc = 100 * (e - eb) / eb, 100 * (e - ec) / ec
        rels.append(rc)
        flag = "" if len(v) == len(GROUPS[s["group"]]["seeds"]) else f"  ({len(v)} seed)"
        print(f"{ds:45s} {m:8.4f} {b + ' ' + format(s['stats'][b]['mean'], '.4f'):>22s} {rank:5d} {rb:9.2f} {rc:13.2f}{flag}")
    if rels:
        r = np.array(rels)
        print(f"\n{len(r)} bộ; so với CatBoost (sai số tương đối, âm = tốt hơn): trung bình {r.mean():+.2f}%, "
              f"thắng {int((r < 0).sum())}, thua {int((r > 0).sum())}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        p, S = build_excel()
        print(p, len(S), "datasets")
