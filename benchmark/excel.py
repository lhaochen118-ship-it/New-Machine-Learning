"""Build ML_Benchmark_14_Datasets.xlsx from the stored per-seed results.

    python -m benchmark.excel --runs benchmark/results/baselines_v1.0.jsonl \
        --out benchmark/results/ML_Benchmark_14_Datasets.xlsx
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import protocol as P
from .aggregate import best_two, leaderboard, read_runs, summarize
from .registry import all_registered

HERE = os.path.dirname(os.path.abspath(__file__))
HEAD_FILL = PatternFill("solid", fgColor="1F4E78")
HEAD_FONT = Font(bold=True, color="FFFFFF")
BEST_FILL = PatternFill("solid", fgColor="C6EFCE")
SECOND_FILL = PatternFill("solid", fgColor="EAF6EC")
FAIL_FILL = PatternFill("solid", fgColor="FFC7CE")
INFO_FONT = Font(italic=True, color="404040")
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))

# Notes on datasets whose results need care (checked in benchmark/REPORT.md)
ANOMALY_NOTES = {
    "wine_quality": "18% số dòng trùng hoàn toàn; 21–22% dòng test có X giống hệt một dòng train (5 seed). "
                    "Mô hình ghi nhớ (RF/ExtraTrees min_samples_leaf=1, kNN) được lợi.",
    "eye_movements": "Cột lineNo là chỉ số thứ tự: chỉ lấy nhãn của dòng train có lineNo gần nhất đã đoán đúng "
                     "75.6% nhãn test (trung bình 5 seed), cao hơn mọi baseline (tốt nhất 65.7%). Kết quả ở bộ này "
                     "phản ánh khả năng khai thác tự tương quan theo thứ tự, không thuần là học đặc trưng.",
    "diamonds": "3 227 dòng trùng X (6%), ~1.5% dòng test có X giống một dòng train.",
    "electricity": "Dữ liệu chuỗi thời gian (có cột date, period) nhưng được chia ngẫu nhiên như mọi bộ khác, "
                   "nên điểm lạc quan hơn so với dự báo thật về sau.",
    "Bike_Sharing_Demand": "395 dòng trùng X, ~1.5% dòng test có X giống một dòng train.",
}


def _fmt(metric):
    return "0.0000"


def _autowidth(ws, max_w=60, min_w=8):
    widths = {}
    for row in ws.iter_rows():
        for c in row:
            if c.value is None:
                continue
            v = c.value
            s = f"{v:.4f}" if isinstance(v, float) else str(v)
            widths[c.column_letter] = max(widths.get(c.column_letter, 0), min(len(s), max_w))
    for col, w in widths.items():
        ws.column_dimensions[col].width = max(min_w, w + 2)


def _header(ws, row, headers):
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=row, column=j, value=h)
        c.fill, c.font = HEAD_FILL, HEAD_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 32


def _val(v):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def dataset_sheet(wb, ds, S, audit, algos):
    task = P.DATASETS[ds][0]
    main = P.MAIN[task]
    sec = [m for m in P.METRICS[task] if m != main]
    ws = wb.create_sheet(ds)
    arrow = lambda m: "↑" if P.HIGHER_IS_BETTER[m] else "↓"  # noqa: E731
    headers = (["Rank", "Algorithm", "Family", f"Main metric: {P.METRIC_LABEL[main]} {arrow(main)} (Mean)",
                f"{P.METRIC_LABEL[main]} Std"]
               + sum([[f"{P.METRIC_LABEL[m]} {arrow(m)} (Mean)", f"{P.METRIC_LABEL[m]} Std"] for m in sec], [])
               + ["Train Time (s) ↓", "Predict Time (s) ↓", "Tuning Time (s), 8 configs", "Seeds OK",
                  "Status", "Error", "Config (most selected)", "Config by seed"])
    _header(ws, 1, headers)
    g = S[S["dataset"] == ds].sort_values(["rank", "algorithm"])
    metric_cols = {main: 4}
    for k, m in enumerate(sec):
        metric_cols[m] = 6 + 2 * k
    for i, (_, r) in enumerate(g.iterrows(), start=2):
        vals = ([_val(r["rank"]), r["algorithm"], algos[r["algorithm"]].family if r["algorithm"] in algos else "",
                 _val(r[f"{main}_mean"]), _val(r[f"{main}_std"])]
                + sum([[_val(r[f"{m}_mean"]), _val(r[f"{m}_std"])] for m in sec], [])
                + [_val(r["train_time_s"]), _val(r["predict_time_s"]), _val(r["tuning_time_s"]),
                   f"{int(r['n_seeds_ok'])}/{int(r['n_seeds_ok'] + r['n_seeds_error'])}", r["status"], r["errors"],
                   r["config_most_selected"], r["config_by_seed"]])
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.border = THIN
            if isinstance(v, float):
                c.number_format = "0.000" if j >= len(headers) - 7 else "0.0000"
        if r["status"] != "OK":
            for j in range(1, len(headers) + 1):
                ws.cell(row=i, column=j).fill = FAIL_FILL
    last = 1 + len(g)
    # highlight: whole best row (main metric) green, second light green; bold best value per metric column
    for i in range(2, last + 1):
        rk = ws.cell(row=i, column=1).value
        if rk == 1:
            for j in range(1, 6):
                ws.cell(row=i, column=j).fill = BEST_FILL
            ws.cell(row=i, column=2).font = Font(bold=True)
        elif rk == 2:
            for j in range(1, 6):
                ws.cell(row=i, column=j).fill = SECOND_FILL
    for m, col in metric_cols.items():
        vals = [(ws.cell(row=i, column=col).value, i) for i in range(2, last + 1)
                if isinstance(ws.cell(row=i, column=col).value, float)]
        if vals:
            b = max(vals)[0] if P.HIGHER_IS_BETTER[m] else min(vals)[0]
            for v, i in vals:
                if v == b:
                    ws.cell(row=i, column=col).font = Font(bold=True, color="006100")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{last}"
    # info block below the table
    a = audit.set_index("dataset").loc[ds]
    info = [
        f"Dataset: {ds} — {'Classification (nhị phân)' if task == 'clf' else 'Regression'} — "
        f"Benchmark v{P.BENCHMARK_VERSION}",
        f"Dữ liệu: {int(a['n_rows'])} dòng, {int(a['n_features'])} đặc trưng số, cột đích '{a['target_column']}', "
        f"không thiếu giá trị, không có biến phân loại. Nhãn/đích: {a['label_distribution']}.",
        f"Chia dữ liệu mỗi seed: train {int(a['n_train'])}, validation {int(a['n_val'])}, test {int(a['n_test'])}"
        f"{' (phân tầng theo nhãn)' if task == 'clf' else ''}. Seeds: {', '.join(map(str, P.SEEDS))}.",
        f"Metric chính: {P.METRIC_LABEL[main]} ({'càng cao càng tốt' if P.HIGHER_IS_BETTER[main] else 'càng thấp càng tốt'}). "
        "Metric phụ: " + ", ".join(f"{P.METRIC_LABEL[m]} ({'cao tốt hơn' if P.HIGHER_IS_BETTER[m] else 'thấp tốt hơn'})"
                                    for m in sec) + ".",
        "Mean/Std: trung bình và độ lệch chuẩn (ddof=1) trên test qua 5 seed. Mỗi thuật toán thử đúng 8 cấu hình, "
        "chọn theo metric chính trên validation; test chỉ dùng một lần cho cấu hình đã chọn.",
        "Train Time: giây để fit cấu hình đã chọn (trung bình 5 seed, 1 luồng CPU). Predict Time: giây để dự đoán "
        "cả tập test. Tuning Time: tổng thời gian fit 8 cấu hình.",
        "Tô xanh đậm: hạng 1 theo metric chính; xanh nhạt: hạng 2. Chữ xanh đậm: giá trị tốt nhất của từng cột metric.",
    ]
    if task == "clf":
        info.append("SVM không bật xác suất (probability=False): ROC-AUC tính từ decision_function, Log loss để trống.")
    if ds in ANOMALY_NOTES:
        info.append("LƯU Ý BẤT THƯỜNG: " + ANOMALY_NOTES[ds])
    for k, t in enumerate(info):
        c = ws.cell(row=last + 2 + k, column=1, value=t)
        c.font = Font(bold=True, color="9C0006") if t.startswith("LƯU Ý") else INFO_FONT
    _autowidth(ws)
    ws.column_dimensions["A"].width = 6
    for col in (len(headers) - 1, len(headers)):
        ws.column_dimensions[get_column_letter(col)].width = 60
    ws.column_dimensions[get_column_letter(len(headers) - 2)].width = 14


def table_sheet(wb, name, df, number_format="0.0000", widths=None):
    ws = wb.create_sheet(name)
    _header(ws, 1, list(df.columns))
    for i, row in enumerate(df.itertuples(index=False), start=2):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=_val(v))
            c.border = THIN
            if isinstance(c.value, float):
                c.number_format = number_format
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}"
    _autowidth(ws)
    for col, w in (widths or {}).items():
        ws.column_dimensions[col].width = w
    return ws


def summary_sheet(wb, S):
    ws = wb.create_sheet("Summary", 1)
    B = best_two(S)
    L = leaderboard(S)
    ws.cell(row=1, column=1, value=f"Tổng hợp benchmark v{P.BENCHMARK_VERSION}: 10 baseline × 14 bộ dữ liệu × 5 seed. "
            "Metric chính: Accuracy (phân loại) và R² (hồi quy), cả hai càng cao càng tốt.").font = Font(bold=True)
    r0 = 3
    ws.cell(row=r0 - 1, column=1, value="Bảng 1. Thuật toán tốt nhất và thứ hai trên từng bộ dữ liệu "
            "(trung bình 5 seed trên test)").font = Font(bold=True, color="1F4E78")
    _header(ws, r0, list(B.columns))
    for i, row in enumerate(B.itertuples(index=False), start=r0 + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=_val(v))
            c.border = THIN
            if isinstance(c.value, float):
                c.number_format = "0.0000"
    ws.auto_filter.ref = f"A{r0}:{get_column_letter(len(B.columns))}{r0 + len(B)}"
    r1 = r0 + len(B) + 3
    ws.cell(row=r1 - 1, column=1, value="Bảng 2. Xếp hạng các baseline trên 14 bộ dữ liệu (hạng theo metric chính, "
            "1 = tốt nhất)").font = Font(bold=True, color="1F4E78")
    _header(ws, r1, list(L.columns))
    for i, row in enumerate(L.itertuples(index=False), start=r1 + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(row=i, column=j, value=_val(v))
            c.border = THIN
            if isinstance(c.value, float):
                c.number_format = "0.00" if j == 3 else "0.0000"
    r2 = r1 + len(L) + 3
    ws.cell(row=r2 - 1, column=1, value="Bảng 3. Metric chính (trung bình 5 seed) theo bộ dữ liệu × thuật toán; "
            "hạng trong ngoặc").font = Font(bold=True, color="1F4E78")
    algos = list(L["Algorithm"])
    _header(ws, r2, ["Dataset", "Metric"] + algos)
    for i, ds in enumerate(P.DATASETS, start=r2 + 1):
        m = P.MAIN[P.DATASETS[ds][0]]
        ws.cell(row=i, column=1, value=ds)
        ws.cell(row=i, column=2, value=P.METRIC_LABEL[m])
        for j, al in enumerate(algos, 3):
            q = S[(S.dataset == ds) & (S.algorithm == al)]
            if q.empty:
                continue
            c = ws.cell(row=i, column=j, value=_val(q.iloc[0][f"{m}_mean"]))
            c.number_format = "0.0000"
            if q.iloc[0]["rank"] == 1:
                c.fill, c.font = BEST_FILL, Font(bold=True)
            elif q.iloc[0]["rank"] == 2:
                c.fill = SECOND_FILL
    ws.freeze_panes = "A4"
    _autowidth(ws, max_w=24)
    ws.column_dimensions["A"].width = 22


def readme_sheet(wb, runs, algos, versions, extra_lines=()):
    ws = wb.active
    ws.title = "README"
    lines = [
        ("ML Benchmark — 14 bộ dữ liệu bảng số (Grinsztajn et al. 2022, inria-soda/tabular-benchmark)", True),
        (f"Phiên bản benchmark: {P.BENCHMARK_VERSION}. Tạo ngày {pd.Timestamp.now('UTC'):%Y-%m-%d} (UTC). "
         f"Số lượt chạy: {len(runs)} ({int((runs.status == 'ok').sum())} thành công, "
         f"{int((runs.status != 'ok').sum())} lỗi).", False),
        ("", False),
        ("Giao thức", True),
        ("• 14 bộ: 7 phân loại nhị phân cân bằng (electricity, MagicTelescope, house_16H, pol, credit, eye_movements, "
         "california), 7 hồi quy (cpu_act, elevators, Ailerons, houses, wine_quality, Bike_Sharing_Demand, diamonds). "
         "Dữ liệu dùng nguyên gốc, kiểm SHA-256 trước mỗi lần chạy.", False),
        ("• Mỗi seed (0–4): train = min(5000, 60%), validation = min(2500, 20%), test = min(5000, phần còn lại); "
         "phân tầng theo nhãn với phân loại. Mọi thuật toán dùng đúng cùng các split này.", False),
        ("• Ngân sách tinh chỉnh bằng nhau: mỗi thuật toán đúng 8 cấu hình định sẵn (sheet Algorithms), chọn cấu hình "
         "tốt nhất theo metric chính trên validation. Test chỉ dùng một lần để chấm cấu hình đã chọn.", False),
        ("• Tiền xử lý nằm trong pipeline và chỉ fit trên train: chuẩn hoá cho Linear/kNN/SVM, quantile-normal cho MLP, "
         "chuẩn hoá biến đích cho Linear/SVM/MLP hồi quy; mô hình cây không cần tiền xử lý. Boosting dừng sớm trên "
         "15% nội bộ của train.", False),
        ("• Metric chính: Accuracy (phân loại), R² (hồi quy) — càng cao càng tốt. Metric phụ: ROC-AUC, F1, Precision, "
         "Recall (cao tốt), Log loss (thấp tốt); RMSE, MAE (thấp tốt).", False),
        ("• Thời gian: 1 luồng CPU mỗi mô hình, 4 job chạy song song trên máy 4 nhân; dùng để so sánh tương đối, "
         "không phải số tuyệt đối.", False),
        ("", False),
        ("Các sheet", True),
        ("• Summary: bộ tốt nhất/thứ hai từng dataset, bảng xếp hạng baseline, ma trận điểm.", False),
        ("• 14 sheet dataset: kết quả 10 baseline (Mean, Std, thời gian, cấu hình đã chọn theo seed).", False),
        ("• Datasets: kiểm tra dữ liệu. Algorithms: lưới 8 cấu hình của từng baseline. "
         "Raw_Runs: từng lượt (dataset × thuật toán × seed) — nguồn gốc của mọi con số.", False),
        ("", False),
        ("So sánh thuật toán mới (không chạy lại baseline)", True),
        ("python -m benchmark.evaluate --algo <module>:<ALGORITHM> --name <Tên>  → chạy thuật toán mới đúng giao thức, "
         "đối chiếu với Raw_Runs, xuất Excel + báo cáo. Chi tiết: benchmark/README.md.", False),
        ("", False),
        ("Phiên bản thư viện: " + ", ".join(f"{k} {v}" for k, v in versions.items()), False),
    ]
    if extra_lines:
        lines[1:1] = list(extra_lines)
    for i, (t, bold) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = Font(bold=True, size=13 if i == 1 else 11, color="1F4E78") if bold else Font()
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 140


def build(runs_path, out_path, audit_path=None, extra_algos=(), extra_readme=()):
    """`extra_algos`: Algorithm objects of new methods whose runs are in `runs_path` next to the baselines
    (their family and grid then show in the workbook like the baselines')."""
    runs = read_runs(runs_path)
    S = summarize(runs)
    algos = dict(all_registered())
    algos.update({a.name: a for a in extra_algos})
    audit = pd.read_csv(audit_path or os.path.join(HERE, "results", "dataset_audit.csv"))
    versions = next((v for v in runs.get("versions", []) if isinstance(v, dict)), {})
    wb = Workbook()
    readme_sheet(wb, runs, algos, versions, extra_readme)
    summary_sheet(wb, S)
    for ds in P.DATASETS:
        dataset_sheet(wb, ds, S, audit, algos)
    table_sheet(wb, "Datasets", audit.drop(columns=[]), widths={"Q": 60})
    alg_rows = []
    from .baselines import BASELINES
    for name in list(BASELINES) + [a.name for a in extra_algos]:
        a = algos[name]
        alg_rows.append({"Algorithm": name, "Family": a.family, "Description": a.description,
                         "Fixed params": json.dumps(a.fixed_params, ensure_ascii=False),
                         **{f"Config {i}": json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                                                       for k, v in c.items()}) for i, c in enumerate(a.grid)}})
    table_sheet(wb, "Algorithms", pd.DataFrame(alg_rows), widths={"C": 60})
    cols = ["benchmark_version", "dataset", "task", "algorithm", "seed", "status", "main_metric"] + \
           [f"test_{m}" for m in ("accuracy", "roc_auc", "f1", "precision", "recall", "log_loss", "r2", "rmse", "mae")] + \
           ["val_main", "best_cfg_index", "best_cfg", "train_time_s", "predict_time_s", "tuning_time_s",
            "n_train", "n_val", "n_test", "n_features", "boosting_rounds", "error"]
    R = runs.reindex(columns=cols).copy()
    R["best_cfg"] = R["best_cfg"].map(lambda c: json.dumps(c) if isinstance(c, dict) else c)
    R["seed"] = R["seed"].astype(int)
    table_sheet(wb, "Raw_Runs", R, number_format="0.000000")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    wb.save(out_path)
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "results", "baselines_v1.0.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "ML_Benchmark_14_Datasets.xlsx"))
    a = ap.parse_args(argv)
    build(a.runs, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
