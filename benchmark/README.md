# Benchmark cố định: 10 baseline × 14 bộ dữ liệu (v1.0)

Mục đích: lưu sẵn kết quả của 10 thuật toán baseline trên 14 bộ dữ liệu bảng số của Grinsztajn et al.
(2022), để mỗi thuật toán mới (EGA, MCX, WOS, PST, …) chỉ cần chạy **một lần** theo đúng giao thức rồi
đối chiếu với kết quả đã lưu, không phải chạy lại baseline.

Báo cáo thực nghiệm: [`REPORT.md`](REPORT.md). File Excel: `results/ML_Benchmark_14_Datasets.xlsx`.

## Cấu trúc

| Tệp | Vai trò |
|---|---|
| `protocol.py` | Giao thức cố định: 14 bộ + SHA-256, cách chia, 5 seed, ngân sách 8 cấu hình, metric, phiên bản |
| `baselines.py` | 10 baseline và lưới 8 cấu hình của mỗi thuật toán |
| `registry.py` | Đăng ký thuật toán; nạp thuật toán mới bằng `module:THUỘC_TÍNH` |
| `audit.py` | Kiểm tra dữ liệu (giai đoạn 1) → `results/dataset_audit.csv` |
| `run.py` | Chạy thuật toán bất kỳ → một dòng JSON mỗi (dataset, thuật toán, seed); chạy tiếp được nếu bị ngắt |
| `aggregate.py` | Gộp Mean/Std, xếp hạng, bảng tốt nhất/thứ hai |
| `excel.py` | Xuất `ML_Benchmark_14_Datasets.xlsx` |
| `evaluate.py` | Chạy thuật toán mới và so với baseline đã lưu, xuất Excel + Markdown |
| `plugins/template.py` | Mẫu để thêm thuật toán mới |
| `plugins/pst_plugin.py` | Ví dụ đã chạy: PST |
| `plugins/ega_plugin.py`, `mcx_plugin.py`, `wos_plugin.py` | EGA, MCX, WOS (đã chạy; kết quả ở `REPORT.md` mục 8) |
| `new_algorithms_report.py` | So nhiều thuật toán mới cùng lúc, xuất sổ Excel ghép baseline + thuật toán mới |
| `results/baselines_v1.0.jsonl` | **Kết quả gốc** của 10 baseline (700 lượt) — nguồn của mọi con số |

## Chuẩn bị

```bash
pip install -r requirements.txt scikit-learn xgboost lightgbm catboost openpyxl pandas
# dữ liệu: 14 tệp CSV vào data/grinsztajn/{clf_num,reg_num}/ (thư mục data/ không đưa lên git)
#   nguồn: huggingface.co/datasets/inria-soda/tabular-benchmark (clf_num, reg_num),
#   hoặc bản nén trong datasets/grinsztajn_num/ của repo này (trước đây ở repo QuantizeMath)
#   hoặc đặt biến môi trường BENCH_DATA trỏ tới thư mục chứa clf_num/ và reg_num/
python -m benchmark.audit          # kiểm tra 14 bộ, so SHA-256
```

Mỗi lần chạy, `run.py` kiểm tra SHA-256 của từng tệp; tệp khác bản gốc thì dừng.

## Đánh giá một thuật toán mới

1. Chép `plugins/template.py`, viết `make(cfg, task, seed)` trả về một estimator có `fit(X, y)`,
   `predict(X)` (và `predict_proba` với phân loại), cùng **đúng 8 cấu hình**.
2. Chạy:

```bash
python -m benchmark.evaluate --algo benchmark.plugins.my_algo:ALGORITHM
# thử nhanh trước: --datasets pol,cpu_act --seeds 0
# đã có kết quả, chỉ so lại: --compare-only
# lấy baseline từ file Excel thay vì .jsonl: --baseline benchmark/results/ML_Benchmark_14_Datasets.xlsx
```

Kết quả nằm ở `results/new_algorithms/`: `<Tên>.jsonl` (từng lượt), `compare_<Tên>.xlsx`,
`compare_<Tên>.md`. Báo cáo gồm: điểm từng bộ, hạng trong 11 thuật toán, chênh lệch với baseline tốt
nhất và với từng baseline, số bộ thắng trên 14, thay đổi sai số tương đối (sai số = 1 − Accuracy hoặc
1 − R²), tỉ lệ thắng theo từng seed, kiểm định Wilcoxon trên 14 bộ, độ lệch chuẩn qua seed, thời gian
train và dự đoán.

Công cụ so sánh từ chối nếu phiên bản benchmark khác nhau.

## Chạy lại baseline

```bash
python -m benchmark.run --algos all --out benchmark/results/baselines_v1.0.jsonl     # toàn bộ (bỏ qua lượt đã xong)
python -m benchmark.run --algos CatBoost --datasets pol --seeds 0 --out /tmp/check.jsonl   # một baseline cụ thể
python -m benchmark.excel                                                             # xuất lại Excel
```

Chỉ cần chạy lại baseline khi dữ liệu, tiền xử lý hoặc giao thức thay đổi; khi đó tăng
`BENCHMARK_VERSION` trong `protocol.py`.

## Giao thức v1.0 (tóm tắt)

- Mỗi seed 0–4: train = min(5000, 60%), validation = min(2500, 20%), test = min(5000, phần còn lại),
  phân tầng theo nhãn với phân loại. Đây cũng là cách chia của các vòng 3b và 4 trong repo.
- Mỗi thuật toán thử đúng 8 cấu hình định sẵn, chọn theo metric chính trên validation; test chỉ dùng một
  lần cho cấu hình đã chọn.
- Tiền xử lý nằm trong estimator nên chỉ fit trên train.
- Metric chính: Accuracy (phân loại), R² (hồi quy). Metric phụ: ROC-AUC, F1, Precision, Recall, Log loss;
  RMSE, MAE.
- Mỗi mô hình chạy 1 luồng; thời gian dùng để so sánh tương đối.
