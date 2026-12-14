# Báo cáo thực nghiệm: benchmark 10 baseline × 14 bộ dữ liệu (v1.0)

Ngày chạy: 2026-12-14. Toàn bộ số liệu dưới đây lấy từ `results/baselines_v1.0.jsonl`
(700 lượt chạy, 700 thành công, 0 lỗi), `results/new_algorithms/PST.jsonl` (70 lượt, 0 lỗi) và
`results/new_algorithms/{EGA,MCX,WOS}.jsonl` (210 lượt, 0 lỗi), cùng đối chứng `RAND.jsonl` (70 lượt, 0 lỗi).
File Excel: `results/ML_Benchmark_14_Datasets.xlsx` (đã đối chiếu 1 253 giá trị với dữ liệu gốc bằng
`python -m benchmark.verify_excel`, không có sai lệch).

## 1. Tóm tắt

- **CatBoost là baseline mạnh nhất**: hạng trung bình 2.14, đứng đầu 6/14 bộ, top 3 trên 11/14 bộ.
- Tiếp theo là LightGBM (3.29), ExtraTrees (3.57, đứng đầu 4 bộ), RandomForest và XGBoost (3.93).
- Trên 4 bộ (pol, cpu_act, house_16H, diamonds), thuật toán đứng nhất chỉ hơn thứ hai trên 2–3 trong 5
  seed: thứ tự ở đó chưa đáng tin.
- **PST chạy qua quy trình đánh giá mới**: hạng 2/11 (trung bình 3.57), thua CatBoost trên 13/14 bộ, không
  thắng baseline tốt nhất ở bộ nào.
- **EGA, MCX, WOS đã chạy đủ 14 bộ** (mục 8). EGA (trên CatBoost) đứng hạng chung 1/14 (hạng TB 3.07,
  CatBoost 3.14), tốt hơn CatBoost trên 9/14 bộ nhưng Wilcoxon p = 0.052, chưa đủ chắc; hơn đối chứng
  hướng ngẫu nhiên trên 9/14 bộ (p = 0.018). MCX gần như trùng
  CatBoost. WOS (trên booster numpy) hạng 7, kém CatBoost 13/14 bộ.
- Hai bộ có kết quả cần thận trọng: **eye_movements** (cột lineNo rò thông tin thứ tự: chỉ một quy tắc
  láng giềng trên lineNo đạt 75.6%, cao hơn mọi mô hình) và **wine_quality** (21–22% dòng test có X giống
  hệt một dòng train).

## 2. Mười bốn bộ dữ liệu (giai đoạn 1)

Nguồn: Grinsztajn et al. (2022), `inria-soda/tabular-benchmark`, thư mục `clf_num` và `reg_num`, lấy từ
bản nén trong repo QuantizeMath (SHA-256 của tệp zip khớp ghi chú của repo). Mỗi tệp CSV được kiểm SHA-256
trước mỗi lần chạy (`protocol.py`). Dữ liệu không bị sửa.

Kiểm tra (`results/dataset_audit.csv`): cả 14 bộ **toàn đặc trưng số, không thiếu giá trị, không có biến
phân loại**. 7 bộ phân loại đều nhị phân và cân bằng đúng 50/50 (do nhóm tác giả gốc đã cân bằng).

| Dataset | Loại | Số dòng | Đặc trưng | Train/Val/Test | Dòng trùng X | Test trùng X với train | Nhãn / đích |
|---|---|---:|---:|---|---:|---:|---|
| electricity | Phân loại | 38474 | 7 | 5000/2500/5000 | 0 | 0.0% | DOWN 50%, UP 50% |
| MagicTelescope | Phân loại | 13376 | 10 | 5000/2500/5000 | 115 | 0.7% | g 50%, h 50% |
| house_16H | Phân loại | 13488 | 16 | 5000/2500/5000 | 1 | 0.0% | N 50%, P 50% |
| pol | Phân loại | 10082 | 26 | 5000/2016/3066 | 30 | 0.5% | N 50%, P 50% |
| credit | Phân loại | 16714 | 10 | 5000/2500/5000 | 2 | 0.0% | 0 50%, 1 50% |
| eye_movements | Phân loại | 7608 | 20 | 4564/1521/1523 | 0 | 0.0% | 0 50%, 1 50% |
| california | Phân loại | 20634 | 8 | 5000/2500/5000 | 0 | 0.0% | 0 50%, 1 50% |
| cpu_act | Hồi quy | 8192 | 21 | 4915/1638/1639 | 0 | 0.0% | TB 84.0, sd 18.4, lệch −3.42 |
| elevators | Hồi quy | 16599 | 16 | 5000/2500/5000 | 0 | 0.0% | TB 0.0216, sd 0.0067 |
| Ailerons | Hồi quy | 13750 | 33 | 5000/2500/5000 | 0 | 0.0% | TB −0.00087, sd 0.00041 |
| houses | Hồi quy | 20640 | 8 | 5000/2500/5000 | 0 | 0.0% | TB 12.08, sd 0.57 (log giá) |
| wine_quality | Hồi quy | 6497 | 11 | 3898/1299/1300 | 1179 | 22.0% | TB 5.82, sd 0.87, giá trị 3–9 |
| Bike_Sharing_Demand | Hồi quy | 17379 | 6 | 5000/2500/5000 | 395 | 1.5% | TB 189, sd 181, lệch 1.28 |
| diamonds | Hồi quy | 53940 | 6 | 5000/2500/5000 | 3227 | 1.5% | TB 7.79, sd 1.01 (log giá) |

(Cột "Test trùng X với train" tính cho seed 0.)

**Tương thích thuật toán–dữ liệu.** Vì mọi đặc trưng đều là số và không thiếu giá trị, cả 10 thuật toán
chạy trực tiếp trên cả 14 bộ; không cần mã hoá biến phân loại hay điền giá trị thiếu.

## 3. Mười baseline và lý do chọn (giai đoạn 2)

| # | Thuật toán | Nhóm | Lý do |
|---|---|---|---|
| 1 | Linear (LogisticRegression / Ridge) | Tuyến tính | Mốc dưới, cho biết bài toán phi tuyến đến đâu |
| 2 | kNN | Dựa trên khoảng cách | Đại diện phương pháp phi tham số theo khoảng cách |
| 3 | SVM nhân RBF (SVC / SVR) | Kernel | Phương pháp kernel kinh điển; n_train ≤ 5000 nên chạy được |
| 4 | MLP | Mạng nơ-ron | Đại diện học sâu đơn giản, có mặt trong mọi benchmark dữ liệu bảng |
| 5 | DecisionTree (CART) | Cây quyết định | Một cây đơn, mốc cho mọi phương pháp ensemble cây |
| 6 | RandomForest | Ensemble bagging | Baseline mạnh, ít cần tinh chỉnh |
| 7 | ExtraTrees | Ensemble bagging | Ngẫu nhiên hoá điểm cắt; mạnh trên bộ nhiễu, nhiều dòng trùng |
| 8 | XGBoost | Gradient boosting | Thư viện boosting chuẩn, cây theo độ sâu |
| 9 | LightGBM | Gradient boosting | Cây mọc theo lá, histogram |
| 10 | CatBoost | Gradient boosting | Cây đối xứng + ordered boosting; thường mạnh nhất trên dữ liệu bảng |

Không chọn **GradientBoosting** và **HistGradientBoosting** của scikit-learn: cùng họ với XGBoost/LightGBM
(HistGB gần như cùng thuật toán với LightGBM), nên thêm vào chỉ lặp lại một nhóm đã có ba đại diện. Thay vào
đó thêm MLP và một cây CART để phủ đủ các nhóm tuyến tính, khoảng cách, kernel, nơ-ron, cây đơn, bagging và
boosting. Nếu cần, có thể thêm HistGB như một thuật toán thứ 11 qua plug-in mà không phải sửa framework.

## 4. Giao thức thực nghiệm (giai đoạn 3)

- **Chia dữ liệu**, mỗi seed 0–4: train = min(5000, 60%), validation = min(2500, 20%),
  test = min(5000, phần còn lại); phân tầng theo nhãn với phân loại. Cùng cách chia với các vòng 3b và 4
  trước đó trong repo. Mọi thuật toán dùng đúng cùng các split và cùng seed.
- **Tinh chỉnh công bằng**: mỗi thuật toán có đúng 8 cấu hình viết sẵn trước khi chạy (sheet Algorithms
  trong Excel, `baselines.py`). Cấu hình được chọn theo metric chính trên validation; test chỉ được dùng một
  lần cho cấu hình đã chọn. Không thuật toán nào được tinh chỉnh nhiều hơn thuật toán khác.
- **Không rò rỉ**: tiền xử lý nằm trong estimator nên chỉ fit trên train (StandardScaler cho Linear, kNN,
  SVM; QuantileTransformer cho MLP; chuẩn hoá biến đích cho Linear/SVM/MLP hồi quy). Dừng sớm của XGBoost,
  LightGBM, CatBoost dùng 15% nội bộ của train (tối đa 1000 vòng, kiên nhẫn 30); MLP dùng 10% nội bộ.
- **Thời gian**: mỗi mô hình chạy 1 luồng CPU, 4 job song song trên máy 4 nhân, 15 GB RAM. Train Time là
  thời gian fit cấu hình đã chọn; Predict Time là thời gian dự đoán cả tập test.
- **Tái lập**: chạy lại 8 lượt (CatBoost, XGBoost, SVM, MLP trên pol và cpu_act, seed 1) cho kết quả và
  cấu hình được chọn giống hệt đến từng chữ số.
- Phiên bản: Python 3.13, scikit-learn 1.10.0, numpy 2.5.3, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10.
  Tổng thời gian chạy 10 baseline: 34.8 phút.

## 5. Metric

| Loại | Metric chính (chọn cấu hình + xếp hạng) | Metric phụ |
|---|---|---|
| Phân loại | Accuracy ↑ | ROC-AUC ↑, F1 ↑, Precision ↑, Recall ↑, Log loss ↓ |
| Hồi quy | R² ↑ | RMSE ↓, MAE ↓ |

Accuracy phù hợp vì mọi bộ phân loại cân bằng 50/50. R² không phụ thuộc thang đo nên so được giữa các bộ;
trên cùng một tập test, thứ tự theo R² trùng thứ tự theo RMSE. SVC chạy không bật xác suất nên ROC-AUC lấy
từ decision_function và Log loss để trống.

## 6. Kết quả

### Tốt nhất và thứ hai trên từng bộ (trung bình 5 seed trên test)

| Dataset | Best Algorithm | Best Score | Second Best | Second Score | Metric | Nhất > nhì (số seed) |
|---|---|---:|---|---:|---|---:|
| electricity | RandomForest | 0.8411 | CatBoost | 0.8348 | Accuracy | 5/5 |
| MagicTelescope | MLP | 0.8543 | CatBoost | 0.8532 | Accuracy | 4/5 |
| house_16H | LightGBM | 0.8782 | CatBoost | 0.8778 | Accuracy | 3/5 |
| pol | CatBoost | 0.9858 | ExtraTrees | 0.9856 | Accuracy | 2/5 |
| credit | CatBoost | 0.7762 | LightGBM | 0.7730 | Accuracy | 5/5 |
| eye_movements | ExtraTrees | 0.6567 | RandomForest | 0.6286 | Accuracy | 5/5 |
| california | CatBoost | 0.8942 | ExtraTrees | 0.8925 | Accuracy | 4/5 |
| cpu_act | ExtraTrees | 0.9835 | CatBoost | 0.9822 | R² | 2/5 |
| elevators | MLP | 0.8992 | CatBoost | 0.8891 | R² | 5/5 |
| Ailerons | CatBoost | 0.8456 | LightGBM | 0.8390 | R² | 5/5 |
| houses | CatBoost | 0.8278 | LightGBM | 0.8186 | R² | 5/5 |
| wine_quality | ExtraTrees | 0.5053 | RandomForest | 0.4919 | R² | 5/5 |
| Bike_Sharing_Demand | CatBoost | 0.6908 | LightGBM | 0.6849 | R² | 5/5 |
| diamonds | ExtraTrees | 0.9435 | LightGBM | 0.9435 | R² | 3/5 |

### Xếp hạng và số lần thắng của 10 baseline

| Hạng | Thuật toán | Thắng (hạng 1) | Top 3 | Hạng TB | Accuracy TB (7 bộ) | R² TB (7 bộ) | Train time trung vị (s) | Predict time trung vị (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | CatBoost | 6 | 11 | 2.14 | 0.8326 | 0.8035 | 1.400 | 0.009 |
| 2 | LightGBM | 1 | 7 | 3.29 | 0.8314 | 0.7956 | 0.203 | 0.038 |
| 3 | ExtraTrees | 4 | 6 | 3.57 | 0.8354 | 0.7945 | 2.048 | 0.253 |
| 4 | RandomForest | 1 | 4 | 3.93 | 0.8332 | 0.7900 | 4.726 | 0.201 |
| 5 | XGBoost | 0 | 8 | 3.93 | 0.8322 | 0.7921 | 0.367 | 0.009 |
| 6 | MLP | 2 | 4 | 5.50 | 0.8085 | 0.7824 | 4.020 | 0.031 |
| 7 | SVM | 0 | 1 | 6.64 | 0.8078 | 0.7617 | 0.804 | 0.455 |
| 8 | DecisionTree | 0 | 0 | 8.07 | 0.7952 | 0.7079 | 0.028 | 0.001 |
| 9 | kNN | 0 | 1 | 8.57 | 0.7744 | 0.7118 | 0.006 | 0.076 |
| 10 | Linear | 0 | 0 | 9.36 | 0.7595 | 0.6403 | 0.009 | 0.001 |

Tổng số lần thắng: CatBoost 6, ExtraTrees 4, MLP 2, LightGBM 1, RandomForest 1; năm thuật toán còn lại 0.

**Đọc kết quả**
1. Ba thư viện boosting và hai ensemble bagging chiếm 12/14 vị trí đứng đầu; MLP đứng đầu 2 bộ
   (MagicTelescope sát nút; elevators cách rõ, +0.010 R² so với CatBoost, 5/5 seed).
2. ExtraTrees thắng các bộ có nhiều dòng trùng hoặc rò thứ tự (wine_quality, eye_movements, diamonds) và
   cpu_act. Hai trong số đó là bất thường dữ liệu (mục 7), nên một phần lợi thế của ExtraTrees là ghi nhớ.
3. Mô hình đơn (CART, kNN, Linear) kém rõ rệt, như kỳ vọng.

## 7. Bộ dữ liệu có kết quả bất thường

- **eye_movements**: cột `lineNo` là chỉ số thứ tự dòng. Chỉ lấy nhãn của dòng train có lineNo gần nhất
  đã đoán đúng **75.6%** nhãn test (5 seed: 73.9–77.1%), trong khi mô hình tốt nhất (ExtraTrees) chỉ đạt
  65.7%. Nhãn tự tương quan theo thứ tự, nên điểm ở bộ này đo khả năng khai thác thứ tự hơn là học đặc trưng.
  Khoảng cách ExtraTrees–RandomForest lớn nhất benchmark (2.8 điểm) có lẽ cũng từ đây.
- **wine_quality**: 18% số dòng trùng hoàn toàn và 20.6–22.2% dòng test có X giống hệt một dòng train
  (5 seed). Mô hình ghi nhớ (ExtraTrees, RandomForest với min_samples_leaf = 1) được lợi; R² cao nhất chỉ 0.51.
- **electricity**: là chuỗi thời gian (có cột date, period) nhưng chia ngẫu nhiên như các bộ khác, nên điểm
  lạc quan hơn dự báo thật; RandomForest thắng rõ (5/5 seed).
- **diamonds, Bike_Sharing_Demand**: ~1.5% dòng test có X trùng train; ảnh hưởng nhỏ.
- **Kết quả sát nút**: pol, cpu_act, house_16H, diamonds — nhất và nhì chênh dưới một độ lệch chuẩn, và chỉ
  2–3/5 seed đồng ý thứ tự. Khi so thuật toán mới, nên xem tỉ lệ thắng theo seed chứ không chỉ trung bình.
- **Lưới cấu hình chạm biên**: SVM chọn C = 10 (giá trị lớn nhất của lưới) ở 41/70 lượt, Linear chọn C lớn
  nhất ở 9/70 lượt. Hai baseline này có thể còn yếu hơn mức tối ưu của chúng một chút.

## 8. Quy trình đánh giá thuật toán mới (giai đoạn 5)

```bash
python -m benchmark.evaluate --algo benchmark.plugins.pst_plugin:PST
```

Lệnh này: (1) chạy thuật toán mới trên 14 bộ × 5 seed theo đúng giao thức (cùng tệp dữ liệu đã kiểm
SHA-256, cùng split, cùng ngân sách 8 cấu hình, chọn trên validation); (2) đọc kết quả 10 baseline đã lưu
(`baselines_v1.0.jsonl`, hoặc sheet Raw_Runs của file Excel — đã thử, cho kết quả giống hệt); (3) từ chối nếu
phiên bản benchmark khác; (4) xuất `compare_<Tên>.xlsx` và `.md` gồm: điểm từng bộ, hạng trong 11, chênh lệch
và số bộ thắng so với từng baseline, thay đổi sai số tương đối, tỉ lệ thắng theo seed, Wilcoxon, độ ổn định
và thời gian. Thêm thuật toán mới chỉ cần một tệp plug-in theo `plugins/template.py`.

### Kết quả chạy thử: PST

| | |
|---|---|
| Hạng trung bình trong 11 thuật toán | 3.57 (hạng 2, sau CatBoost 2.21) |
| Số bộ đứng đầu / thắng baseline tốt nhất | 0 / 0 |
| Thắng CatBoost | 1/14 bộ (Wilcoxon p = 0.007, kém hơn có ý nghĩa) |
| Thắng LightGBM / XGBoost / RandomForest / ExtraTrees | 9/14, 11/14, 9/14, 8/14 (không có ý nghĩa, p > 0.09) |
| Thay đổi sai số trung bình so với baseline tốt nhất từng bộ | +7.05% (tệ hơn) |
| Thời gian train / dự đoán so với baseline tốt nhất (trung vị) | ×3.3 / ×4.2 |

Chi tiết từng bộ: `results/new_algorithms/compare_PST.md`. Kết luận khớp với vòng 4 trước đó: PST đứng thứ
hai, kém CatBoost.

### Kết quả: EGA, MCX, WOS (chạy ngày 2026-12-14)

Cả ba được đóng gói thành plug-in (`plugins/ega_plugin.py`, `mcx_plugin.py`, `wos_plugin.py`) theo đặc tả ở
`docs/next_directions_round4.md` §2–§4, chạy 14 bộ × 5 seed đúng giao thức (210 lượt, 0 lỗi, 50 phút trên 4
nhân), rồi so với baseline đã lưu, không chạy lại baseline. Lệnh tái tạo:

```bash
python -m benchmark.run --algos benchmark.plugins.mcx_plugin:MCX,benchmark.plugins.ega_plugin:EGA,benchmark.plugins.wos_plugin:WOS \
    --jobs 4 --out benchmark/results/new_algorithms/round4_runs.jsonl
python -m benchmark.new_algorithms_report --runs benchmark/results/new_algorithms/round4_runs.jsonl \
    --plugins benchmark.plugins.ega_plugin:EGA,benchmark.plugins.mcx_plugin:MCX,benchmark.plugins.wos_plugin:WOS \
    --also benchmark/results/new_algorithms/PST.jsonl:benchmark.plugins.pst_plugin:PST
```

**Cách cài đặt và nền (base) của từng thuật toán**

| | Nền | Cài đặt |
|---|---|---|
| EGA | CatBoost | Mồi: CatBoost với 8 cấu hình của baseline, chọn trên 15% early-stopping bên trong train (không dùng validation). EGOP từ đầu ra thô (log-odds với phân loại) trên ≤ 2000 dòng train, toạ độ chuẩn hoá, sai phân trung tâm h = 0.25 sd; thêm 3 cột X·V₃; fit lại CatBoost, 8 cấu hình chọn trên validation như mọi thuật toán. Kiểm tra G4: với k = 0 mã cho lại đúng từng giá trị dự đoán của CatBoost baseline. |
| MCX | CatBoost | 3 fold cross-fitting trên 85% train; dấu phụ thuộc riêng phần đọc ở 10 phân vị, ≤ 500 dòng; ràng buộc đặc trưng có Spearman ≥ 0.9 cùng dấu trên cả 3 fold (và biên độ ≥ 1% sd đầu ra); ràng buộc cùng lúc, giữ nếu loss trên 15% bên trong train không tăng quá 0.2%, không thì trả về CatBoost thường. Các ngưỡng đặt trước khi chạy. |
| WOS | Booster cây đối xứng numpy của kiểm tra nhanh (64 bin, Newton, lr 0.1, early stopping như baseline) | CatBoost không cho đặt giá trị lá khi đang huấn luyện, nên không thể đặt WOS lên CatBoost. Lưới: độ sâu {4, 6} × ρ {1, 0.5, 0.25, 0.1}, λ = 3; ρ = 1 là lá L2 kiểu CatBoost (đã kiểm tra số). |

**Điểm chính trên từng bộ** (Accuracy hoặc R², trung bình 5 seed trên test; hạng trong 14 thuật toán: 10
baseline + EGA, MCX, WOS, PST)

| Bộ dữ liệu | Baseline tốt nhất | CatBoost | EGA | MCX | WOS |
|---|---|---:|---:|---:|---:|
| electricity | RandomForest 0.8411 | 0.8348 | 0.8302 (6) | 0.8341 (3) | 0.8199 (9) |
| MagicTelescope | MLP 0.8543 | 0.8532 | **0.8564 (1)** | 0.8532 (3) | 0.8515 (6) |
| house_16H | LightGBM 0.8782 | 0.8778 | 0.8769 (5) | 0.8781 (2) | 0.8767 (6) |
| pol | CatBoost 0.9858 | 0.9858 | **0.9886 (1)** | 0.9858 (2) | 0.9823 (8) |
| credit | CatBoost 0.7762 | 0.7762 | 0.7744 (4) | 0.7741 (5) | 0.7752 (2) |
| eye_movements | ExtraTrees 0.6567 | 0.6059 | 0.6106 (6) | 0.6080 (7) | 0.6071 (8) |
| california | CatBoost 0.8942 | 0.8942 | 0.8926 (3) | 0.8942 (1, bằng CatBoost) | 0.8924 (5) |
| cpu_act | ExtraTrees 0.9835 | 0.9822 | 0.9834 (2) | 0.9822 (3) | 0.9816 (6) |
| elevators | MLP 0.8992 | 0.8891 | **0.9077 (1)** | 0.8891 (3) | 0.8783 (6) |
| Ailerons | CatBoost 0.8456 | 0.8456 | **0.8482 (1)** | 0.8459 (2) | 0.8442 (4) |
| houses | CatBoost 0.8278 | 0.8278 | **0.8306 (1)** | 0.8278 (2) | 0.8178 (6) |
| wine_quality | ExtraTrees 0.5053 | 0.4461 | 0.4570 (4) | 0.4461 (5) | 0.4308 (9) |
| Bike_Sharing_Demand | CatBoost 0.6908 | 0.6908 | 0.6880 (3) | 0.6901 (2) | 0.6876 (5) |
| diamonds | ExtraTrees 0.9435 | 0.9432 | 0.9432 (5) | 0.9432 (6) | 0.9432 (8) |

**Xếp hạng chung trong 14 thuật toán** (hạng trung bình trên 14 bộ; đầy đủ ở `new_algorithms/overview.md`)

| Hạng | Thuật toán | Hạng TB | Đứng đầu | Top 3 | Train trung vị (s) |
|---:|---|---:|---:|---:|---:|
| 1 | **EGA** | 3.07 | 5 | 8 | 13.9 |
| 2 | CatBoost | 3.14 | 3 | 11 | 1.4 |
| 3 | **MCX** | 3.29 | 1 | 10 | 12.5 |
| 4 | PST | 5.64 | 0 | 1 | 4.7 |
| 5 | LightGBM | 5.93 | 1 | 2 | 0.2 |
| 6 | ExtraTrees | 6.07 | 4 | 4 | 2.0 |
| 7 | **WOS** | 6.29 | 0 | 1 | 1.3 |
| 8 | RandomForest | 6.64 | 1 | 3 | 4.7 |
| 9 | XGBoost | 7.07 | 0 | 2 | 0.4 |
| 10–14 | MLP, SVM, DecisionTree, kNN, Linear | 9.07–13.36 | | | |

Hạng bằng nhau được tính cùng hạng (MCX trùng CatBoost trên 8 bộ).

**Đọc kết quả**

- **EGA** là thuật toán duy nhất vượt CatBoost một cách nhất quán: sai số tốt hơn CatBoost trên 9/14 bộ,
  trung bình −3.2% (trung vị −1.4%), thắng 43/69 cặp seed khác nhau. Lợi ích dồn vào pol (−19.7% sai số),
  elevators (−16.8%) và cpu_act (−6.9%), đúng những bộ mà kiểm tra nhanh đã chỉ ra. Kém hơn CatBoost trên
  electricity (+2.8%), california (+1.6%), Bike_Sharing_Demand, credit, house_16H (< 1%).
  Cổng Wave 0: G1 cần ≥ 9/14 bộ **và** Wilcoxon một phía p < 0.05: đạt 9/14 nhưng p = 0.052, **trượt sát**.
  G3 (thời gian tune trung vị ≤ 3× CatBoost): 2.5×, **đạt**. G4 (k = 0 cho lại CatBoost): **đạt**.
  G2 (so với đối chứng RAND, 3 hướng trực chuẩn ngẫu nhiên thay cho EGOP, cùng mọi thứ khác): EGA tốt hơn
  RAND trên 9/14 bộ, sai số trung bình −3.9%, Wilcoxon một phía p = 0.018, **đạt**. RAND lại kém CatBoost
  trên 11/14 bộ (+0.7%), nên lợi ích của EGA đến từ hướng EGOP chứ không phải từ việc thêm cột. Chi tiết:
  `results/new_algorithms/ega_vs_rand.md`. Lưu ý: ở đây dùng 5 seed của benchmark thay vì 3 seed trong kế
  hoạch Wave 0.
- **MCX** gần như là CatBoost: mô hình được chọn dùng ràng buộc ở 9/70 lượt (credit 4, electricity 3,
  eye_movements 1, house_16H 1); 56/70 lượt cho đúng điểm của CatBoost. Thắng CatBoost 3 bộ, thua 3, hoà 8;
  Wilcoxon p = 0.70. Đặc trưng thường qua bước (a) nhưng ràng buộc cùng lúc làm loss bên trong tăng quá 0.2%.
  Chi phí ~12× thời gian tune của CatBoost. Khớp dự đoán trong đặc tả: "với n = 5000 lợi ích có thể gần 0".
- **WOS** kém CatBoost trên 13/14 bộ (sai số trung bình +4.4%), chủ yếu vì booster numpy nền yếu hơn
  CatBoost, không đo được riêng cơ chế co. Trong chính WOS, cấu hình được chọn trên validation có ρ < 1 ở
  31/70 lượt (ρ = 0.5: 20, 0.25: 9, 0.1: 2). Muốn tách hiệu ứng của ρ cần so WOS với chính booster đó khi
  cố định ρ = 1; lần chạy này chưa làm.
- Hai bộ bất thường vẫn do ExtraTrees dẫn (eye_movements, wine_quality); không thuật toán mới nào thay đổi
  điều đó.

Chi tiết từng thuật toán (so với từng baseline, theo seed, Wilcoxon, thời gian):
`results/new_algorithms/compare_{EGA,MCX,WOS}.md` và `.xlsx`. Sổ Excel ghép 10 baseline và 4 thuật toán mới,
cùng bố cục với sổ baseline: `results/new_algorithms/ML_Benchmark_14_Datasets_new_algorithms.xlsx` (đã
đối chiếu 1 757 giá trị với dữ liệu gốc, không sai lệch). Sổ baseline gốc giữ nguyên.

## 9. Giới hạn của benchmark

1. Chỉ dữ liệu số, phân loại nhị phân cân bằng và hồi quy; không có biến phân loại, giá trị thiếu, đa lớp
   hay mất cân bằng.
2. Train tối đa 5000 dòng: kết quả nói về chế độ dữ liệu vừa, không phải dữ liệu lớn.
3. Ngân sách 8 cấu hình là nhỏ so với tìm kiếm ngẫu nhiên hàng trăm lượt trong bài báo gốc; thứ hạng có thể
   đổi khi tinh chỉnh sâu hơn.
4. MLP là MLP của scikit-learn; chưa có mô hình học sâu chuyên cho dữ liệu bảng (FT-Transformer, TabPFN…).
5. Chọn cấu hình theo Accuracy trên validation có nhiễu (có thể hoà giữa các cấu hình).
6. Thời gian đo trên máy dùng chung 4 nhân với 4 job song song: chỉ dùng để so sánh tương đối.
7. 5 seed: đủ để thấy các khoảng cách lớn, chưa đủ cho các bộ sát nút ở mục 7.
8. Bất thường dữ liệu ở eye_movements và wine_quality được giữ nguyên (không sửa dữ liệu gốc), chỉ ghi chú.
