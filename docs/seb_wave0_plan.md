# Vòng 4 — SEB, Wave 0: kế hoạch đăng ký trước

*Viết và đẩy lên **trước** mọi lần chạy trên 6 bộ dữ liệu của Wave 0. Kế hoạch này cụ thể hoá §5
của `docs/next_directions.md`.*

## Phương pháp

Mã: `seb/core.py`. Engine chỉ dựng cấu trúc cây từ gradient ta đưa vào. Giá trị lá, dự đoán huấn
luyện, early stopping và dự đoán trên validation/test đều do `seb` tính.

| tên | engine dựng cây | gradient tính tại | lá |
|---|---|---|---|
| LightGBM | LightGBM (sklearn wrapper, như vòng 3b) | F | Newton của LightGBM |
| CatBoost | CatBoost (như vòng 3b) | F | của CatBoost |
| LGB-check | LightGBM, objective tự viết | F | Newton −η G/(H+λ) |
| **HG-LGBM** | như LGB-check | **F̃** (tự loại trừ) | Newton |
| **SEB-LGBM** | như LGB-check | F̃ | Newton × c_L |
| CB-loop | CatBoost, mỗi vòng dựng một cây đối xứng với baseline cho trước | F | Newton, λ = l2_leaf_reg |
| **HG-CatBoost** | như CB-loop | **F̃** | Newton |
| SEB-CatBoost | như CB-loop | F̃ | Newton × c_L |

- F̃ᵢ cộng dồn −η (G_L − gᵢ)/(H_L − hᵢ + λ) qua các cây (mệnh đề 1 của `next_directions.md`).
- c_L = max(0, 1 − V̂(G_L)/G_L²), với V̂ = n/(n−1) Σ (gᵢ − G/n)². Đây là co dương theo thống kê t
  của tổng gradient trong lá. Với một tham số, nó không phải James–Stein theo nghĩa hẹp.
- CB-loop dùng mặc định của CatBoost cho việc chọn cấu trúc: hàm điểm Cosine, lấy mẫu MVS,
  random strength 1. Seed của mỗi vòng là seed·100003 + t.
- Độ lợi U-thống kê (Gain_U) **không** có trong Wave 0 vì cần sửa mã C++ của engine.

## Dữ liệu, split, ngân sách tune

- 6 bộ, chọn trước trong `next_directions.md`:
  - phân loại: MagicTelescope, pol, eye_movements;
  - hồi quy: cpu_act, elevators, wine_quality.
- Nguồn: bản sao `inria-soda/tabular-benchmark` trong QuantizeMath, như vòng 3b. SHA-256 của
  `clf_num.zip` ghép lại khớp README (6ffcbb2c…7fedf50).
- Split, seed 0–2, phần early-stopping 15%, 1000 vòng tối đa, patience 30: giống hệt vòng 3b
  (`experiments/evt_bench.py`, chỉ import, không sửa).
- Mỗi biến thể LightGBM dùng 8 cấu hình LightGBM của vòng 3b. Mỗi biến thể CatBoost dùng 8 cấu
  hình CatBoost của vòng 3b. Chọn theo validation, báo cáo test, không fit lại.
- Chỉ số chính: log loss (phân loại), RMSE (hồi quy). Phụ: accuracy, AUC, MAE, R².

## Cổng và kiểm định

r = (điểm trung bình theo seed của biến thể) / (của engine gốc) − 1, theo từng bộ; r < 0 là tốt
hơn.

- **G1, cơ chế trên LightGBM.** HG-LGBM **hoặc** SEB-LGBM có r < 0 trên ≥ 4/6 bộ và trung bình
  r ≤ −1%, so với LightGBM.
- **G2, cơ chế trên CatBoost.** HG-CatBoost có r < 0 trên ≥ 4/6 bộ và trung bình r ≤ −0.5%, so
  với CatBoost.
- **G3, chi phí.** Trung vị qua 18 job của (thời gian tune 8 cấu hình của biến thể)/(của engine
  gốc) ≤ 5.
- **G3′, chi phí thuật toán.** Cùng tỉ lệ nhưng so với control cùng vòng lặp (HG-LGBM/LGB-check,
  HG-CatBoost/CB-loop) ≤ 1.5.
- **G4, đúng đắn.** LGB-check tái tạo LightGBM: chênh lệch tương đối điểm test ≤ 0.1% ở cả 18 job.
  Đã kiểm tra trên dữ liệu tổng hợp trong `tests/test_seb.py`.

**Thay đổi so với `next_directions.md`, quyết định trước khi chạy Wave 0.** Một lần chạy thử
trên `abalone` (không thuộc 14 bộ benchmark) cho thấy vòng lặp Python một-cây-mỗi-lần của
CB-loop chậm khoảng 10× CatBoost, trước cả khi bật SEB. G3 vẫn được báo cáo đúng như đã viết.
Nếu chỉ G3 trượt mà G3′ đạt, nghĩa là chi phí do lớp bọc Python chứ không phải do thuật toán,
và điều đó không chặn Wave 1.

**Kiểm định thống kê** (báo cáo, không thay cổng):
- Wilcoxon signed-rank một phía trên 6 tỉ lệ theo bộ (p nhỏ nhất có thể là 1/64 ≈ 0.016) và trên
  18 cặp (bộ × seed), cho các so sánh: HG-LGBM, SEB-LGBM với LightGBM; HG-CatBoost, SEB-CatBoost
  với CatBoost; HG-CatBoost với CB-loop; HG-LGBM với LGB-check.
- Khoảng tin cậy bootstrap 95% của trung vị r theo bộ.

## Quyết định

- G1, G2, G3′, G4 đều đạt: Wave 1 trên đủ 14 bộ, Wilcoxon với Holm so với 5 baseline mạnh và
  S-CatBoost của vòng 3d (kế hoạch riêng, đăng ký trước).
- G2 trượt, G1 đạt: SEB chỉ là cải tiến cho LightGBM, không vượt CatBoost. Báo cáo và dừng SEB.
- G1 và G2 cùng trượt: dừng SEB.
- G4 trượt: kết quả không hợp lệ, sửa lỗi trước khi diễn giải.

## Chạy

```
python experiments/seb_wave0.py --out results/round4_seb/wave0.jsonl --jobs 4
python experiments/seb_wave0_stats.py
```
