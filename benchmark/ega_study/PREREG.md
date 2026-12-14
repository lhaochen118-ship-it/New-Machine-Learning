# Nghiên cứu EGA: đăng ký trước (pre-registration)

Viết ngày 2026-12-14, trước khi chạy bất kỳ thí nghiệm nào dưới đây. Ngưỡng đạt/trượt không được sửa sau khi có kết quả;
mọi thay đổi sau này phải ghi rõ ở cuối file kèm lý do.

Mục tiêu: trả lời ba câu phản biện sẽ hỏi về EGA (EGOP augmentation trên CatBoost):
1. Khi nào EGA có ích, và vì sao? (S: dữ liệu tổng hợp multi-index, kèm mệnh đề ở `THEORY.md`)
2. Phần nào của EGA tạo ra lợi ích? (A: ablation trên 14 bộ cố định)
3. Lợi ích có giữ trên nhiều bộ hơn không? (E: thêm 21 bộ số của cùng nguồn Grinsztajn có sẵn ở máy)

Giao thức benchmark v1.0 giữ nguyên (seed 0–4, 8 cấu hình, chọn trên validation, test một lần). Baseline và EGA/RAND
trên 14 bộ đã lưu trong `benchmark/results/` được dùng lại, không chạy lại.

Sai số tương đối của A so với B trên một bộ: (err_A − err_B) / err_B, với err = 1 − Accuracy (phân loại) hoặc 1 − R²
(hồi quy), lấy trung bình 5 seed. "Thắng" = sai số trung bình 5 seed thấp hơn. Wilcoxon một phía trên các sai số tương đối.

## S. Dữ liệu tổng hợp (`synthetic.py`)
x ~ N(0, I₁₀); tín hiệu chỉ phụ thuộc k* = 1 hoặc 2 hướng W. W xiên (ngẫu nhiên, dày) hoặc theo trục (đối chứng).
Hồi quy g1, g2; phân loại g1. n_train ∈ {1000, 5000}; 5 seed; cấu hình CatBoost cố định. 60 ô.

- **S1** (hồi quy, W xiên, 20 ô): EGA có RMSE thấp hơn CB ở ≥ 80% số ô, và mức giảm trung vị ≥ 10%.
- **S2** (hồi quy, W theo trục, 20 ô): trung vị thay đổi tương đối của EGA so với CB nằm trong ±2%.
- **S3** (hồi quy, W xiên): EGA thấp hơn RAND ở ≥ 80% số ô.
- **S4** (W xiên, n = 5000, hồi quy): trung bình sin góc chính lớn nhất giữa span(W) và k* vector EGOP đầu ≤ 0,3.
- **S5**: với mỗi cặp (g, n) hồi quy, mức giảm trung vị của EGA so với CB ở W xiên lớn hơn ở W theo trục.
Phân loại g1: chỉ mô tả, không có ngưỡng.

## A. Ablation trên 14 bộ (70 lần chạy mỗi biến thể)
- **A1 số hướng k** (EGA_K1, EGA_K5 so với EGA k=3): chỉ mô tả; ngưỡng an toàn: không biến thể nào kém CatBoost ở quá 7/14 bộ.
- **A2 nguồn hướng** (EGA_PCA): EGA thắng EGA_PCA ở ≥ 9/14 bộ và Wilcoxon một phía p < 0,05.
- **A3 mô hình mồi** (EGA_PLGB, mồi LightGBM): thắng CatBoost ở ≥ 9/14 bộ và trung vị |sai số tương đối so với EGA| ≤ 1%.
- **A4 mô hình nền** (LGB_EGA so với baseline LightGBM đã lưu): thắng ở ≥ 9/14 bộ và Wilcoxon một phía p < 0,05.

## E. Benchmark mở rộng: 14 + 21 = 35 bộ
21 bộ số còn lại trong `data/grinsztajn` (danh sách `EXTRA` trong `benchmark/protocol.py`), cùng giao thức v1.0.
Chạy mới trên 21 bộ: CatBoost, LightGBM, XGBoost, EGA, RAND. Trên 14 bộ dùng kết quả đã lưu.
- **E1**: EGA thắng CatBoost ở ≥ 60% của 35 bộ và Wilcoxon một phía p < 0,05.
- **E2**: EGA thắng RAND ở ≥ 60% của 35 bộ và Wilcoxon một phía p < 0,05.
- **E3** (chỉ mô tả): hạng trung bình của EGA trong {CatBoost, LightGBM, XGBoost, EGA} trên 35 bộ.

Không làm được từ môi trường này (ghi trước để không bị coi là bỏ qua có chọn lọc): TabPFN v2 (tải trọng số cần
huggingface.co, bị chặn), các bộ OpenML/TabArena/TALENT mới (openml.org bị chặn), TabM/RealMLP/xRFM (cần PyTorch, chưa
cài; chỉ cài nếu được đồng ý).

## Bổ sung trước khi có kết quả (2026-12-14, sau khi chạy đã bắt đầu, trước khi đọc bất kỳ kết quả S/A/E nào)
Kiểm tra trên kết quả EGA đã lưu (14 bộ) cho thấy tỉ lệ năng lượng EGOP của 3 hướng đầu KHÔNG dự đoán được lợi ích
(Spearman 0,16, p = 0,57). Vì vậy thêm một giả thuyết khám phá, ghi trước khi tính:
- **D1** (khám phá): chỉ số "độ xiên" O = Σ_{j≤3} λ_j (1 − max_i V_ij²) / Σ_{j≤3} λ_j của 3 hướng EGOP (seed 0, mồi CatBoost
  như EGA) có tương quan âm với sai số tương đối của EGA so với CatBoost trên 35 bộ: Spearman < 0 và p < 0,05.
  O ≈ 0 nghĩa là hướng EGOP gần trùng một trục gốc, nên thêm cột không giúp gì cho cây chia theo trục.

## Bổ sung 2 (sau khi có kết quả E và F, trước khi chạy DUP)
Quan sát: trên pol và pol_reg, 3 hướng EGOP mà EGA dùng gần trùng trục (1 − max V² từ 0,006 đến 0,1), vậy mà EGA giảm
sai số 20–35%. Câu chuyện "hướng xiên" (THEORY.md, Mệnh đề 1) không giải thích được các bộ này. Giả thuyết thay thế:
EGA có ích vì thêm bản sao (gần như) của các đặc trưng quan trọng, làm CatBoost chia trên chúng thường xuyên và mịn hơn.
- **DUP** (khám phá): thêm 3 cột = 3 đặc trưng quan trọng nhất của mô hình mồi (đã chuẩn hoá), mọi thứ khác như EGA.
  Nếu DUP đạt ≥ 70% mức giảm của EGA trên pol, pol_reg, elevators, cpu_act, Brazilian_houses thì cơ chế chính trên các bộ đó
  là nhân bản đặc trưng chứ không phải hướng xiên.
