# Vòng 9 — Báo cáo nghiên cứu: GRAFT (và hai hướng phụ OQB, SCD)

Tài liệu đi kèm: lý thuyết `docs/graft_theory.md`, đặc tả `docs/graft_algorithm_spec.md`, kế hoạch đăng ký
trước `docs/graft_experiment_plan.md`, kết quả `docs/graft_results.md`. Mã: `graft/`,
`benchmark/plugins/{graft,oqb,scd}_plugin.py`, `experiments/round9_stats.py`, test `tests/test_graft.py`.

## 1. Kiểm toán thuật toán hiện có

"Thuật toán hiện có" ở đây là toàn bộ chuỗi tám vòng trước trong repo, và mốc mạnh nhất mà chúng phải vượt.

**Kiến trúc chung.** Mọi thuật toán mới đều chạy qua benchmark cố định v1.0: 14 bộ dữ liệu số của Grinsztajn
et al. (2022), 5 seed, mỗi thuật toán đúng 8 cấu hình, chọn trên validation. Mười baseline đã lưu; CatBoost
đứng đầu (hạng trung bình 2.14).

**Các hướng đã thử và vì sao thất bại (nguyên nhân gốc).**

| Vòng | Hướng | Kết quả | Nguyên nhân gốc (theo tài liệu của từng vòng) |
|---|---|---|---|
| 1–2 | CSAK / QSA: nhân ANOVA trong không gian hạng | Failed | Mô hình cộng tính + vài tương tác bậc thấp; thiếu tương tác bậc cao; $O(n^3)$ |
| 3 | Evidence Trees | Failed | Hậu nghiệm vị trí cắt co theo $1/n$ trong khi độ phân tán thật co theo $n^{-1/3}$; lõi boosting yếu |
| 3c–3e | Làm trơn ngưỡng cây sau huấn luyện | Pass nhỏ trên CatBoost | Lợi ích ≤ 1.8%, gần prior art |
| 4 | EGA (thêm hướng EGOP vào CatBoost) | 9/14, p = 0.052 | Hiệu ứng thật nhưng nhỏ, không qua ngưỡng |
| 5 | MCX, WOS, PST, SEB | Failed / sát | MCX-E 11/14, −3.6%, p = 0.091 |
| 6–7 | WPL (Walsh), RFA | Failed | Phần dư của CatBoost gần như là nhiễu trên đa số dataset |
| CBX | Phân tích CatBoost | — | Lợi thế của CatBoost chủ yếu đến từ 254 ngưỡng chia và cây xiên đối xứng |
| 8 | ROF-GP: GP với nhân rừng xiên vô hạn | Failed cổng | Bổ trợ với CatBoost: thắng −13% electricity/elevators, −7–8% houses/wine, nhưng thua +172% pol, +22% cpu_act |

**Điểm yếu xuyên suốt.** (i) Mô hình thay thế đứng một mình (CSAK, EvTrees, ROF-GP) luôn thua CatBoost ở những
dataset mà cấu trúc tương tác/ngưỡng sắc là chính (pol, cpu_act). (ii) Mô hình cộng thêm vào CatBoost
(EGA, MCX, WPL, RFA) có hiệu ứng nhỏ vì phần dư của CatBoost gần nhiễu. (iii) Kết quả vòng 8 cho thấy hai mô hình
có điểm mạnh *khác nhau theo dataset* — nhưng chưa có cơ chế nào tự chọn đúng cái nào dùng ở đâu mà không nhìn
tập kiểm tra.

## 2. Các hướng nghiên cứu (độc lập)

| # | Hướng | Vấn đề nhắm tới | Giả thuyết | Cơ chế | Rủi ro | Thí nghiệm tối thiểu |
|---|---|---|---|---|---|---|
| D1 | **GRAFT** | Tính bổ trợ CatBoost ↔ ROF-GP ở vòng 8 | Một GP trên phần dư *chéo* của CatBoost, với cổng chọn bằng LOO trên tập huấn luyện, giữ được lợi ích của ROF-GP ở nơi nó thắng và tự tắt ở nơi nó thua | Mục 1 của lý thuyết | Phần dư gần nhiễu (vòng 6–7) → cổng về 0 khắp nơi; chi phí 5× fit | Wave 0, 6 dataset × 3 seed |
| D2 | **OQB** | CBX: lợi thế của CatBoost nằm ở ngưỡng | Đặt 254 ngưỡng theo mật độ lượng tử hoá tối ưu $\propto(\partial_u f)^{2/3}$ thay cho phân vị | Mục 2 của lý thuyết | CatBoost đã đặt ngưỡng tốt; tương tác làm mật độ cộng tính sai | Wave 0 + đối chứng OQB_UNIFORM |
| D3 | **SCD** | EGA cần mô hình mồi | Hướng Stein (ADE + pHd) trên copula Gauss là phiên bản không cần mô hình mồi của EGA | Mục 3 của lý thuyết | Copula Gauss sai → hướng nhiễu | Wave 0 |
| D4 | GP thay CatBoost theo dataset (chọn bằng validation) | Như D1 | — | Chọn mô hình | Đây chỉ là chọn mô hình, chọn trên validation đã được làm ở vòng 8 (thua G3) | Không chạy |
| D5 | Tăng cường cây xiên bằng GP leaf | — | — | — | Trùng prior art GPBoost; chi phí cao | Không chạy |

**Xếp hạng trước khi chạy** (theo kỳ vọng × độ mới ÷ chi phí): D1 > D2 > D3 > D4 > D5. D1 được chọn làm thuật
toán chính, nên nhánh mang tên `graft`.

## 3. So sánh với prior art

Chỉ liệt kê nguồn đã kiểm tra được tiêu đề qua tìm kiếm trong vòng này hoặc là sách giáo khoa chuẩn.

| Công trình | Giống GRAFT ở | Khác GRAFT ở |
|---|---|---|
| GPBoost — Sigrist, *Gaussian Process Boosting*, JMLR 2022 (arXiv:2004.02653) | Kết hợp boosting cây với GP | GPBoost học đồng thời hàm cây và GP (thường GP theo toạ độ/nhóm, hiệu ứng ngẫu nhiên); GRAFT dùng GP trên toàn bộ đặc trưng trong không gian hạng với nhân rừng xiên vô hạn, khớp trên phần dư chéo, có cổng LOO |
| Regression-kriging (địa thống kê; xem mục Wikipedia "Regression-kriging") | Mô hình xu hướng + kriging phần dư | Kriging theo toạ độ không gian, phần dư trong mẫu, không có cổng; GRAFT dùng phần dư chéo và nhân trên mọi đặc trưng |
| Stacking / blending | Kết hợp hai mô hình | Stacking học trọng số trên dự đoán OOF của các mô hình độc lập; GRAFT khớp GP *trên phần dư* của CatBoost và chọn cường độ bằng LOO dạng đóng, không cần lớp meta |
| Double/debiased ML (cross-fitting) | Phần dư chéo | Mục đích là suy luận tham số nhân quả, không phải dự đoán |
| Rasmussen & Williams 2006, §5.4.2 | LOO dạng đóng cho GP | Chúng tôi dùng nó để chọn λ và cổng γ |
| Li 1992, pHd (JASA 87) | SCD dùng pHd | SCD thêm hướng làm cột cho CatBoost, trên copula Gauss |
| Gersho 1979; Panter–Dite | Mật độ điểm tối ưu $\propto(\cdot)^{1/3}$ | OQB áp dụng cho ngưỡng chia của cây, đạo hàm lấy từ mô hình mồi |
| Vòng 8 của repo (ROF-GP) | Cùng nhân | ROF-GP thay CatBoost; GRAFT hiệu chỉnh CatBoost |

**Mức độ mới (đánh giá trung thực).** GRAFT là một tổ hợp có nguyên lý của các mảnh đã biết (offset boosting +
GP phần dư + cross-fitting + LOO dạng đóng). Phần chúng tôi chưa thấy trong tài liệu đã kiểm tra: dùng nhân rừng
xiên vô hạn trong không gian hạng cho phần dư chéo của CatBoost và cổng LOO có bảo đảm không tệ hơn trên LOO.
Chúng tôi không khẳng định là chưa ai làm.

## 4. Quá trình phát triển (công khai)

Xem `docs/graft_experiment_plan.md`, mục "Development disclosure". Tóm tắt: lần 1–2, ML-II trên phần dư làm ước
lượng nhiễu sập về 0, GP nội suy và làm hỏng pol (0.9788 so với 0.9899). Lần 3: cổng LOO đưa γ về 0 nên không hại,
nhưng cũng không giúp. Lần 4 (bản cuối): học hình học nhân trên biến mục tiêu, chỉ học tỉ lệ nhiễu bằng LOO —
elevators seed 0 tốt hơn CatBoost 7%, pol và cpu_act trùng CatBoost.

## 5. Kết quả và đánh giá cuối

- Quy trình đăng ký trước: **Failed** (cả ba hướng trượt Wave 0).
- OQB: **Failed** ở kiểm định xác nhận trên 21 dataset chưa dùng (hoà CatBoost, p = 0.50).
- SCD: dừng ở thăm dò (4/0/10 so với CatBoost).
- GRAFT: **Promising**. Trên 21 dataset chưa dùng: tốt hơn CatBoost 13/4/4 (−1.04%, p = 0.028), LightGBM 19/0/2, XGBoost 20/0/1; không thua có ý nghĩa baseline nào. Biên so với CatBoost nhỏ (trung vị −0.08%) và chi phí cao (≈ 20–30 lần thời gian CatBoost).

Chi tiết: `docs/graft_results.md`.
