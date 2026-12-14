# CBX: lợi thế của CatBoost đến từ đâu, và BLD (trộn CatBoost + MLP): kết quả

Kế hoạch: `docs/cbx_plan.md`, đẩy lên ở commit 11649aa **trước** khi chạy; phụ lục 1 (biến thể B)
đẩy lên ở commit eca3076 sau khi thấy kết quả A0–A8 nhưng **trước** khi chạy B. Phân tích làm đúng
theo kế hoạch. Benchmark v1.0: 14 bộ, seed 0–4, lưới 8 cấu hình của baseline CatBoost, chọn trên
validation. r_d = trung bình theo seed của (sai số biến thể / sai số A0) − 1, sai số = 1 − accuracy
hoặc 1 − R². Tổng cộng 945 lần chạy, không lỗi.

## Tóm tắt

1. **G0 đạt.** A0 (CatBoost qua script ablation) khớp tuyệt đối kết quả CatBoost đã lưu (70/70 lần
   chạy, sai lệch lớn nhất 0).
2. **Không thành phần đơn lẻ nào qua G1** (tắt riêng từng cái, Holm qua 6 phép so, cần ≥ +1% và
   p < 0.05). Có hai cái có r trung bình > +1% (random_strength 0: +2.2%; 64 ngưỡng: +1.5%) nhưng
   ảnh hưởng chỉ dồn vào vài bộ.
3. **Ordered boosting không giúp mà còn hại** (G2): +2.7%, kém hơn 12/14 bộ, p hai phía 0.005, chậm
   gấp 6.5 lần. Lý thuyết "prediction shift" trong bài CatBoost không cho lợi ích ở cỡ dữ liệu này.
4. **Tắt tất cả (A8) kém hơn 14/14 bộ, +4.3%, p = 0.0001** (G3: khoảng cách thật).
5. **Phụ lục: bật lại một thành phần từ A8.** Chỉ **số ngưỡng chia (254 thay 64)** qua cổng: lấy lại
   66% khoảng cách, tốt hơn A8 trên 13/14 bộ, p Holm 0.005. Các thành phần còn lại lấy lại ≤ 16%.
6. **BLD**: tốt hơn CatBoost 9/14 bộ, sai số trung bình −1.4%; cổng "baseline mạnh" đạt hay không
   tuỳ đơn vị kiểm định (xem §4). BLD kém EGA (chỉ hơn EGA 6/14 bộ, +2.2%). Giữ làm baseline dự phòng.

**Kết luận chính.** Lợi thế của CatBoost trên benchmark này chủ yếu đến từ **độ phân giải ngưỡng
chia** (254 ngưỡng mỗi đặc trưng), và tập trung ở vài bộ: cpu_act, electricity, houses, pol,
california, elevators. Các thành phần ngẫu nhiên hoá (random_strength, MVS) và hàm điểm Cosine thay
thế được cho nhau một phần nhưng mỗi cái riêng lẻ không đáng kể. Ordered boosting, thứ thường được coi
là "điểm đặc trưng" của CatBoost, thực ra đang tắt trong cấu hình mặc định và bật lên thì hại.

## 1. Biến thể đơn nhân tố (A1–A8 so với A0)

| biến thể | thay đổi | r TB | kém/tốt | p (kém) | p Holm | chỉ số phụ | thời gian |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | boosting_type Ordered | +2.73% | 12/2 | 0.0026 | – | +3.08% | ×6.51 |
| A2 | random_strength 0 | +2.20% | 10/4 | 0.148 | 0.887 | +1.34% | ×0.83 |
| A3 | không bootstrap | −0.35% | 6/8 | 0.80 | 1.00 | +0.14% | ×0.96 |
| A4 | 64 ngưỡng | +1.52% | 7/7 | 0.196 | 0.938 | +1.32% | ×0.56 |
| A5 | ngưỡng Median | +0.59% | 8/6 | 0.313 | 0.939 | +0.59% | ×0.89 |
| A6 | hàm điểm L2 | +1.56% | 6/8 | 0.709 | 1.00 | +0.59% | ×1.06 |
| A7 | 1 bước Newton ở lá (7 bộ phân loại) | +0.62% | 5/2 | 0.188 | 0.938 | +1.41% | ×1.07 |
| A8 | tắt tất cả (A2–A7) | **+4.28%** | **14/0** | **0.0001** | – | +2.98% | ×0.39 |

Chỉ số phụ: log loss (phân loại), RMSE (hồi quy), r trung bình. Toàn bộ bảng theo bộ:
`results/round5_cbx/cbx_stats.txt`.

Những ô lớn nhất: cpu_act (A2 +30%, A6 +25%, A4 +8.8%), electricity (A1 +9.2%, A4 +8.5%),
pol (A8 +15.9%, A4 +4.2%, A5 +4.0%), elevators (A8 +10.3%), houses (A4 +3.5%, A8 +4.7%).

## 2. Phụ lục: bật lại một thành phần từ A8

| biến thể | = A8 nhưng bật lại | r so với A0 | khoảng cách A8 | phần lấy lại | tốt hơn A8 | p Holm | cổng |
|---|---|---:|---:|---:|---:|---:|---|
| B2 | random_strength 1 | +4.84% | +4.28% | −13% | 9/14 | 0.58 | trượt |
| B3 | bootstrap MVS | +4.15% | +4.28% | 3% | 9/14 | 0.54 | trượt |
| **B4** | **254 ngưỡng** | **+1.47%** | +4.28% | **66%** | **13/14** | **0.005** | **đạt** |
| B5 | GreedyLogSum | +3.60% | +4.28% | 16% | 10/14 | 0.12 | trượt |
| B6 | hàm điểm Cosine | +4.40% | +4.28% | −3% | 10/14 | 0.54 | trượt |
| B7 | số bước lá mặc định (7 bộ phân loại) | +4.85% | +4.48% | −8% | 2/7 | 0.77 | trượt |

Theo bộ (`results/round5_cbx/cbx_stats_b.txt`): B4 kéo pol từ +15.9% về +1.9%, electricity từ +8.9%
về +2.5%, elevators từ +10.3% về +3.2%, houses từ +4.7% về +1.4%. cpu_act là ngoại lệ: không thành
phần đơn lẻ nào lấy lại khoảng cách ở đó (A8 +12%, B4 +10%), khớp với việc ở A2 và A6 cpu_act nhạy
với cả random_strength lẫn hàm điểm.

Diễn giải (suy luận, chưa kiểm chứng riêng): A4 đơn lẻ không qua G1 vì ảnh hưởng chỉ có ở khoảng 5 bộ
còn các bộ khác quanh 0, nên Wilcoxon trên 14 bộ không đủ mạnh. B4 cho thấy cùng hiện tượng rõ hơn,
vì khi các thành phần ngẫu nhiên đã tắt thì không gì bù cho ngưỡng thô.

## 3. Cổng G1–G3 theo kế hoạch

- G0: ĐẠT (tái lập chính xác).
- G1 (từng thành phần, A2–A7): không cái nào đạt.
- G2 (Ordered giúp): không; Ordered hại có ý nghĩa (p hai phía 0.005).
- G3 (A8 cho khoảng cách thật): ĐẠT, +4.28%, p = 0.0001.
- Cổng phụ lục: chỉ B4 đạt.

## 4. BLD: trộn CatBoost + MLP

Chạy qua `python -m benchmark.evaluate --algo benchmark.plugins.bld_plugin:BLD`; kết quả ở
`benchmark/results/new_algorithms/BLD.jsonl` và `compare_BLD.md`.

| so sánh | tốt hơn | r TB (theo bộ) | Wilcoxon |
|---|---:|---:|---|
| BLD vs CatBoost | 9/14 | −1.39% | sai số tương đối theo bộ: p một phía 0.134; hiệu chỉ số chính (cách `benchmark.evaluate` tính): p hai phía 0.028, tức một phía ≈ 0.014 |
| BLD vs EGA | 6/14 | +2.22% | p một phía 0.64 |

Theo bộ so với CatBoost: elevators −14.7%, MagicTelescope −4.0%, Ailerons −1.4%, houses −1.2%;
pol +1.8%, cpu_act +1.3%. Đúng như kỳ vọng nói trước: lợi ích dồn vào elevators và MagicTelescope.

**Cổng.** Điều kiện "≥ 9/14 bộ" đạt sát nút. Kế hoạch ghi "Wilcoxon một phía p < 0.05" mà không nói
đơn vị: với hiệu chỉ số chính (như bảng chuẩn của benchmark) thì đạt, với sai số tương đối theo bộ
(đơn vị dùng cho mọi cổng CBX khác) thì trượt. Tôi coi đây là **chưa đạt rõ ràng**: BLD giữ làm
baseline dự phòng, không phải ứng viên chính. EGA đã làm tốt hơn trên chính các bộ mà BLD mạnh
(elevators: EGA tốt hơn BLD 2.6%; pol: EGA tốt hơn 26%).

Thời gian train trung vị ×4.7 so với baseline tốt nhất từng bộ.

## 5. Hệ quả cho các hướng tiếp theo

- Ngưỡng chia là thứ đáng nghiên cứu nhất trong CatBoost. Câu hỏi rẻ và có ích tiếp theo: tăng lên
  1024 ngưỡng có giúp tiếp trên cpu_act, electricity, pol, houses không. Nếu có, trục "độ phân giải /
  vị trí ngưỡng" chưa bão hoà ở mặc định. Có prior art gần (k-means binning cho GBDT, 2025), nên đây là
  câu hỏi kỹ thuật hơn là một thuật toán mới.
- Ordered boosting không nên dùng làm điểm xuất phát cho hướng mới trên benchmark này.
- BLD là đối chứng "chỉ cần trộn với MLP" cho mọi thuật toán mới nhắm vào elevators/MagicTelescope.

## 6. Giới hạn

- Lưới 8 cấu hình làm cho CatBoost gốc; biến thể có thể cần lưới khác.
- Phụ lục B được thêm sau khi thấy kết quả đơn nhân tố (đã ghi rõ và đẩy lên trước khi chạy B).
- 14 bộ, 5 seed; Wilcoxon theo bộ có lực thấp khi hiệu ứng chỉ có ở vài bộ.
- Một số bộ (electricity, eye_movements, wine_quality) có nghi vấn trùng lặp / rò rỉ đang được xử lý ở
  luồng benchmark; kết luận ở các bộ này có thể đổi khi sửa cách chia.

## Tái lập

```
BENCH_DATA=... python -m benchmark.run --algos experiments.cbx_variants:A0 --out results/round5_cbx/A0.jsonl
# tương tự A1–A8, B2–B7 (A7, B7 chỉ 7 bộ phân loại)
python experiments/cbx_stats.py results/round5_cbx
python experiments/cbx_stats_b.py results/round5_cbx
python -m benchmark.evaluate --algo benchmark.plugins.bld_plugin:BLD
```
