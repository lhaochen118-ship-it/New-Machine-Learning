# Vòng 9 — Kết quả: GRAFT, OQB, SCD

Kế hoạch và cổng: `docs/graft_experiment_plan.md` (bản gốc + 2 bổ sung, mỗi bổ sung commit **trước** khi chạy
phần nó mô tả). Số liệu thô: `benchmark/results/round9/`. Thống kê: `experiments/round9_stats.py`,
`experiments/round9_confirm.py`.

Sai số = 1 − accuracy (phân loại) hoặc 1 − R² (hồi quy). "rel" = thay đổi tương đối của sai số so với baseline,
trung bình qua các seed; âm là tốt hơn.

## Đánh giá cuối

| Phần | Kết quả | Đánh giá |
|---|---|---|
| Quy trình đăng ký trước (Wave 0 → 1 → 2 của kế hoạch gốc) | Cả GRAFT, OQB, SCD trượt cổng Wave 0 | **Failed** |
| OQB (Bổ sung 1, 21 dataset chưa dùng) | Hoà CatBoost (9/3/9, p = 0.50) | **Failed** |
| GRAFT (Bổ sung 2, 21 dataset chưa dùng) | Tốt hơn CatBoost 13/4/4, −1.04%, p = 0.028; tốt hơn LightGBM 19/0/2 và XGBoost 20/0/1 (Holm p ≤ 0.0001); không thua có ý nghĩa baseline nào | **Promising** |

**Kết luận trung thực.** GRAFT là kết quả tích cực duy nhất của vòng 9. Trên 21 dataset chưa từng dùng, nó tốt hơn có ý nghĩa cả ba thuật toán mạnh (CatBoost, LightGBM, XGBoost) theo đúng cổng đã viết trước, và trên 14 dataset thăm dò nó đứng hạng 1/11 và tốt hơn có ý nghĩa cả 5 baseline mạnh. Mục tiêu "vượt ít nhất 3 thuật toán mạnh" đạt được, nhưng biên so với CatBoost nhỏ và mong manh, nên xếp loại là Promising chứ không phải Strong Success.

Những điều không được nói quá:

- GRAFT không qua cổng Wave 0 đã đăng ký (cpu_act +2.09% vượt ngưỡng G2 +2%). Nó chỉ được chọn để kiểm định tiếp
  *sau* khi thấy kết quả thăm dò trên 14 dataset, nên kiểm định trên 21 dataset mới là bằng chứng chính, và mức cao
  nhất được phép là Promising, không phải Strong Success (luật này ghi trong Bổ sung 2 trước khi chạy).
- Lợi ích điển hình nhỏ: trung vị so với CatBoost chỉ khoảng −0.1%. Trung bình bị kéo bởi vài dataset có cấu trúc
  trơn mà cây khó bắt (nyc-taxi −14.7%, elevators −7.8%, MiniBooNE −4.0%). Trên một số dataset (6 trong 35) cổng chọn
  γ = 0 ở mọi seed và GRAFT trùng hẳn CatBoost.
- Chi phí cao: thời gian huấn luyện trung vị khoảng 80–90 s so với vài giây của CatBoost (≈ 20–30 lần), bộ nhớ
  O(n²), và tới khoảng 33 phút mỗi seed với 419 đặc trưng (Bioresponse). So sánh ở đây là cùng số cấu hình (8),
  không cùng ngân sách tính toán.
- Baseline trên 21 dataset là kết quả đã lưu của repo (cùng giao thức v1.0, 8 cấu hình), không chạy lại.
- Ý tưởng "boosting + GP trên phần dư" đã có trong tài liệu (Sigrist 2022, GPBoost); phần mới là nhân rừng ngẫu
  nhiên vô hạn trong không gian hạng, chọn λ bằng LOO trên phần dư chéo, và cổng LOO dạng đóng đảm bảo rủi ro LOO trên tập
  huấn luyện không tệ hơn γ = 0, tức CatBoost (Mệnh đề 3). Không có chứng minh nào về sai số tổng quát hoá trên tập kiểm tra.

## 1. Wave 0 (đăng ký trước) — cả ba hướng TRƯỢT

6 dataset × seed 0–2, so với CatBoost đã lưu. Cổng: G1 trung bình ≤ −1% và tốt hơn ≥ 4/6; G2 không dataset nào
tệ hơn +2%; G3 thời gian huấn luyện trung vị ≤ 120 s.

| Dataset | GRAFT | OQB | SCD |
|---|---|---|---|
| MagicTelescope | 0.00% | −1.39% | −2.98% |
| pol | 0.00% | 0.00% | +13.47% |
| eye_movements | −20.35% ⚠ | −2.37% | +1.48% |
| cpu_act | **+2.09%** | +1.38% | +5.95% |
| elevators | −7.68% | −0.58% | −16.95% |
| wine_quality | −1.15% | −0.84% | −0.69% |
| Trung bình / số thắng | −4.51% / 3 of 6 | −0.63% / 4 of 6 | +0.05% / 3 of 6 |
| G1 / G2 / G3 | FAIL / FAIL / PASS (96 s) | FAIL / PASS / PASS (2 s) | FAIL / FAIL / PASS (1 s) |

⚠ eye_movements trong chia v1.0 có dòng gần trùng giữa train và test (đã ghi ở vòng 8, v1.1 sửa); GP khai thác
điều đó (seed 1: −55%), nên con số này không đáng tin.

G0 (GRAFT với cổng = 0 trùng CatBoost): đúng đến mọi chữ số trên mọi ô có γ = 0 (MagicTelescope, pol, …) và
trong test `test_graft_gamma_zero_reproduces_catboost`. Không chạy riêng GRAFT_ZERO.

Theo luật đăng ký trước, vòng 9 dừng ở Wave 0: **quy trình đăng ký trước được đánh giá Failed.**

### Hai lỗi tìm thấy và sửa trong Wave 0 (công khai)

1. **GRAFT hết bộ nhớ** ở lần chạy Wave 0 đầu: cache của worker giữ các ma trận n×n của mọi job trước. Sửa: xoá
   cache khi sang tập huấn luyện mới. Không đổi số học; 5 kết quả đã có trước khi sập được giữ nguyên.
2. **OQB**: bất kỳ file `input_borders` nào cũng tắt cách lượng tử hoá mặc định của CatBoost cho các đặc trưng
   *không* có trong file. Bản đầu chỉ ghi ngưỡng cho đặc trưng liên tục, nên trên pol (không đặc trưng nào được
   OQB xử lý) kết quả vẫn khác CatBoost (+31%). Sửa: bắt đầu từ ngưỡng mặc định của CatBoost (lưu từ một `Pool`
   lượng tử hoá trên cùng hàng), chỉ thay ngưỡng của đặc trưng OQB xử lý; có test hồi quy. Kết quả bản lỗi lưu ở
   `wave0_oqb_bugged.jsonl`; bảng trên là bản đã sửa (bản lỗi cũng trượt: trung bình +6.54%, thắng 3/6).

## 2. Thăm dò trên 14 dataset × 5 seed (KHÔNG phải kiểm định xác nhận)

Chạy sau khi đã trượt Wave 0, ghi rõ là thăm dò. 10 baseline đã lưu; Holm trên 5 baseline mạnh.

| So với CatBoost | Thắng/Hoà/Thua | rel trung bình | 95% CI (bootstrap) | p một phía | Hạng trung bình (11 phương pháp) |
|---|---|---|---|---|---|
| GRAFT | 10/3/1 | −2.56% | [−5.39, −0.55]% | 0.0010 | **1.96** (CatBoost 2.96) |
| OQB | 9/2/3 | −0.46% | [−0.88, −0.01]% | 0.0034 | 2.21 (CatBoost 2.86) |
| SCD | 4/0/10 | +0.42% | [−3.00, +3.12]% | 0.85 | 3.00 (CatBoost 2.43) |

GRAFT thăm dò: tốt hơn có ý nghĩa (Holm) cả 5 baseline mạnh — CatBoost (p_Holm 0.003), LightGBM (−5.8%),
XGBoost (−8.2%), RandomForest (−8.4%), ExtraTrees (−6.0%); không thua có ý nghĩa baseline nào. Bỏ seed 0 (seed phát
triển): vẫn 10/3/1, p = 0.0010. Bỏ eye_movements: 9 thắng / 1 thua trên 13, −1.37%.

GRAFT theo dataset (rel so với CatBoost; γ của 5 seed):

| Dataset | rel | γ |
|---|---|---|
| eye_movements ⚠ | −17.97% | 1, 1, 1, 1, 1 |
| elevators | −7.80% | 1, 1, 1, 1, 1 |
| electricity | −4.48% | 0, 0, 0, 1, 1 |
| pol | −1.86% | 0, 0, 0.23, 0.22, 0.23 |
| houses | −1.63% | 0, 0, 1, 0, 1 |
| california | −1.51% | 1, 0, 1, 1, 1 |
| wine_quality | −0.69% | 0, 0.04, 0.88, 0, 0 |
| Ailerons, Bike_Sharing_Demand, credit | −0.06 … −0.04% | phần lớn 0 |
| MagicTelescope, house_16H, diamonds | 0.00% | 0 ở mọi seed |
| cpu_act | +0.29% | 0, 0, 0.78, 1, 1 |

Cơ chế khớp với lý thuyết (Mệnh đề 3, 5): cổng tắt hẳn ở nơi CatBoost đã gần tối ưu và bật ở nơi vòng 8 thấy
GP mạnh hơn (elevators, electricity, houses, wine). Lỗ hổng còn lại: cpu_act, nơi LOO trên tập huấn luyện chọn
γ > 0 nhưng tập kiểm tra tệ hơn một chút.

OQB thăm dò vs đối chứng OQB_UNIFORM (cùng đường ống, ngưỡng đều): 8/2/4, −0.13%, p = 0.10; bản thân OQB_UNIFORM so
với CatBoost: 8/2/4, −0.23%. Phần lớn "lợi ích" của OQB trên 14 dataset không đến từ mật độ tối ưu.

## 3. Kiểm định xác nhận OQB trên 21 dataset chưa dùng (Bổ sung 1) — TRƯỢT

| So với | Thắng/Hoà/Thua | rel trung bình | trung vị | 95% CI | p một phía | Holm |
|---|---|---|---|---|---|---|
| CatBoost | 9/3/9 | −1.93% | 0.00% | [−6.36, +0.56]% | 0.50 | 0.50 |
| LightGBM | 16/0/5 | −4.57% | −1.19% | [−10.46, −0.81]% | 0.018 | 0.035 |
| XGBoost | 20/0/1 | −5.10% | −1.67% | [−10.49, −1.56]% | 0.0002 | 0.0005 |
| OQB_UNIFORM | 11/3/7 | −1.81% | −0.09% | [−5.22, +0.15]% | 0.20 | — |

C1 FAIL, C2 FAIL, C3 PASS → **OQB: Failed.** Trung bình −1.93% chỉ do một dataset (Brazilian_houses −43.7%; bỏ nó:
8/3/9, +0.15%). Thắng LightGBM và XGBoost là thừa hưởng từ CatBoost: chính CatBoost thắng hai baseline này trên
cùng 21 dataset (17/4 và 20/1).

## 4. Kiểm định xác nhận GRAFT trên 21 dataset chưa dùng (Bổ sung 2) — ĐẠT

C1 PASS, C2 PASS, C3 PASS → **GRAFT: Promising** (theo luật đã ghi trong Bổ sung 2 trước khi chạy).

`datasets used 21 dropped []`

| So với | Thắng/Hoà/Thua | rel trung bình | trung vị | 95% CI | p một phía | Holm | rank-biserial |
|---|---|---|---|---|---|---|---|
| CatBoost | 13/4/4 | -1.04% | -0.08% | [-2.65, +0.02]% | 0.0284 | 0.0284 | +0.53 |
| LightGBM | 19/0/2 | -3.23% | -1.27% | [-5.07, -1.57]% | 0.0001 | 0.0001 | +0.87 |
| XGBoost | 20/0/1 | -3.39% | -1.71% | [-5.67, -1.13]% | < 0.0001 | < 0.0001 | +0.98 |

C1 PASS, C2 PASS, C3 PASS. Không baseline nào tốt hơn GRAFT có ý nghĩa (p_Holm hai phía ở phía 'GRAFT tệ hơn' = 1 cho cả ba).

Độ bền (mô tả, không phải cổng): without nyc-taxi-green-dec-2016 vs CatBoost W/T/L 12/4/4 mean -0.35% p<0.0523.

GRAFT theo dataset (rel so với CatBoost, trung bình 5 seed; γ trung bình; thời gian huấn luyện trung vị):

| Dataset | rel | γ trung bình | thời gian |
|---|---|---|---|
| nyc-taxi-green-dec-2016 | -14.72% | 1.00 | 51 s |
| MiniBooNE | -4.00% | 0.84 | 259 s |
| house_sales | -2.01% | 0.57 | 83 s |
| pol_reg | -1.24% | 0.77 | 150 s |
| abalone | -1.10% | 0.58 | 36 s |
| covertype | -0.61% | 0.40 | 68 s |
| Higgs | -0.50% | 0.73 | 123 s |
| delays_zurich_transport | -0.26% | 0.76 | 44 s |
| medical_charges | -0.10% | 0.44 | 17 s |
| MiamiHousing2016 | -0.08% | 0.17 | 76 s |
| Brazilian_houses | -0.08% | 0.73 | 50 s |
| default-of-credit-card-clients | -0.07% | 0.19 | 109 s |
| yprop_4_1 | -0.01% | 0.20 | 205 s |
| bank-marketing | +0.00% | 0.00 | 39 s |
| heloc | +0.00% | 0.20 | 115 s |
| house_16H_reg | +0.00% | 0.00 | 88 s |
| superconduct | +0.00% | 0.00 | 486 s |
| sulfur | +0.03% | 0.63 | 35 s |
| Diabetes130US | +0.07% | 0.20 | 43 s |
| jannis | +0.31% | 0.80 | 299 s |
| Bioresponse | +2.56% | 0.24 | 1813 s |

Thời gian huấn luyện trung vị trên toàn bộ: 83 s.

Đọc kết quả cho đúng:

- Cả 21 dataset đều có đủ 5 seed ok, không dataset nào bị loại. Bioresponse (419 đặc trưng) chạy một mình như đã
  ghi trong Bổ sung 2, mất khoảng 30 phút mỗi seed, và là dataset thua nhiều nhất (+2.56%).
- So với CatBoost, kết quả qua cổng C1 nhưng không mạnh: p = 0.028, khoảng tin cậy bootstrap của rel trung bình
  chạm 0 ([−2.65, +0.02]%), trung vị chỉ −0.08%. Bỏ nyc-taxi (dataset lợi nhiều nhất) thì p = 0.052 — chỉ là
  kiểm tra độ bền mô tả, không phải cổng, nhưng cho thấy lợi thế so với CatBoost mong manh.
- So với LightGBM và XGBoost, lợi thế rõ (19/2 và 20/1), nhưng phần lớn là thừa hưởng từ CatBoost: chính CatBoost
  đã thắng hai baseline này 17/4 và 20/1 trên cùng 21 dataset.


## 5. Chi phí

GRAFT: thời gian huấn luyện cấu hình được chọn (kể cả thiết lập) trung vị 91 s trên 14 dataset, so với vài giây của
CatBoost — khoảng 5–6 lần fit CatBoost cho phần dư chéo cộng một phân tích Cholesky n×n (n ≤ 5000). Bộ nhớ O(n²)
(≈ 0.2 GB mỗi ma trận) và O(d·m²) cho ML-II (≈ 7 GB với 419 đặc trưng). OQB và SCD: 1–2 s.
