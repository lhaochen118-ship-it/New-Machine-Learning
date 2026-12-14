# Nghiên cứu EGA: kết quả theo PREREG.md (tự sinh bởi analyze.py)

## S. Dữ liệu tổng hợp

| bài toán | W | n | CB | EGA | RAND | ORACLE | EGA vs CB (trung vị) | sin góc |
|---|---|---|---|---|---|---|---|---|
| reg g1 | oblique | 1000 | 0.280 | 0.099 | 0.283 | 0.094 | -64.8% | 0.063 |
| reg g1 | oblique | 5000 | 0.213 | 0.055 | 0.206 | 0.052 | -75.4% | 0.034 |
| reg g1 | axis | 1000 | 0.093 | 0.087 | 0.094 | 0.084 | -6.9% | 0.014 |
| reg g1 | axis | 5000 | 0.052 | 0.052 | 0.052 | 0.049 | -3.1% | 0.009 |
| reg g2 | oblique | 1000 | 0.638 | 0.301 | 0.639 | 0.250 | -52.1% | 0.234 |
| reg g2 | oblique | 5000 | 0.447 | 0.152 | 0.457 | 0.130 | -66.5% | 0.091 |
| reg g2 | axis | 1000 | 0.245 | 0.230 | 0.244 | 0.229 | -5.4% | 0.026 |
| reg g2 | axis | 5000 | 0.132 | 0.131 | 0.139 | 0.130 | -1.2% | 0.011 |
| clf g1 | oblique | 1000 | 0.139 | 0.110 | 0.140 | 0.104 | -18.3% | 0.131 |
| clf g1 | oblique | 5000 | 0.119 | 0.107 | 0.120 | 0.106 | -13.5% | 0.054 |
| clf g1 | axis | 1000 | 0.108 | 0.108 | 0.109 | 0.109 | -0.7% | 0.040 |
| clf g1 | axis | 5000 | 0.109 | 0.108 | 0.108 | 0.109 | -0.2% | 0.020 |

- S1: EGA < CB ở 100% ô xiên, giảm trung vị 65.6% → ĐẠT
- S2: trục, trung vị thay đổi -3.80% → TRƯỢT
- S3: EGA < RAND ở 100% ô xiên → ĐẠT
- S4: sin góc trung bình (xiên, n=5000) 0.064 → ĐẠT
- S5: lợi ích ở W xiên lớn hơn ở W trục cho mọi (g, n) → ĐẠT

## A. Ablation trên 14 bộ

| biến thể | so với | thắng | TB | trung vị | p (một phía) |
|---|---|---|---|---|---|
| EGA_K1 | CatBoost | 10/14 | -2.76% | -0.67% | 0.034 |
| EGA | CatBoost | 9/14 | -3.23% | -1.41% | 0.052 |
| EGA_K5 | CatBoost | 9/14 | -3.69% | -0.18% | 0.121 |
| EGA_PCA | CatBoost | 5/14 | +1.74% | +0.59% | 0.961 |
| EGA | EGA_PCA | 10/14 | -4.53% | -1.53% | 0.015 |
| EGA_PLGB | CatBoost | 10/14 | -2.70% | -0.67% | 0.068 |
| EGA_PLGB | EGA | 7/14 | +0.70% | -0.14% | 0.548 |
| LGB_EGA | LightGBM | 10/14 | -3.99% | -1.02% | 0.097 |
| EGA_K1 | EGA | 8/14 | +0.59% | -0.10% | 0.620 |
| EGA_K5 | EGA | 8/14 | -0.58% | -0.42% | 0.271 |

- A1: số bộ kém CatBoost: {'EGA_K1': 4, 'EGA_K5': 5} → ĐẠT
- A2: EGA thắng PCA 10/14, p=0.015 → ĐẠT
- A3: mồi LightGBM thắng CatBoost 10/14, trung vị |chênh với EGA| 1.14% → TRƯỢT
- A4: EGA trên LightGBM thắng LightGBM 10/14, p=0.097 → TRƯỢT

## E. Benchmark mở rộng 35 bộ

- E1: EGA thắng CatBoost 22/35, TB -3.52%, trung vị -0.37%, p=0.048 → ĐẠT
- E2: EGA thắng RAND 23/35, p=0.010 → ĐẠT
- Riêng 21 bộ mới: EGA thắng CatBoost 13/21, TB -3.72%, p=0.196
- E3 hạng trung bình: CatBoost 1.91, LightGBM 2.89, XGBoost 3.40, EGA 1.80

| bộ | EGA vs CatBoost |
|---|---|
| Brazilian_houses (mới) | -43.46% |
| pol_reg (mới) | -34.78% |
| pol | -19.72% |
| elevators | -16.81% |
| cpu_act | -6.88% |
| sulfur (mới) | -3.68% |
| abalone (mới) | -2.29% |
| MagicTelescope | -2.18% |
| wine_quality | -1.96% |
| nyc-taxi-green-dec-2016 (mới) | -1.93% |
| Ailerons | -1.67% |
| houses | -1.63% |
| covertype (mới) | -1.22% |
| jannis (mới) | -1.20% |
| eye_movements | -1.20% |
| Higgs (mới) | -0.48% |
| default-of-credit-card-clients (mới) | -0.43% |
| house_16H_reg (mới) | -0.37% |
| superconduct (mới) | -0.22% |
| yprop_4_1 (mới) | -0.17% |
| delays_zurich_transport (mới) | -0.12% |
| diamonds | -0.09% |
| heloc (mới) | +0.05% |
| medical_charges (mới) | +0.42% |
| house_16H | +0.75% |
| credit | +0.84% |
| Bike_Sharing_Demand | +0.92% |
| Diabetes130US (mới) | +1.08% |
| house_sales (mới) | +1.26% |
| bank-marketing (mới) | +1.31% |
| california | +1.55% |
| MiamiHousing2016 (mới) | +1.66% |
| electricity | +2.81% |
| Bioresponse (mới) | +3.23% |
| MiniBooNE (mới) | +3.30% |

- D1 (khám phá): Spearman(độ xiên O, sai số tương đối) = 0.358, p=0.035 trên 35 bộ → TRƯỢT

## F. EGA-2 (EGA2.md)

- F1: 14 bộ, EGA-2 thắng CatBoost 8/14, TB -1.70%, p=0.086 → TRƯỢT
- F2: số bộ kém CatBoost > 1%: EGA-2 0, EGA 2 → ĐẠT
- F3: 35 bộ, thắng CatBoost 21/35, TB -1.44%, trung vị -0.11%, p=0.0420 → TRƯỢT
- F4: 35 bộ, EGA-2 thắng EGA 15/35, TB +3.17% → TRƯỢT
- Cấu hình được chọn có thêm cột: 71/175 lần chạy

| bộ | EGA-2 vs CatBoost | EGA vs CatBoost |
|---|---|---|
| Brazilian_houses | -24.81% | -43.46% |
| elevators | -18.32% | -16.81% |
| cpu_act | -3.17% | -6.88% |
| MiniBooNE | -2.09% | +3.30% |
| abalone | -2.03% | -2.29% |
| house_16H_reg | -1.44% | -0.37% |
| eye_movements | -1.37% | -1.20% |
| pol_reg | -1.16% | -34.78% |
| california | -0.76% | +1.55% |
| wine_quality | -0.65% | -1.96% |
| MagicTelescope | -0.54% | -2.18% |
| MiamiHousing2016 | -0.52% | +1.66% |
| Ailerons | -0.51% | -1.67% |
| nyc-taxi-green-dec-2016 | -0.45% | -1.93% |
| sulfur | -0.44% | -3.68% |
| superconduct | -0.32% | -0.22% |
| jannis | -0.27% | -1.20% |
| Diabetes130US | -0.11% | +1.08% |
| Higgs | -0.09% | -0.48% |
| delays_zurich_transport | -0.05% | -0.12% |
| pol | -0.00% | -19.72% |
| credit | +0.04% | +0.84% |
| houses | +0.04% | -1.63% |
| heloc | +0.09% | +0.05% |
| diamonds | +0.11% | -0.09% |
| default-of-credit-card-clients | +0.15% | -0.43% |
| house_sales | +0.27% | +1.26% |
| Bike_Sharing_Demand | +0.28% | +0.92% |
| electricity | +0.31% | +2.81% |
| yprop_4_1 | +0.33% | -0.17% |
| medical_charges | +0.59% | +0.42% |
| bank-marketing | +0.67% | +1.31% |
| house_16H | +0.72% | +0.75% |
| covertype | +2.33% | -1.22% |
| Bioresponse | +2.85% | +3.23% |

