# BLD so với benchmark v1.0

- Số bộ dữ liệu: 14/14
- Hạng trung bình trong 11 thuật toán: 2.21
- Số bộ đứng hạng 1: 8; số bộ thắng baseline tốt nhất: 7
- Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: +1.88% (âm = tốt hơn)
- Độ lệch chuẩn trung bình qua seed: BLD 0.0052, baseline tốt nhất 0.0049
- Thời gian train (trung vị, so với baseline tốt nhất): ×4.74; thời gian dự đoán: ×1.19
- Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric chính đều càng cao càng tốt).

## Từng bộ dữ liệu

| Dataset | Metric | BLD | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |
|---|---|---:|---:|---|---:|---:|---:|
| electricity | Accuracy | 0.8344 ± 0.0030 | 3 | RandomForest | 0.8411 | -0.0067 | +4.23% |
| MagicTelescope | Accuracy | 0.8590 ± 0.0033 | 1 | MLP | 0.8543 | +0.0048 | -3.27% |
| house_16H | Accuracy | 0.8787 ± 0.0021 | 1 | LightGBM | 0.8782 | +0.0005 | -0.39% |
| pol | Accuracy | 0.9858 ± 0.0018 | 1 | CatBoost | 0.9858 | +0.0000 | +0.00% |
| credit | Accuracy | 0.7764 ± 0.0050 | 1 | CatBoost | 0.7762 | +0.0001 | -0.05% |
| eye_movements | Accuracy | 0.6080 ± 0.0110 | 5 | ExtraTrees | 0.6567 | -0.0487 | +14.19% |
| california | Accuracy | 0.8940 ± 0.0057 | 2 | CatBoost | 0.8942 | -0.0002 | +0.23% |
| cpu_act | R² | 0.9821 ± 0.0035 | 3 | ExtraTrees | 0.9835 | -0.0013 | +8.13% |
| elevators | R² | 0.9054 ± 0.0039 | 1 | MLP | 0.8992 | +0.0062 | -6.20% |
| Ailerons | R² | 0.8478 ± 0.0033 | 1 | CatBoost | 0.8456 | +0.0021 | -1.39% |
| houses | R² | 0.8300 ± 0.0087 | 1 | CatBoost | 0.8278 | +0.0022 | -1.27% |
| wine_quality | R² | 0.4498 ± 0.0113 | 4 | ExtraTrees | 0.5053 | -0.0555 | +11.23% |
| Bike_Sharing_Demand | R² | 0.6911 ± 0.0070 | 1 | CatBoost | 0.6908 | +0.0003 | -0.09% |
| diamonds | R² | 0.9430 ± 0.0028 | 6 | ExtraTrees | 0.9435 | -0.0005 | +0.93% |

## So với từng baseline

| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| DecisionTree | 14/14 | +0.0688 | -28.96% | 1.00 | 0.0001 |
| MLP | 14/14 | +0.0249 | -17.35% | 1.00 | 0.0001 |
| SVM | 14/14 | +0.0356 | -19.19% | 1.00 | 0.0001 |
| Linear | 14/14 | +0.1205 | -43.35% | 1.00 | 0.0001 |
| kNN | 13/14 | +0.0773 | -35.55% | 0.94 | 0.0004 |
| XGBoost | 12/14 | +0.0083 | -7.73% | 0.84 | 0.0085 |
| LightGBM | 12/14 | +0.0069 | -5.16% | 0.76 | 0.0040 |
| ExtraTrees | 10/14 | +0.0054 | -4.79% | 0.70 | 0.1726 |
| RandomForest | 10/14 | +0.0088 | -7.13% | 0.71 | 0.1937 |
| CatBoost | 9/14 | +0.0023 | -1.60% | 0.67 | 0.0277 |

## Xếp hạng 11 thuật toán

| Thuật toán | Hạng TB | Số lần hạng 1 |
|---|---:|---:|
| BLD | 2.21 | 8 |
| CatBoost | 2.79 | 2 |
| LightGBM | 4.14 | 0 |
| ExtraTrees | 4.29 | 4 |
| RandomForest | 4.64 | 1 |
| XGBoost | 4.79 | 0 |
| MLP | 6.50 | 0 |
| SVM | 7.64 | 0 |
| DecisionTree | 9.07 | 0 |
| kNN | 9.50 | 0 |
| Linear | 10.36 | 0 |
