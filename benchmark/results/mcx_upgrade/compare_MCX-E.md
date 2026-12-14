# MCX-E so với benchmark v1.0

- Số bộ dữ liệu: 14/14
- Hạng trung bình trong 11 thuật toán: 2.14
- Số bộ đứng hạng 1: 7; số bộ thắng baseline tốt nhất: 7
- Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: -0.20% (âm = tốt hơn)
- Độ lệch chuẩn trung bình qua seed: MCX-E 0.0057, baseline tốt nhất 0.0049
- Thời gian train (trung vị, so với baseline tốt nhất): ×8.61; thời gian dự đoán: ×0.23
- Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric chính đều càng cao càng tốt).

## Từng bộ dữ liệu

| Dataset | Metric | MCX-E | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |
|---|---|---:|---:|---|---:|---:|---:|
| electricity | Accuracy | 0.8313 ± 0.0039 | 4 | RandomForest | 0.8411 | -0.0098 | +6.19% |
| MagicTelescope | Accuracy | 0.8564 ± 0.0053 | 1 | MLP | 0.8543 | +0.0021 | -1.43% |
| house_16H | Accuracy | 0.8788 ± 0.0029 | 1 | LightGBM | 0.8782 | +0.0006 | -0.49% |
| pol | Accuracy | 0.9888 ± 0.0015 | 1 | CatBoost | 0.9858 | +0.0031 | -21.56% |
| credit | Accuracy | 0.7745 ± 0.0054 | 2 | CatBoost | 0.7762 | -0.0018 | +0.79% |
| eye_movements | Accuracy | 0.6062 ± 0.0114 | 5 | ExtraTrees | 0.6567 | -0.0506 | +14.73% |
| california | Accuracy | 0.8951 ± 0.0036 | 1 | CatBoost | 0.8942 | +0.0009 | -0.83% |
| cpu_act | R² | 0.9832 ± 0.0028 | 2 | ExtraTrees | 0.9835 | -0.0003 | +1.53% |
| elevators | R² | 0.9081 ± 0.0048 | 1 | MLP | 0.8992 | +0.0089 | -8.82% |
| Ailerons | R² | 0.8486 ± 0.0048 | 1 | CatBoost | 0.8456 | +0.0030 | -1.93% |
| houses | R² | 0.8303 ± 0.0098 | 1 | CatBoost | 0.8278 | +0.0026 | -1.49% |
| wine_quality | R² | 0.4580 ± 0.0147 | 4 | ExtraTrees | 0.5053 | -0.0474 | +9.57% |
| Bike_Sharing_Demand | R² | 0.6893 ± 0.0074 | 2 | CatBoost | 0.6908 | -0.0016 | +0.51% |
| diamonds | R² | 0.9433 ± 0.0019 | 4 | ExtraTrees | 0.9435 | -0.0002 | +0.41% |

## So với từng baseline

| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| DecisionTree | 14/14 | +0.0693 | -29.96% | 1.00 | 0.0001 |
| MLP | 14/14 | +0.0254 | -17.98% | 0.96 | 0.0001 |
| SVM | 14/14 | +0.0361 | -20.53% | 1.00 | 0.0001 |
| Linear | 14/14 | +0.1210 | -43.56% | 1.00 | 0.0001 |
| kNN | 13/14 | +0.0777 | -36.09% | 0.94 | 0.0004 |
| LightGBM | 12/14 | +0.0073 | -6.91% | 0.73 | 0.0067 |
| CatBoost | 11/14 | +0.0028 | -3.62% | 0.63 | 0.0906 |
| RandomForest | 11/14 | +0.0092 | -8.88% | 0.73 | 0.2166 |
| XGBoost | 11/14 | +0.0087 | -9.29% | 0.81 | 0.0134 |
| ExtraTrees | 10/14 | +0.0059 | -6.79% | 0.79 | 0.1353 |

## Xếp hạng 11 thuật toán

| Thuật toán | Hạng TB | Số lần hạng 1 |
|---|---:|---:|
| MCX-E | 2.14 | 7 |
| CatBoost | 2.93 | 2 |
| LightGBM | 4.14 | 0 |
| ExtraTrees | 4.29 | 4 |
| RandomForest | 4.71 | 1 |
| XGBoost | 4.71 | 0 |
| MLP | 6.50 | 0 |
| SVM | 7.64 | 0 |
| DecisionTree | 9.07 | 0 |
| kNN | 9.50 | 0 |
| Linear | 10.36 | 0 |
