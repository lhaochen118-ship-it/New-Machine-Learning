# MCX so với benchmark v1.0

- Số bộ dữ liệu: 14/14
- Hạng trung bình trong 11 thuật toán: 2.36
- Số bộ đứng hạng 1: 4; số bộ thắng baseline tốt nhất: 1
- Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: +3.64% (âm = tốt hơn)
- Độ lệch chuẩn trung bình qua seed: MCX 0.0055, baseline tốt nhất 0.0049
- Thời gian train (trung vị, so với baseline tốt nhất): ×7.95; thời gian dự đoán: ×0.32
- Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric chính đều càng cao càng tốt).

## Từng bộ dữ liệu

| Dataset | Metric | MCX | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |
|---|---|---:|---:|---|---:|---:|---:|
| electricity | Accuracy | 0.8341 ± 0.0039 | 3 | RandomForest | 0.8411 | -0.0070 | +4.43% |
| MagicTelescope | Accuracy | 0.8532 ± 0.0029 | 2 | MLP | 0.8543 | -0.0011 | +0.74% |
| house_16H | Accuracy | 0.8781 ± 0.0019 | 2 | LightGBM | 0.8782 | -0.0001 | +0.10% |
| pol | Accuracy | 0.9858 ± 0.0025 | 1 | CatBoost | 0.9858 | +0.0000 | +0.00% |
| credit | Accuracy | 0.7741 ± 0.0033 | 2 | CatBoost | 0.7762 | -0.0021 | +0.95% |
| eye_movements | Accuracy | 0.6080 ± 0.0107 | 5 | ExtraTrees | 0.6567 | -0.0487 | +14.19% |
| california | Accuracy | 0.8942 ± 0.0058 | 1 | CatBoost | 0.8942 | +0.0000 | +0.00% |
| cpu_act | R² | 0.9822 ± 0.0042 | 2 | ExtraTrees | 0.9835 | -0.0013 | +7.80% |
| elevators | R² | 0.8891 ± 0.0053 | 2 | MLP | 0.8992 | -0.0101 | +10.00% |
| Ailerons | R² | 0.8459 ± 0.0041 | 1 | CatBoost | 0.8456 | +0.0002 | -0.16% |
| houses | R² | 0.8278 ± 0.0100 | 1 | CatBoost | 0.8278 | +0.0000 | +0.00% |
| wine_quality | R² | 0.4461 ± 0.0117 | 4 | ExtraTrees | 0.5053 | -0.0592 | +11.98% |
| Bike_Sharing_Demand | R² | 0.6901 ± 0.0079 | 2 | CatBoost | 0.6908 | -0.0008 | +0.24% |
| diamonds | R² | 0.9432 ± 0.0022 | 5 | ExtraTrees | 0.9435 | -0.0003 | +0.62% |

## So với từng baseline

| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| DecisionTree | 14/14 | +0.0664 | -28.17% | 1.00 | 0.0001 |
| Linear | 14/14 | +0.1181 | -42.28% | 1.00 | 0.0001 |
| SVM | 14/14 | +0.0332 | -17.62% | 1.00 | 0.0001 |
| kNN | 13/14 | +0.0749 | -34.78% | 0.94 | 0.0004 |
| XGBoost | 12/14 | +0.0058 | -6.23% | 0.81 | 0.0085 |
| MLP | 12/14 | +0.0225 | -15.62% | 0.86 | 0.0017 |
| LightGBM | 11/14 | +0.0045 | -3.67% | 0.79 | 0.0107 |
| ExtraTrees | 10/14 | +0.0030 | -3.54% | 0.71 | 0.1937 |
| RandomForest | 10/14 | +0.0064 | -5.97% | 0.76 | 0.2166 |
| CatBoost | 3/14 | -0.0001 | +0.05% | 0.07 | 0.6002 |

## Xếp hạng 11 thuật toán

| Thuật toán | Hạng TB | Số lần hạng 1 |
|---|---:|---:|
| CatBoost | 2.36 | 5 |
| MCX | 2.36 | 4 |
| LightGBM | 4.07 | 1 |
| ExtraTrees | 4.29 | 4 |
| RandomForest | 4.64 | 1 |
| XGBoost | 4.79 | 0 |
| MLP | 6.36 | 2 |
| SVM | 7.64 | 0 |
| DecisionTree | 9.07 | 0 |
| kNN | 9.50 | 0 |
| Linear | 10.36 | 0 |
