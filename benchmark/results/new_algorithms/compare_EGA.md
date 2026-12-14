# EGA so với benchmark v1.0

- Số bộ dữ liệu: 14/14
- Hạng trung bình trong 11 thuật toán: 2.50
- Số bộ đứng hạng 1: 5; số bộ thắng baseline tốt nhất: 5
- Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: +0.17% (âm = tốt hơn)
- Độ lệch chuẩn trung bình qua seed: EGA 0.0065, baseline tốt nhất 0.0049
- Thời gian train (trung vị, so với baseline tốt nhất): ×6.79; thời gian dự đoán: ×0.31
- Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric chính đều càng cao càng tốt).

## Từng bộ dữ liệu

| Dataset | Metric | EGA | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |
|---|---|---:|---:|---|---:|---:|---:|
| electricity | Accuracy | 0.8302 ± 0.0037 | 5 | RandomForest | 0.8411 | -0.0110 | +6.90% |
| MagicTelescope | Accuracy | 0.8564 ± 0.0049 | 1 | MLP | 0.8543 | +0.0021 | -1.45% |
| house_16H | Accuracy | 0.8769 ± 0.0053 | 3 | LightGBM | 0.8782 | -0.0013 | +1.08% |
| pol | Accuracy | 0.9886 ± 0.0020 | 1 | CatBoost | 0.9858 | +0.0028 | -19.72% |
| credit | Accuracy | 0.7744 ± 0.0062 | 2 | CatBoost | 0.7762 | -0.0019 | +0.84% |
| eye_movements | Accuracy | 0.6106 ± 0.0128 | 5 | ExtraTrees | 0.6567 | -0.0461 | +13.43% |
| california | Accuracy | 0.8926 ± 0.0046 | 2 | CatBoost | 0.8942 | -0.0016 | +1.55% |
| cpu_act | R² | 0.9834 ± 0.0028 | 2 | ExtraTrees | 0.9835 | -0.0001 | +0.38% |
| elevators | R² | 0.9077 ± 0.0049 | 1 | MLP | 0.8992 | +0.0086 | -8.48% |
| Ailerons | R² | 0.8482 ± 0.0049 | 1 | CatBoost | 0.8456 | +0.0026 | -1.67% |
| houses | R² | 0.8306 ± 0.0101 | 1 | CatBoost | 0.8278 | +0.0028 | -1.63% |
| wine_quality | R² | 0.4570 ± 0.0187 | 4 | ExtraTrees | 0.5053 | -0.0484 | +9.78% |
| Bike_Sharing_Demand | R² | 0.6880 ± 0.0080 | 2 | CatBoost | 0.6908 | -0.0028 | +0.92% |
| diamonds | R² | 0.9432 ± 0.0020 | 5 | ExtraTrees | 0.9435 | -0.0003 | +0.53% |

## So với từng baseline

| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| DecisionTree | 14/14 | +0.0690 | -29.72% | 1.00 | 0.0001 |
| MLP | 14/14 | +0.0251 | -17.72% | 0.97 | 0.0001 |
| SVM | 14/14 | +0.0358 | -20.21% | 1.00 | 0.0001 |
| Linear | 14/14 | +0.1207 | -43.36% | 1.00 | 0.0001 |
| kNN | 13/14 | +0.0774 | -35.86% | 0.96 | 0.0004 |
| XGBoost | 11/14 | +0.0084 | -8.93% | 0.77 | 0.0166 |
| ExtraTrees | 10/14 | +0.0056 | -6.44% | 0.71 | 0.1531 |
| LightGBM | 10/14 | +0.0071 | -6.55% | 0.71 | 0.0134 |
| RandomForest | 10/14 | +0.0089 | -8.53% | 0.70 | 0.2412 |
| CatBoost | 9/14 | +0.0025 | -3.23% | 0.61 | 0.1937 |

## Xếp hạng 11 thuật toán

| Thuật toán | Hạng TB | Số lần hạng 1 |
|---|---:|---:|
| EGA | 2.50 | 5 |
| CatBoost | 2.79 | 3 |
| LightGBM | 4.00 | 1 |
| ExtraTrees | 4.29 | 4 |
| RandomForest | 4.64 | 1 |
| XGBoost | 4.71 | 0 |
| MLP | 6.50 | 0 |
| SVM | 7.64 | 0 |
| DecisionTree | 9.07 | 0 |
| kNN | 9.50 | 0 |
| Linear | 10.36 | 0 |
