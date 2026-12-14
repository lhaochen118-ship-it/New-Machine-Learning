# RAND so với benchmark v1.0

- Số bộ dữ liệu: 14/14
- Hạng trung bình trong 11 thuật toán: 3.07
- Số bộ đứng hạng 1: 2; số bộ thắng baseline tốt nhất: 2
- Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: +4.31% (âm = tốt hơn)
- Độ lệch chuẩn trung bình qua seed: RAND 0.0055, baseline tốt nhất 0.0049
- Thời gian train (trung vị, so với baseline tốt nhất): ×0.76; thời gian dự đoán: ×0.31
- Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric chính đều càng cao càng tốt).

## Từng bộ dữ liệu

| Dataset | Metric | RAND | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |
|---|---|---:|---:|---|---:|---:|---:|
| electricity | Accuracy | 0.8310 ± 0.0034 | 4 | RandomForest | 0.8411 | -0.0101 | +6.34% |
| MagicTelescope | Accuracy | 0.8526 ± 0.0031 | 3 | MLP | 0.8543 | -0.0017 | +1.18% |
| house_16H | Accuracy | 0.8779 ± 0.0030 | 2 | LightGBM | 0.8782 | -0.0003 | +0.23% |
| pol | Accuracy | 0.9861 ± 0.0026 | 1 | CatBoost | 0.9858 | +0.0003 | -2.29% |
| credit | Accuracy | 0.7768 ± 0.0037 | 1 | CatBoost | 0.7762 | +0.0006 | -0.25% |
| eye_movements | Accuracy | 0.6047 ± 0.0105 | 6 | ExtraTrees | 0.6567 | -0.0520 | +15.15% |
| california | Accuracy | 0.8939 ± 0.0065 | 2 | CatBoost | 0.8942 | -0.0003 | +0.30% |
| cpu_act | R² | 0.9821 ± 0.0038 | 3 | ExtraTrees | 0.9835 | -0.0014 | +8.19% |
| elevators | R² | 0.8845 ± 0.0054 | 4 | MLP | 0.8992 | -0.0146 | +14.51% |
| Ailerons | R² | 0.8440 ± 0.0048 | 2 | CatBoost | 0.8456 | -0.0016 | +1.04% |
| houses | R² | 0.8264 ± 0.0098 | 2 | CatBoost | 0.8278 | -0.0014 | +0.80% |
| wine_quality | R² | 0.4398 ± 0.0122 | 5 | ExtraTrees | 0.5053 | -0.0655 | +13.25% |
| Bike_Sharing_Demand | R² | 0.6881 ± 0.0062 | 2 | CatBoost | 0.6908 | -0.0027 | +0.88% |
| diamonds | R² | 0.9430 ± 0.0021 | 6 | ExtraTrees | 0.9435 | -0.0005 | +0.97% |

## So với từng baseline

| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| DecisionTree | 14/14 | +0.0649 | -27.81% | 1.00 | 0.0001 |
| Linear | 14/14 | +0.1166 | -41.81% | 1.00 | 0.0001 |
| kNN | 13/14 | +0.0734 | -34.36% | 0.93 | 0.0004 |
| SVM | 13/14 | +0.0318 | -17.05% | 0.94 | 0.0002 |
| MLP | 12/14 | +0.0210 | -14.92% | 0.89 | 0.0031 |
| XGBoost | 11/14 | +0.0044 | -5.64% | 0.74 | 0.0353 |
| LightGBM | 11/14 | +0.0030 | -3.08% | 0.74 | 0.0245 |
| ExtraTrees | 10/14 | +0.0016 | -3.03% | 0.67 | 0.1937 |
| RandomForest | 10/14 | +0.0049 | -5.47% | 0.71 | 0.2676 |
| CatBoost | 3/14 | -0.0016 | +0.67% | 0.33 | 0.0107 |

## Xếp hạng 11 thuật toán

| Thuật toán | Hạng TB | Số lần hạng 1 |
|---|---:|---:|
| CatBoost | 2.36 | 4 |
| RAND | 3.07 | 2 |
| LightGBM | 4.07 | 1 |
| ExtraTrees | 4.29 | 4 |
| RandomForest | 4.64 | 1 |
| XGBoost | 4.71 | 0 |
| MLP | 6.36 | 2 |
| SVM | 7.57 | 0 |
| DecisionTree | 9.07 | 0 |
| kNN | 9.50 | 0 |
| Linear | 10.36 | 0 |
