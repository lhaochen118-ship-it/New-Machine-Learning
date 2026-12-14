# WOS so với benchmark v1.0

- Số bộ dữ liệu: 14/14
- Hạng trung bình trong 11 thuật toán: 3.86
- Số bộ đứng hạng 1: 0; số bộ thắng baseline tốt nhất: 0
- Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: +8.08% (âm = tốt hơn)
- Độ lệch chuẩn trung bình qua seed: WOS 0.0061, baseline tốt nhất 0.0049
- Thời gian train (trung vị, so với baseline tốt nhất): ×0.98; thời gian dự đoán: ×1.68
- Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric chính đều càng cao càng tốt).

## Từng bộ dữ liệu

| Dataset | Metric | WOS | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |
|---|---|---:|---:|---|---:|---:|---:|
| electricity | Accuracy | 0.8199 ± 0.0038 | 6 | RandomForest | 0.8411 | -0.0212 | +13.34% |
| MagicTelescope | Accuracy | 0.8515 ± 0.0029 | 3 | MLP | 0.8543 | -0.0028 | +1.92% |
| house_16H | Accuracy | 0.8767 ± 0.0011 | 3 | LightGBM | 0.8782 | -0.0015 | +1.22% |
| pol | Accuracy | 0.9823 ± 0.0018 | 5 | CatBoost | 0.9858 | -0.0035 | +24.31% |
| credit | Accuracy | 0.7752 ± 0.0043 | 2 | CatBoost | 0.7762 | -0.0011 | +0.48% |
| eye_movements | Accuracy | 0.6071 ± 0.0216 | 5 | ExtraTrees | 0.6567 | -0.0496 | +14.46% |
| california | Accuracy | 0.8924 ± 0.0050 | 3 | CatBoost | 0.8942 | -0.0018 | +1.70% |
| cpu_act | R² | 0.9816 ± 0.0016 | 4 | ExtraTrees | 0.9835 | -0.0019 | +11.44% |
| elevators | R² | 0.8783 ± 0.0047 | 4 | MLP | 0.8992 | -0.0209 | +20.72% |
| Ailerons | R² | 0.8442 ± 0.0045 | 2 | CatBoost | 0.8456 | -0.0015 | +0.95% |
| houses | R² | 0.8178 ± 0.0083 | 3 | CatBoost | 0.8278 | -0.0099 | +5.77% |
| wine_quality | R² | 0.4308 ± 0.0158 | 6 | ExtraTrees | 0.5053 | -0.0745 | +15.07% |
| Bike_Sharing_Demand | R² | 0.6876 ± 0.0070 | 2 | CatBoost | 0.6908 | -0.0033 | +1.06% |
| diamonds | R² | 0.9432 ± 0.0024 | 6 | ExtraTrees | 0.9435 | -0.0004 | +0.65% |

## So với từng baseline

| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| DecisionTree | 14/14 | +0.0619 | -25.72% | 1.00 | 0.0001 |
| Linear | 14/14 | +0.1136 | -40.64% | 1.00 | 0.0001 |
| kNN | 13/14 | +0.0703 | -32.80% | 0.93 | 0.0009 |
| SVM | 13/14 | +0.0287 | -14.30% | 0.87 | 0.0009 |
| MLP | 12/14 | +0.0180 | -13.00% | 0.89 | 0.0031 |
| XGBoost | 10/14 | +0.0013 | -2.49% | 0.63 | 0.2412 |
| RandomForest | 9/14 | +0.0018 | -2.22% | 0.61 | 0.5016 |
| ExtraTrees | 7/14 | -0.0015 | +0.43% | 0.59 | 0.7148 |
| LightGBM | 7/14 | -0.0000 | +0.21% | 0.51 | 0.7148 |
| CatBoost | 1/14 | -0.0046 | +4.35% | 0.20 | 0.0012 |

## Xếp hạng 11 thuật toán

| Thuật toán | Hạng TB | Số lần hạng 1 |
|---|---:|---:|
| CatBoost | 2.21 | 6 |
| LightGBM | 3.79 | 1 |
| WOS | 3.86 | 0 |
| ExtraTrees | 4.07 | 4 |
| RandomForest | 4.57 | 1 |
| XGBoost | 4.64 | 0 |
| MLP | 6.36 | 2 |
| SVM | 7.57 | 0 |
| DecisionTree | 9.07 | 0 |
| kNN | 9.50 | 0 |
| Linear | 10.36 | 0 |
