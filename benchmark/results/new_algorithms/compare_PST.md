# PST so với benchmark v1.0

- Số bộ dữ liệu: 14/14
- Hạng trung bình trong 11 thuật toán: 3.57
- Số bộ đứng hạng 1: 0; số bộ thắng baseline tốt nhất: 0
- Thay đổi sai số tương đối trung bình so với baseline tốt nhất từng bộ: +7.05% (âm = tốt hơn)
- Độ lệch chuẩn trung bình qua seed: PST 0.0056, baseline tốt nhất 0.0049
- Thời gian train (trung vị, so với baseline tốt nhất): ×3.32; thời gian dự đoán: ×4.17
- Sai số = 1 − Accuracy (phân loại) hoặc 1 − R² (hồi quy). Δ dương = thuật toán mới tốt hơn (cả hai metric chính đều càng cao càng tốt).

## Từng bộ dữ liệu

| Dataset | Metric | PST | Hạng /11 | Baseline tốt nhất | Điểm | Δ | Sai số tương đối |
|---|---|---:|---:|---|---:|---:|---:|
| electricity | Accuracy | 0.8276 ± 0.0047 | 5 | RandomForest | 0.8411 | -0.0136 | +8.53% |
| MagicTelescope | Accuracy | 0.8522 ± 0.0030 | 3 | MLP | 0.8543 | -0.0021 | +1.43% |
| house_16H | Accuracy | 0.8776 ± 0.0020 | 3 | LightGBM | 0.8782 | -0.0006 | +0.49% |
| pol | Accuracy | 0.9836 ± 0.0012 | 4 | CatBoost | 0.9858 | -0.0022 | +15.14% |
| credit | Accuracy | 0.7749 ± 0.0054 | 2 | CatBoost | 0.7762 | -0.0014 | +0.61% |
| eye_movements | Accuracy | 0.6131 ± 0.0099 | 5 | ExtraTrees | 0.6567 | -0.0436 | +12.70% |
| california | Accuracy | 0.8921 ± 0.0052 | 3 | CatBoost | 0.8942 | -0.0022 | +2.04% |
| cpu_act | R² | 0.9813 ± 0.0046 | 4 | ExtraTrees | 0.9835 | -0.0022 | +13.09% |
| elevators | R² | 0.8757 ± 0.0051 | 4 | MLP | 0.8992 | -0.0234 | +23.25% |
| Ailerons | R² | 0.8412 ± 0.0045 | 2 | CatBoost | 0.8456 | -0.0045 | +2.89% |
| houses | R² | 0.8204 ± 0.0113 | 2 | CatBoost | 0.8278 | -0.0074 | +4.27% |
| wine_quality | R² | 0.4443 ± 0.0121 | 5 | ExtraTrees | 0.5053 | -0.0610 | +12.33% |
| Bike_Sharing_Demand | R² | 0.6876 ± 0.0073 | 2 | CatBoost | 0.6908 | -0.0032 | +1.04% |
| diamonds | R² | 0.9431 ± 0.0020 | 6 | ExtraTrees | 0.9435 | -0.0005 | +0.82% |

## So với từng baseline

| Baseline | Thắng/bộ | Δ TB | Sai số tương đối TB | Tỉ lệ thắng theo seed | Wilcoxon p |
|---|---:|---:|---:|---:|---:|
| DecisionTree | 14/14 | +0.0638 | -26.44% | 1.00 | 0.0001 |
| Linear | 14/14 | +0.1154 | -41.01% | 1.00 | 0.0001 |
| kNN | 13/14 | +0.0722 | -33.46% | 0.93 | 0.0004 |
| SVM | 13/14 | +0.0306 | -15.07% | 0.91 | 0.0009 |
| MLP | 12/14 | +0.0199 | -13.42% | 0.86 | 0.0031 |
| XGBoost | 11/14 | +0.0032 | -3.42% | 0.67 | 0.0906 |
| RandomForest | 9/14 | +0.0037 | -3.27% | 0.64 | 0.3575 |
| LightGBM | 9/14 | +0.0018 | -0.71% | 0.59 | 0.1040 |
| ExtraTrees | 8/14 | +0.0004 | -0.63% | 0.64 | 0.3258 |
| CatBoost | 1/14 | -0.0027 | +3.35% | 0.21 | 0.0067 |

## Xếp hạng 11 thuật toán

| Thuật toán | Hạng TB | Số lần hạng 1 |
|---|---:|---:|
| CatBoost | 2.21 | 6 |
| PST | 3.57 | 0 |
| LightGBM | 3.93 | 1 |
| ExtraTrees | 4.14 | 4 |
| RandomForest | 4.57 | 1 |
| XGBoost | 4.71 | 0 |
| MLP | 6.36 | 2 |
| SVM | 7.57 | 0 |
| DecisionTree | 9.07 | 0 |
| kNN | 9.50 | 0 |
| Linear | 10.36 | 0 |
