# Thuật toán mới so với 10 baseline

Điểm chính (Accuracy với phân loại, R² với hồi quy), trung bình 5 seed trên test. Hạng tính trong toàn bộ 14 thuật toán.

| Bộ dữ liệu | Baseline tốt nhất | EGA | MCX | WOS | PST |
|---|---|---|---|---|---|
| electricity | RandomForest 0.8411 | 0.8302 (hạng 6) | 0.8341 (hạng 3) | 0.8199 (hạng 9) | 0.8276 (hạng 7) |
| MagicTelescope | MLP 0.8543 | 0.8564 (hạng 1) | 0.8532 (hạng 3) | 0.8515 (hạng 6) | 0.8522 (hạng 5) |
| house_16H | LightGBM 0.8782 | 0.8769 (hạng 5) | 0.8781 (hạng 2) | 0.8767 (hạng 6) | 0.8776 (hạng 4) |
| pol | CatBoost 0.9858 | 0.9886 (hạng 1) | 0.9858 (hạng 2) | 0.9823 (hạng 8) | 0.9836 (hạng 6) |
| credit | CatBoost 0.7762 | 0.7744 (hạng 4) | 0.7741 (hạng 5) | 0.7752 (hạng 2) | 0.7749 (hạng 3) |
| eye_movements | ExtraTrees 0.6567 | 0.6106 (hạng 6) | 0.6080 (hạng 7) | 0.6071 (hạng 8) | 0.6131 (hạng 5) |
| california | CatBoost 0.8942 | 0.8926 (hạng 3) | 0.8942 (hạng 1) | 0.8924 (hạng 5) | 0.8921 (hạng 6) |
| cpu_act | ExtraTrees 0.9835 | 0.9834 (hạng 2) | 0.9822 (hạng 3) | 0.9816 (hạng 6) | 0.9813 (hạng 7) |
| elevators | MLP 0.8992 | 0.9077 (hạng 1) | 0.8891 (hạng 3) | 0.8783 (hạng 6) | 0.8757 (hạng 7) |
| Ailerons | CatBoost 0.8456 | 0.8482 (hạng 1) | 0.8459 (hạng 2) | 0.8442 (hạng 4) | 0.8412 (hạng 5) |
| houses | CatBoost 0.8278 | 0.8306 (hạng 1) | 0.8278 (hạng 2) | 0.8178 (hạng 6) | 0.8204 (hạng 4) |
| wine_quality | ExtraTrees 0.5053 | 0.4570 (hạng 4) | 0.4461 (hạng 5) | 0.4308 (hạng 9) | 0.4443 (hạng 7) |
| Bike_Sharing_Demand | CatBoost 0.6908 | 0.6880 (hạng 3) | 0.6901 (hạng 2) | 0.6876 (hạng 5) | 0.6876 (hạng 4) |
| diamonds | ExtraTrees 0.9435 | 0.9432 (hạng 5) | 0.9432 (hạng 6) | 0.9432 (hạng 8) | 0.9431 (hạng 9) |

## Xếp hạng chung

| Overall rank | Algorithm | Mean rank | Wins (rank 1) | Top 3 | Datasets | Mean accuracy (7 clf) | Mean R² (7 reg) | Median train time (s) | Median predict time (s) | Seeds failed |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | EGA | 3.0714 | 5 | 8 | 14 | 0.8328 | 0.8083 | 13.8934 | 0.0094 | 0 |
| 2 | CatBoost | 3.1429 | 3 | 11 | 14 | 0.8326 | 0.8035 | 1.3999 | 0.0088 | 0 |
| 3 | MCX | 3.2857 | 1 | 10 | 14 | 0.8325 | 0.8035 | 12.5349 | 0.0089 | 0 |
| 4 | PST | 5.6429 | 0 | 1 | 14 | 0.8316 | 0.7991 | 4.7170 | 0.0978 | 0 |
| 5 | LightGBM | 5.9286 | 1 | 2 | 14 | 0.8314 | 0.7956 | 0.2032 | 0.0384 | 0 |
| 6 | ExtraTrees | 6.0714 | 4 | 4 | 14 | 0.8354 | 0.7945 | 2.0476 | 0.2525 | 0 |
| 7 | WOS | 6.2857 | 0 | 1 | 14 | 0.8293 | 0.7976 | 1.3401 | 0.0418 | 0 |
| 8 | RandomForest | 6.6429 | 1 | 3 | 14 | 0.8332 | 0.7900 | 4.7265 | 0.2006 | 0 |
| 9 | XGBoost | 7.0714 | 0 | 2 | 14 | 0.8322 | 0.7921 | 0.3674 | 0.0094 | 0 |
| 10 | MLP | 9.0714 | 0 | 2 | 14 | 0.8085 | 0.7824 | 4.0202 | 0.0315 | 0 |
| 11 | SVM | 10.5000 | 0 | 0 | 14 | 0.8078 | 0.7617 | 0.8045 | 0.4546 | 0 |
| 12 | DecisionTree | 12.0714 | 0 | 0 | 14 | 0.7952 | 0.7079 | 0.0281 | 0.0008 | 0 |
| 13 | kNN | 12.2857 | 0 | 1 | 14 | 0.7744 | 0.7118 | 0.0057 | 0.0757 | 0 |
| 14 | Linear | 13.3571 | 0 | 0 | 14 | 0.7595 | 0.6403 | 0.0092 | 0.0010 | 0 |
