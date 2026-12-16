# R2SL Wave 1 — tóm tắt cổng

Kết luận: **KHÔNG ĐẠT → FAILED** (R2SL-E tệ hơn CB-FULL trung bình +14.7%).

19 bộ hồi quy (7 của bộ 14 + 12 của bộ 21), seed 0–4, phép tách ngoài v1.0, CatBoost cấu hình CATBOOST_GRID[0]. Đơn vị thống kê là bộ dữ liệu (MSE thô trung bình qua seed). Âm = mô hình bên trái tốt hơn. Kiểm định Wilcoxon một phía; CI bootstrap 95%.

| So sánh | n | TB tương đối [CI 95%] | Trung vị | W/T/L | p | Tệ nhất |
|:--|--:|:--|--:|:--|--:|--:|
| R2SL_E vs CB_FULL | 19 | +14.71% [+7.16, +23.94] | +6.73% | 2/0/17 | 0.999 | +69.2% |
| R2SL_S vs CB_FULL | 19 | +16.81% [+8.41, +27.10] | +7.02% | 0/0/19 | 1 | +79.2% |
| R2SL_E vs CB_B0 | 19 | -1.58% [-2.56, -0.78] | -0.59% | 19/0/0 | 1.91e-06 | -0.1% |
| R2SL_S vs CB_B0 | 19 | +0.00% [+0.00, +0.00] | +0.00% | 0/19/0 | 1 | +0.0% |
| R2SL_E vs R2SL_NS | 19 | -0.10% [-0.30, +0.04] | +0.00% | 7/4/8 | 0.381 | +0.4% |
| R2SL_E vs R2SL_RAND | 19 | -0.55% [-1.11, -0.15] | -0.12% | 14/0/5 | 0.0102 | +0.4% |
| R2SL_E vs R2SL_NOSELECT | 19 | -0.12% [-0.31, +0.02] | +0.00% | 8/5/6 | 0.134 | +0.4% |
| R2SL_E vs R2SL_FIXED_RFF | 19 | -0.05% [-0.17, +0.06] | -0.00% | 10/2/7 | 0.339 | +0.4% |
| R2SL_E vs R2SL_FIXED_LINEAR | 19 | -0.84% [-1.39, -0.37] | -0.44% | 16/0/3 | 0.000395 | +0.4% |
| CB_B0 vs CB_FULL | 19 | +16.81% [+8.41, +27.10] | +7.02% | 0/0/19 | 1 | +79.2% |
| R2SL_E vs CatBoost_tuned (1-R2, stored) | 19 | +17.51% [+8.96, +27.91] | +8.58% | 1/0/18 | 1 | +68.7% |
| R2SL_E vs GRAFT_tuned (1-R2, stored) | 19 | +19.53% [+10.74, +29.89] | +10.75% | 0/0/19 | 1 | +70.8% |

## Điều kiện cổng (đặc tả mục 6, Wave 1)

- R2SL-E giảm MSE trung bình ≥ 1% so với CB-FULL: False
- R2SL-E thắng ≥ 60% bộ: False (2/19)
- Trung vị < 0: False
- R2SL-E thắng NS (p < 0,05): False (p = 0.38)
- Độ phủ chứng nhận của S ≥ 10% số lần khớp: False (độ phủ = 0%; bán kính nhỏ nhất trung vị 0.463 trên thang chuẩn hoá)
- Thời gian trung vị ≤ 5× CB-FULL: True (tỉ lệ 0.78×)

Wave 2 và Wave 3 không chạy vì Wave 1 không đạt (đặc tả: chỉ chạy wave sau khi wave trước đạt).
Các baseline của Wave 1 chưa chạy ở vòng này: CB-B0/CB-FULL ensemble, spline residual, RBF KRR, GPBoost; các so sánh với CatBoost tinh chỉnh và GRAFT dùng kết quả đã lưu trên cùng phép tách v1.0 (1−R²), chỉ để mô tả.
