# Đối chứng EGA: hướng EGOP so với 3 hướng ngẫu nhiên (RAND)

Điểm chính trung bình 5 seed trên test. Sai số = 1 − Accuracy hoặc 1 − R²; âm = EGA tốt hơn RAND.

| Bộ | CatBoost | RAND | EGA | EGA so với RAND |
|---|---:|---:|---:|---:|
| electricity | 0.8348 | 0.8310 | 0.8302 | +0.52% |
| MagicTelescope | 0.8532 | 0.8526 | 0.8564 | -2.60% |
| house_16H | 0.8778 | 0.8779 | 0.8769 | +0.85% |
| pol | 0.9858 | 0.9861 | 0.9886 | -17.84% |
| credit | 0.7762 | 0.7768 | 0.7744 | +1.09% |
| eye_movements | 0.6059 | 0.6047 | 0.6106 | -1.50% |
| california | 0.8942 | 0.8939 | 0.8926 | +1.24% |
| cpu_act | 0.9822 | 0.9821 | 0.9834 | -7.22% |
| elevators | 0.8891 | 0.8845 | 0.9077 | -20.08% |
| Ailerons | 0.8456 | 0.8440 | 0.8482 | -2.68% |
| houses | 0.8278 | 0.8264 | 0.8306 | -2.41% |
| wine_quality | 0.4461 | 0.4398 | 0.4570 | -3.07% |
| Bike_Sharing_Demand | 0.6908 | 0.6881 | 0.6880 | +0.04% |
| diamonds | 0.9432 | 0.9430 | 0.9432 | -0.43% |

- EGA tốt hơn RAND trên 9/14 bộ (cổng G2 cần ≥ 9/14: **đạt**); sai số trung bình −3.86%, trung vị −1.95%; Wilcoxon một phía p = 0.018; 49/69 cặp seed.
- RAND kém CatBoost trên 11/14 bộ (sai số trung bình +0.67%): thêm cột theo hướng bất kỳ không giúp, nên lợi ích của EGA đến từ hướng EGOP.
- Thời gian tune trung vị của RAND: 1.44× CatBoost.
