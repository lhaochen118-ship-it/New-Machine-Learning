# EGA-3: kết quả theo EGA3.md

| bộ | EGA | EGA3 | EGA_RMIX | EGA_DOM |
|---|---|---|---|---|
| Brazilian_houses | -43.46% | -43.30% | -49.25% | -7.25% |
| pol_reg | -34.78% | -3.56% | -0.51% | -4.39% |
| pol | -19.72% | +4.13% | -3.67% | -0.92% |
| elevators | -16.81% | -16.81% | +3.48% | -0.86% |
| cpu_act | -6.88% | -4.65% | -1.22% | -0.55% |
| MagicTelescope | -2.18% | -0.57% | -1.23% | -1.14% |
| wine_quality | -1.96% | -1.13% | -2.19% | -0.85% |
| Ailerons | -1.67% | -0.80% | +0.16% | -0.73% |
| houses | -1.63% | -1.63% | +2.09% | -0.18% |
| eye_movements | -1.20% | -1.20% | +0.73% | -1.77% |
| diamonds | -0.09% | -0.05% | +0.65% | -0.08% |
| house_16H | +0.75% | +0.75% | +0.16% | -0.56% |
| credit | +0.84% | +0.84% | +0.79% | +0.16% |
| Bike_Sharing_Demand | +0.92% | +0.90% | +0.74% | +0.02% |
| california | +1.55% | +1.55% | +2.38% | -1.85% |
| electricity | +2.81% | +1.65% | +4.21% | +0.63% |

- M1: EGA thắng EGA_RMIX 4/5 bộ lợi lớn → ĐẠT
- M2: phần lợi lấy lại trên pol, pol_reg, Brazilian_houses: DOM [0.05, 0.13, 0.17], EGA3 [-0.21, 0.1, 1.0] → TRƯỢT
- M3: Spearman(tỉ lệ thế hòa, lợi EGA so với DOM) = 0.193, p = 0.474 → TRƯỢT
- G1: EGA3 thắng CatBoost 10/16, TB -3.99%, p = 0.149 → TRƯỢT
- G2: trung vị EGA3 so với EGA +0.02% (thắng 2/16) → TRƯỢT
