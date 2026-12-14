# PST against the 5 best-suited algorithms per dataset: results

- **Plan.** Pushed before the run (`docs/pst_vs_specialised_plan.md`, commit 20e60b7).
- **Run.** 108 new runs with no errors: PST on the 8 datasets outside Wave 0, and MLP and kNN on
  all 14 datasets. Run time 8.4 minutes.
- **Raw outputs.** `results/round4_pst/vs_specialised*`.
- **Status of this comparison.** It is descriptive, at the user's request. The Wave 0 verdict on
  PST (Failed) stands: the 14-dataset benchmark was not pre-registered to run after that failure.

## Per dataset

The 5 best-suited algorithms for each dataset were chosen on validation from 9 tuned candidates:
XGBoost, LightGBM, CatBoost, HistGB, RandomForest, ExtraTrees, Linear, MLP and kNN. Lower scores
are better (log loss or RMSE, mean over 3 seeds).

| Dataset | 5 chosen algorithms (best validation first) | PST rank of 6 | PST beats | PST vs the first one | Best on test |
|---|---|---|---|---|---|
| credit | CatBoost, LightGBM, XGBoost, HistGB, MLP | **1** | 5 | **−0.13%** | PST |
| cpu_act | LightGBM, CatBoost, ExtraTrees, RandomForest, HistGB | 3 | 3 | **−6.08%** | ExtraTrees |
| Ailerons | CatBoost, LightGBM, MLP, RandomForest, HistGB | 2 | 4 | +1.24% | CatBoost |
| california | CatBoost, XGBoost, LightGBM, HistGB, ExtraTrees | 2 | 4 | +1.06% | CatBoost |
| house_16H | CatBoost, LightGBM, HistGB, XGBoost, RandomForest | 2 | 4 | +0.84% | CatBoost |
| houses | CatBoost, LightGBM, HistGB, XGBoost, RandomForest | 2 | 4 | +1.93% | CatBoost |
| pol | CatBoost, LightGBM, HistGB, XGBoost, ExtraTrees | 2 | 4 | +12.35% | CatBoost |
| Bike_Sharing_Demand | CatBoost, HistGB, XGBoost, LightGBM, RandomForest | 3 | 3 | +0.59% | CatBoost |
| MagicTelescope | CatBoost, HistGB, MLP, LightGBM, XGBoost | 3 | 3 | +0.75% | CatBoost |
| elevators | MLP, CatBoost, XGBoost, LightGBM, HistGB | 3 | 3 | +9.68% | MLP |
| diamonds | HistGB, ExtraTrees, LightGBM, RandomForest, XGBoost | 4 | 2 | +0.02% | LightGBM |
| eye_movements | ExtraTrees, LightGBM, RandomForest, HistGB, XGBoost | 5 | 1 | +6.12% | ExtraTrees |
| wine_quality | ExtraTrees, RandomForest, kNN, CatBoost, HistGB | 5 | 1 | +5.88% | ExtraTrees |
| electricity | RandomForest, HistGB, XGBoost, LightGBM, CatBoost | 6 | 0 | +0.17% | XGBoost |

- **Rank.** PST's mean rank among the 6 is **3.07**, and it is first on 1 of 14 datasets.
- **Against the best-suited algorithm.** PST beats the algorithm that validation picks as best
  suited on only 2 of 14 datasets. The median gap is +0.95%, and PST is significantly worse
  (Wilcoxon p = 0.005).

## Overall: all 10 algorithms on 14 datasets

| Mean rank | Algorithm | PST against it (datasets won, median r, Holm p) |
|---|---|---|
| 1.93 | CatBoost | **worse**: 1 of 14, +0.95%, p(worse) = 0.002 |
| 3.21 | **PST** | |
| 4.00 | HistGB | better: 10 of 14, −0.98%, p = 0.044 |
| 4.43 | LightGBM | better: 12 of 14, −0.94%, p = 0.026 |
| 4.71 | XGBoost | better: 11 of 14, −1.03%, p = 0.042 |
| 5.43 | ExtraTrees | 11 of 14, −3.7%, p = 0.079 (not significant) |
| 5.86 | RandomForest | better: 11 of 14, −2.1%, p = 0.042 |
| 7.00 | MLP | better: 12 of 14, −4.6%, p = 0.024 |
| 8.79 | kNN | better: 13 of 14, p = 0.001 |
| 9.64 | Linear | better: 14 of 14, p = 0.0005 |

## Reading

1. **PST is the second-best algorithm in this benchmark.** It is significantly better than the
   tuned XGBoost, LightGBM, HistGB, RandomForest, MLP, kNN and Linear, and significantly worse than
   CatBoost.
2. **PST is not the best choice for any single kind of dataset.** Where each problem has a
   naturally strong method, that method usually wins:
   - CatBoost on most numeric datasets;
   - ExtraTrees on eye_movements and wine_quality;
   - MLP on elevators.
3. **The strength comes from the engine, not from partial sharing.** Wave 0 showed that PST is no
   better than its own oblivious or free trees: it deviates from the shared split at only 0.2–4%
   of nodes. So the ranking above most likely reflects a solid Newton-boosting engine with mostly
   symmetric trees and CatBoost-like settings, not the new mechanism. The oblivious-only variant
   was not run on all 14 datasets, so this is inferred from Wave 0 and not measured here.
4. **This does not overturn the Wave 0 verdict.** PST remains rated Failed as a new algorithm:
   it does not beat CatBoost, and its mechanism adds nothing measurable.
