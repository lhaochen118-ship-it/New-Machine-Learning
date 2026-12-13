# Smoke test results (quick_check)

### Regression (nRMSE, lower is better; mean ± std over seeds)

| dataset | n_train | d | CCK | SVM | XGBoost | LightGBM | RandomForest |
|---|---:|---:|---:|---:|---:|---:|---:|
| auto_mpg | 274 | 9 | **0.3553** ± 0.0000 | 0.3935 ± 0.0000 | 0.3851 ± 0.0000 | 0.3635 ± 0.0000 | 0.3794 ± 0.0000 |

### Classification (error rate, lower is better; mean ± std over seeds)

| dataset | n_train | d | CCK | SVM | XGBoost | LightGBM | RandomForest |
|---|---:|---:|---:|---:|---:|---:|---:|
| wine | 124 | 13 | **0.0000** ± 0.0000 | **0.0000** ± 0.0000 | 0.0185 ± 0.0000 | **0.0000** ± 0.0000 | **0.0000** ± 0.0000 |

### Average rank over datasets (1 = best)

| CCK | SVM | XGBoost | LightGBM | RandomForest |
|---:|---:|---:|---:|---:|
| 1.75 | 3.75 | 4.50 | 2.25 | 2.75 |

### CCK against each baseline (datasets where the mean score is better / equal / worse)

| baseline | CCK better | equal | CCK worse |
|---|---:|---:|---:|
| SVM | 1 | 1 | 0 |
| XGBoost | 2 | 0 | 0 |
| LightGBM | 1 | 1 | 0 |
| RandomForest | 1 | 1 | 0 |

### Time in seconds (mean over seeds; fit includes each method's own model selection)

| dataset | CCK fit | CCK predict | SVM fit | SVM predict | XGBoost fit | XGBoost predict | LightGBM fit | LightGBM predict | RandomForest fit | RandomForest predict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wine | 0.06 | 0.001 | 0.84 | 0.001 | 0.41 | 0.001 | 0.47 | 0.002 | 0.63 | 0.074 |
| auto_mpg | 0.07 | 0.001 | 0.14 | 0.001 | 0.39 | 0.001 | 0.33 | 0.002 | 0.45 | 0.086 |
