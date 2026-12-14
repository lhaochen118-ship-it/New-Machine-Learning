# Round 3b — Evidence Trees (E1) on the Grinsztajn numerical benchmark: pre-registered plan

Written and pushed **before any run on these datasets**. Nothing below may change after results
are seen; any deviation will be listed in the report.

## Why this study exists, and what it does not change

Round 3 (`docs/evt_experiment_plan.md`) ended **Failed**: all three directions failed Wave 0 on
four small datasets. The user then supplied larger benchmark data and asked for E1 to be run on
it. This is a **new, separately pre-registered study** with its own rating. It does not change
the round-3 rating, and it is not a re-run of round-3 Wave 1. The round-3 report proposed testing
E1 "at larger n". This study does that, but without adding a new temperature parameter, so that
E1 is evaluated as frozen in round 3.

## Data

The 14 numerical datasets of the tabular benchmark of Grinsztajn, Oyallon & Varoquaux (NeurIPS
2022 Datasets & Benchmarks), taken from the Hugging Face copy `inria-soda/tabular-benchmark`,
folders `clf_num` and `reg_num`. The user mirrored them in the GitHub repository
lhaochen118-ship-it/QuantizeMath, branch `claude/elegant-sagan-r990hq`, folder `data/`. The SHA-256
of the rejoined `clf_num.zip` matched the value in that folder's README
(6ffcbb2c…7fedf50). Nothing was written to that repository.

- Classification (binary): electricity, MagicTelescope, house_16H, pol, credit, eye_movements, california
- Regression: cpu_act, elevators, Ailerons, houses, wine_quality, Bike_Sharing_Demand, diamonds

The last column is the target. String class labels are factorised. Regression targets are used
as given in the benchmark files.

## Splits (seeds 0, 1, 2)

For a dataset of N rows: n_train = min(5000, 0.6N), n_val = min(2500, 0.2N),
n_test = min(5000, N − n_train − n_val). Rows are drawn at random with `random_state = seed`,
stratified by class for classification. The same split is used by every method.

## Methods and the equal tuning budget

Every method gets **exactly 8 configurations**, listed in `experiments/evt_bench.py` and fixed
before running. Each configuration is fit on the training rows. The configuration with the best
validation score on the primary metric is selected, and its test score is reported, with no refit.

All boosting methods (E1, E1-hard, HistGB, XGBoost, LightGBM, CatBoost) get the same early
stopping: up to 1000 rounds, patience 30, on an internal 15% of the training rows (E1's own
mechanism; for the baselines through their own early-stopping APIs on the same internal split).

| method | role | 8 configurations vary |
|---|---|---|
| E1-EvBoostSoft | candidate | learning rate, depth, min leaf, λ |
| E1-hard | ablation (same trees, MAP routing) | same 8 as E1 |
| XGBoost | strong | learning rate, max_depth, min_child_weight, reg_lambda |
| LightGBM | strong | learning rate, num_leaves, min_child_samples, reg_lambda |
| CatBoost | strong | learning rate, depth, l2_leaf_reg |
| HistGB | strong | learning rate, max_leaf_nodes, l2_regularization |
| RandomForest (300 trees) | strong | max_features, min_samples_leaf |
| ExtraTrees (300 trees) | baseline | max_features, min_samples_leaf |
| Linear (logistic / ridge, standardised) | baseline | C or α on a log grid |

The kernel SVM of earlier rounds is left out: 8 configurations × 42 splits with probability
calibration does not fit the compute available here. This is stated now, not decided after
results. That leaves 7 baselines, 5 of them strong.

## Metrics

The primary metric is test log loss (classification) or test RMSE (regression). Secondary
metrics are accuracy, AUC, R², MAE and fit time.

## Analysis and decision rule (one candidate, so no Bonferroni)

For E1 against each baseline B, per dataset: r_D = mean_seeds score_E1 / mean_seeds score_B − 1.
The test is a one-sided Wilcoxon signed-rank test over the 14 datasets (H1: r < 0), with Holm
correction over the 5 strong baselines at α = 0.05. The mirror test (H1: r > 0) checks whether
E1 is significantly worse. The report gives the bootstrap 95% CI of the median r (10 000
resamples of datasets), the rank-biserial effect size, and the mean rank of every method across
the 14 datasets (rank 1 is best).

- **PASS**: significantly better than ≥ 3 strong baselines, and median r < 0 against each of them.
- **Promising**: not PASS, but either mean rank in the top 3 of the 9 methods, or significantly
  better than ≥ 1 strong baseline.
- **FAIL**: significantly worse than ≥ 3 strong baselines, or no significant win and mean rank
  outside the top half (rank > 4.5 of 9).
- **Inconclusive**: anything else.

Mechanism check, reported but not part of the rating: one-sided Wilcoxon test of E1 vs E1-hard.

If E1 reaches PASS, robustness (Wave 2 of the round-3 plan) would follow as a separate step;
otherwise it is not run.

Rating of this study: **Strong Success** = PASS and robustness holds; **Promising**,
**Inconclusive** and **Failed** = the outcome of the decision rule above.
