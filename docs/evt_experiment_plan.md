# Round 3 — Evidence Trees: pre-registered experimental plan

Written and committed **before any Wave 0 run**. Nothing below may be changed after results
are seen; any deviation will be listed as a deviation in the results file.

All development so far used only synthetic data (a sin-product regression and a
`make_classification` 3-class problem). None of the benchmark datasets below was touched.

## Candidates (configuration frozen, no per-dataset tuning)

Shared boosting config (`experiments/evt_methods.py: BOOST`): learning rate 0.1, up to 1000 rounds,
early stopping with patience 30 on an internal 15% validation split, max depth 6, min leaf 20,
λ = 1, 64 bins, MAP evidence splits grown to depth (`split_rule="always"`), temperature β = 1/val-MSE
for squared loss (β = 1 for log loss), cut-only posterior scope.

| id | direction | mechanism |
|---|---|---|
| E1-EvBoostSoft | E1 PSB | Newton boosting; at prediction each internal node routes a row by the posterior over cut locations (∝ Z_L Z_R); leaf values refit under the soft memberships |
| E2-EvBoostPrune | E2 PAB | same trees; prediction = exact CTW average over all prunings of each tree with Taylor-evidence leaves |
| E3-EvForestSoft | E3 PSF | 200 bootstrap trees, depth ≤ 16, min leaf 2, mtry √d / d/3, Dirichlet / NIG conjugate leaves, cut-posterior routing |

Ablations (same trees, MAP routing): `E12-EvBoostHard` (ablation of E1 and E2), `E3-EvForestHard` (of E3).
Wave 1 extra ablation: `E1-noRefit` (soft routing without the soft leaf refit).

## Baselines

Unchanged from round 2 (`experiments/qsa_methods.py`), each tuned by 3-fold grid search inside
the training split on the primary metric: Linear (logistic / ridge), SVM, RandomForest,
ExtraTrees, HistGB, XGBoost, LightGBM, CatBoost. Strong baselines: SVM, RandomForest, HistGB,
XGBoost, LightGBM, CatBoost. Note: baselines are tuned, the candidates are not, which favours
the baselines.

## Metrics and protocol

Primary metric: test log loss (classification), test RMSE (regression). Secondary: accuracy,
AUC, MAE, R², fit time. Split: 70/30, stratified for classification, `random_state = seed`.

## Wave 0 — mechanism and sanity (datasets: breast_cancer, wine, diabetes, friedman1; seeds 0,1,2)

Run per candidate: the candidate, its ablation, and references HistGB and LightGBM.
Gates (each candidate separately, all must PASS):

- **G0.1** unit tests in `tests/test_evt.py` pass.
- **G0.2 mechanism**: mean over the 12 (dataset, seed) cells of score / ablation score ≤ 0.98.
- **G0.3 competitiveness**: geometric mean over datasets of (mean candidate score) /
  min(mean HistGB, mean LightGBM) ≤ 1.05.
- **G0.4 cost**: median fit time ≤ 120 s.

A candidate that fails any gate is dropped: it does not enter Wave 1. No new directions or
configurations may be added after Wave 0. If every candidate fails, the round ends as **Failed**.

## Wave 1 — full comparison (only candidates that passed Wave 0)

All 14 datasets, seeds 0–4, all 8 baselines, the candidates and their ablations.
For a candidate C and baseline B: per dataset r_D = mean score_C / mean score_B − 1 (lower is better).
One-sided Wilcoxon signed-rank test over the 14 datasets (H1: r < 0); Holm correction over the 6
strong baselines, then Bonferroni over the number of candidates in Wave 1. Report the bootstrap
95% CI of the median r (10 000 resamples of datasets), rank-biserial effect size and mean rank
across all methods.

- **PASS**: significantly better than ≥ 3 strong baselines and median r < 0 against each of them.
- **Promising**: not PASS, but mean rank in the top 3 or significantly better than ≥ 1 strong baseline.
- **FAIL**: significantly worse (mirror test) than ≥ 3 strong baselines, or no significant win and
  mean rank outside the top half.
- **Inconclusive**: anything else.

## Wave 2 — robustness (only if a candidate PASSES Wave 1)

Monotone feature transform, 5% outliers in y (regression), 10% missing values, 10% label noise
(classification), training-size scaling; the candidate's Wave-1 advantage must keep its sign in
at least 3 of the 4 perturbations.

## Final rating

- **Strong Success**: a candidate passes Wave 1 and its advantage holds in Wave 2.
- **Promising**: best Wave-1 outcome is Promising, or PASS without Wave 2 holding.
- **Inconclusive**: best Wave-1 outcome is Inconclusive.
- **Failed**: every candidate fails Wave 0, or every Wave-1 outcome is FAIL.
