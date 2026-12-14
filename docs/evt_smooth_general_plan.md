# Round 3e: does post-hoc split smoothing generalise to other tree models? (pre-registered plan)

Written and pushed **before any run**. The user asked whether the smoothing used in round 3c
(LightGBM) and round 3d (CatBoost) also helps other tree models.

## Models

Five tree models from three families:

| Model | Family | Tuning |
|---|---|---|
| DecisionTree (CART) | single tree | new 8-config grid over max_depth ∈ {None, 6, 10, 15} and min_samples_leaf ∈ {1, 5, 10, 20, 50} (see `DT_GRID`) |
| RandomForest | bagging | the round-3b grid (8 configs, 300 trees) |
| ExtraTrees | randomised bagging | the round-3b grid |
| XGBoost | boosting | the round-3b grid, with early stopping |
| HistGB (sklearn) | boosting | the round-3b grid, with early stopping |

LightGBM and CatBoost were already tested in rounds 3c and 3d. They are reported as context only and
are not counted in the verdict below.

## Method (the same as rounds 3c and 3d)

- Each model is tuned exactly as in round 3b and selected on the validation split.
- Every split is then replaced by P(left) = Φ((t − x_j)/(τ·s_j)), with s_j = IQR/1.349 of feature
  j on the training rows, and s_j = 0 for features with fewer than 11 distinct values.
  - Forests average the smoothed leaf values, which for classifiers are class fractions.
  - Boosted models add up smoothed leaf values on the raw-score scale.
  - Code: `evtrees/smooth_generic.py`. τ = 0 reproduces each model exactly (unit test), and the
    benchmark records this check on every test set.
- τ is chosen on validation from {0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0}, with two rules fixed
  in advance:
  - **Compute cap.** Values are tried in increasing order. A value that needs more than 80,000
    (row, node) visits per validation row stops the sweep, so that value and all larger ones are
    unavailable. This only bites for deep forests at large τ.
  - **Early stop.** The sweep also stops after two consecutive worsenings of the validation score.

  Both rules can only make smoothing look worse, never better.
- Branches whose path weight falls below 1e-6 are dropped and the remaining mass is renormalised.
  The dropped mass is recorded.
- **Control (classification only).** Temperature scaling of the same unsmoothed model: c × raw
  score for the boosted models, c × log-probability for trees and forests, with c from
  {1, 0.9, 0.8, 0.7, 0.6, 0.5, 1.2, 1.5} chosen on validation.
- **Data, splits and seeds.** The 14 datasets, split protocol and seeds 0–2 of round 3b. The
  metric is log loss for classification and RMSE for regression.

## Decisions

- **M1, per model.** One-sided Wilcoxon signed-rank test over the 14 datasets of the smoothed model
  against the same unsmoothed model from the same run.
  - p-values are Holm-corrected across the 5 models.
  - M1 passes if the Holm p < 0.05, the median relative change is ≤ 0, and wins > losses.
- **M2, per model (secondary).** Smoothed versus temperature-scaled on the 7 classification
  datasets. It is reported with no correction and does not enter the verdict.
- **Generalisation verdict:**
  - **GENERALISES** if M1 passes for at least 4 of the 5 models.
  - **PARTLY GENERALISES** if it passes for 2 or 3.
  - **DOES NOT GENERALISE** if it passes for 0 or 1.

## Expectations stated before running

- **Single decision tree.** Its prediction surface is the most step-like, so the largest gain is
  expected here.
- **XGBoost and HistGB.** A small gain is expected, similar to LightGBM in round 3c, concentrated
  on the same smooth-target datasets: pol, elevators, house_16H, Ailerons and MagicTelescope.
- **RandomForest and ExtraTrees.** The smallest gain is expected, because averaging many
  bootstrapped trees already smooths the surface, and ExtraTrees already draws its thresholds at
  random. Smoothing may help little or not at all here.

This study compares each model only with its own unsmoothed version. It makes no new claim about
beating the strong baselines.
