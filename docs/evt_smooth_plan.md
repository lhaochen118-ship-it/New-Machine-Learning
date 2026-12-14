# Round 3c — fixing E1's root cause: post-hoc split smoothing of a tuned GBDT (pre-registered plan)

Written and pushed **before any run on the 14 benchmark datasets**. Development used only the
small round-2/3 datasets (breast_cancer, diabetes, friedman1, mixed_smoothness, mpg, titanic,
wine, penguins, mixed_clf) and synthetic data.

## Root cause being addressed (see docs/evt_root_cause.md)

1. E1's Bayesian cut posterior shrinks roughly like 1/n. The real sampling spread of a fitted cut
   shrinks like n^(-1/3) (cube-root asymptotics). At n = 5000, the posterior is about 8× narrower
   than the real uncertainty, so soft routing barely changes predictions.
2. E1's own boosting core is weaker than mature GBDTs (its hard ablation ranks 7th of 9).
3. E1 is costly, because soft routing is built into training.

## The fix being tested

The fix keeps the useful part of E1, routing across a cut with a width, and removes all three
causes.

- **Use the uncertainty that matches the sampling spread.** Each split 1[x_j ≤ t] becomes
  Φ((t − x_j)/(τ·s_j)), where s_j is the robust scale (IQR/1.349) of feature j on the training
  rows. s_j = 0 (no smoothing) for features with fewer than 11 distinct training values. One
  global τ is chosen on the validation split from {0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0}. τ = 0
  is the unchanged model.
- **Use a strong base model.** Smoothing is applied to the tuned LightGBM model of round 3b.
  Training is unchanged, so the cost is prediction only.

**Prior art: this is close to known work.**
- Probabilistic regression trees (Alkhoury et al., NeurIPS 2020) route by a Gaussian spread
  around each cut.
- Liu, Luong, Boley & Schmidt ("Improving Random Forests by Smoothing", arXiv 2505.06852) smooth a
  fitted random forest post hoc, with per-tree widths chosen on out-of-bag error. They report that
  their calibration did not transfer to boosting.
- Bühlmann & Yu (Ann. Statist. 30(4), 2002) show that bagging smooths hard split indicators at the
  n^(-1/3) scale.

What is tested here is post-hoc smoothing of a *boosted* model, with one validation-chosen width
and no recalibration. It is at most a small, incremental variation, not a new algorithm.

## Methods (14 datasets, the round-3b splits, seeds 0, 1, 2)

- **S-LGBM (candidate).** LightGBM tuned exactly as in round 3b (same 8 configurations, same
  early stopping, same selection on validation), then τ selected on the same validation split.
- **T-LGBM (control, classification only).** The same LightGBM model with its raw margin
  multiplied by c ∈ {1, 0.9, 0.8, 0.7, 0.6, 0.5, 1.2, 1.5}, with c selected on validation. This
  tests whether any log-loss gain is only probability calibration.
- **Baselines.** The round-3b results (`results/round3b/bench.jsonl`), unchanged.
- **Sanity check.** S-LGBM at τ = 0 must reproduce the round-3b LightGBM test score.

## Decisions (one-sided Wilcoxon signed-rank tests over datasets; r = S/B − 1 per dataset)

- **M1, mechanism.** S-LGBM beats its own hard LightGBM on the 14 datasets: p < 0.05 and median
  r < 0.
- **M2, not just calibration.** S-LGBM beats T-LGBM on the 7 classification datasets: p < 0.05.
- **Competitiveness.** The decision rule of `docs/evt_benchmark_plan.md`, applied to S-LGBM in
  place of E1, against the 5 strong baselines (XGBoost, LightGBM, CatBoost, HistGB, RandomForest)
  with Holm correction. The mean rank is taken among the 9 methods S-LGBM, E1, XGBoost, LightGBM,
  CatBoost, HistGB, RandomForest, ExtraTrees and Linear.
  - **PASS**: significantly better than ≥ 3 strong baselines.
  - **Promising**: mean rank in the top 3, or significantly better than ≥ 1 strong baseline.
  - **FAIL**: significantly worse than ≥ 3 strong baselines, or no significant win and mean rank
    worse than 4.5.
  - **Inconclusive**: anything else.

Rating of this study: the competitiveness outcome. If M1 fails, the rating is at most
Inconclusive, because then the fix is not what drives the result. M2 is reported and qualifies
the interpretation.
