# Round 3d: post-hoc split smoothing of the tuned CatBoost (pre-registered plan)

This plan was written and pushed **before any run**. It is the same method and protocol as round 3c
(`docs/evt_smooth_plan.md`), applied to CatBoost instead of LightGBM. The user asked for it after
round 3c, where CatBoost was the only method ranked above smoothed LightGBM.

## Method

- **S-CatBoost (candidate).** CatBoost is tuned exactly as in round 3b, with the same 8
  configurations, the same internal early stopping and the same selection on validation, so the
  selected model is identical to the round-3b one. Then every oblivious-tree split 1[x_j > b]
  becomes Φ((x_j − b)/(τ·s_j)).
  - s_j is the robust scale of feature j (IQR/1.349) on the training rows.
  - s_j = 0 for features with fewer than 11 distinct training values.
  - τ is chosen on the validation split from {0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0}.
  - Implementation: `evtrees/smooth.py: soft_raw_catboost`, which is exact at τ = 0 (unit test).
- **T-CatBoost (control, classification only).** The same CatBoost model with its raw margin
  multiplied by c ∈ {1, 0.9, 0.8, 0.7, 0.6, 0.5, 1.2, 1.5}, with c chosen on validation.
- **Sanity check.** S-CatBoost at τ = 0 must reproduce the round-3b CatBoost test scores.
- **Data and splits.** The 14 datasets and seeds 0–2 of round 3b. All other baselines are taken
  unchanged from `results/round3b/bench.jsonl`.

## Decisions (one-sided Wilcoxon signed-rank tests over datasets; r = S/B − 1)

- **M1, mechanism.** S-CatBoost is better than its own CatBoost on the 14 datasets: p < 0.05 and
  median r < 0.
- **M2, not just calibration.** S-CatBoost is better than T-CatBoost on the 7 classification
  datasets: p < 0.05.
- **Competitiveness.** The round-3b rule is applied to S-CatBoost against the 5 strong baselines
  (XGBoost, LightGBM, CatBoost, HistGB, RandomForest), with Holm correction. The mean rank is
  taken among the 9 methods S-CatBoost, E1, XGBoost, LightGBM, CatBoost, HistGB, RandomForest,
  ExtraTrees and Linear.
  - **PASS:** significantly better than ≥ 3 strong baselines.
  - **Promising:** mean rank in the top 3, or significantly better than ≥ 1 strong baseline.
  - **FAIL:** significantly worse than ≥ 3 strong baselines, or no significant win and a mean
    rank worse than 4.5.
  - **Inconclusive:** anything else.
- **Rating.** The rating is the competitiveness outcome. If M1 fails, the rating is at most
  Inconclusive, because then smoothing is not what drives the result.

## Expectation stated before running

CatBoost's oblivious trees and ordered boosting already regularise strongly, and in round 3c
smoothing helped LightGBM by only a median of −0.03%. The prior expectation is therefore a small
or zero gain. The realistic best case is "significantly better than CatBoost itself" (M1). That
would make S-CatBoost significantly better than one strong baseline, which rates **Promising**,
not PASS.
