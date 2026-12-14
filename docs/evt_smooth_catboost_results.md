# Round 3d results: post-hoc split smoothing of the tuned CatBoost

The plan was pushed before the run (`docs/evt_smooth_catboost_plan.md`, commit 151b7a0).

- **Data and protocol.** Same 14 datasets, seeds 0–2 and 8-config tuning as rounds 3b and 3c. The
  other baselines are unchanged from `results/round3b/bench.jsonl`.
- **Raw outputs.** `results/round3d/`.
- **Reproduce:**
  ```bash
  cd experiments && python evt_smooth_cb_bench.py --out ../results/round3d/smooth_cb.jsonl
  python evt_smooth_cb_stats.py ../results/round3d/smooth_cb.jsonl
  ```
- **Run time.** 3.2 minutes on 4 CPUs.

## Sanity check

With τ = 0, the smoothed model reproduces the round-3b CatBoost test scores within 0.026%
(largest gap: Ailerons). The gap comes from CatBoost's run-to-run thread nondeterminism, not from
the smoothing code. The smoothing code is exact at τ = 0 by unit test, with a maximum difference
of 0.0.

## Pre-registered decisions

| Test | Result | Decision |
|---|---|---|
| M1: S-CatBoost vs CatBoost, all 14 datasets | 9 wins, 4 losses; p = 0.040; median r = −0.00% (95% CI −0.25% to 0.00%) | **PASS**, barely |
| M2: S-CatBoost vs temperature-scaled CatBoost, 7 classification datasets | 4 wins, 3 losses; p = 0.34 | **FAIL** |
| Competitiveness vs 5 strong baselines (Holm) | significantly better than all 5 (XGBoost, LightGBM, CatBoost, HistGB, RandomForest); mean rank 2.11, **1st of 9** | **PASS** |

M1 can also be computed against the τ = 0 model from the same run instead of the round-3b
CatBoost. That removes the thread noise and leaves 6 wins, 1 loss and 7 exact ties (p ≈ 0.03).

**Rating under the pre-registered rule: PASS.** My stated expectation before the run was
"Promising at best". That expectation was wrong, because CatBoost was already significantly better
than the other four strong baselines. The rule is applied as written.

## What the PASS does and does not mean

1. **Most of the PASS comes from CatBoost itself.** In round 3b, plain CatBoost was already
   significantly better than XGBoost (p = 0.0006), LightGBM (p = 0.0001), HistGB (p = 0.0003) and
   RandomForest (p = 0.002). Smoothing only adds the fifth win, over CatBoost itself, and moves
   the mean rank from 2.39 to 2.11.
2. **The smoothing effect is small and concentrated.** The change in the primary metric against
   the τ = 0 model from the same run:

   | Dataset | Change |
   |---|---|
   | pol | −1.82% |
   | elevators | −1.79% |
   | house_16H | −0.43% |
   | Ailerons | −0.28% |
   | MagicTelescope | −0.24% |
   | Bike_Sharing_Demand | −0.02% |
   | diamonds | +0.05% |

   Validation chose τ = 0 in all three seeds on the other 7 datasets (california, cpu_act, credit,
   electricity, eye_movements, houses, wine_quality), so there the model is plain CatBoost.
3. **On classification, the gain cannot be told apart from recalibration.** M2 fails, and
   temperature scaling alone also gives a tiny, non-significant gain.
4. **Where smoothing helps is the same as in round 3c.** pol, elevators, house_16H, Ailerons and
   MagicTelescope also benefited when LightGBM was smoothed. These datasets have smooth targets
   in continuous features, so a step function costs the most there.
5. **The novelty is incremental.** Replacing hard splits with Gaussian CDFs is the idea behind
   probabilistic-regression trees (Alkhoury et al., NeurIPS 2020) and soft decision trees. Post-hoc
   smoothing of a fitted ensemble is close to Liu, Luong, Boley & Schmidt (arXiv 2505.06852).
   What is specific here is a single validation-chosen width per model, scaled by each feature's
   robust spread, applied to CatBoost's oblivious trees with no refit. This is a useful and cheap
   post-processing step, not a new learning algorithm.

## Bottom line

S-CatBoost is the best method in this benchmark (rank 1 of 9) and is significantly better than
every strong baseline, including plain CatBoost. Almost all of the margin over the other baselines
comes from CatBoost, though. The smoothing step reliably helps on a few smooth-target datasets
(up to −1.8%), never hurts by more than 0.05%, and costs one validation sweep over 8 widths. It is
an incremental, prior-art-adjacent improvement, not a new algorithm.
