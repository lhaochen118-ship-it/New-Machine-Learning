# Round 3e results: does post-hoc split smoothing generalise to other tree models?

- **Plan.** Pushed before the run (`docs/evt_smooth_general_plan.md`, commit 79ca06e).
- **Data.** 14 datasets, 3 seeds and 5 models, 210 runs with no errors. Run time 14.7 minutes on
  4 CPUs.
- **Raw outputs.** `results/round3e/`.
- **Reproduce:**
  ```bash
  cd experiments && python evt_smooth_gen_bench.py --out ../results/round3e/smooth_gen.jsonl
  python evt_smooth_gen_stats.py ../results/round3e/smooth_gen.jsonl
  ```

## Checks

- **τ = 0 is exact.** The largest gap from each model's own prediction is 1e-12 for the sklearn
  models and 6e-4 on the raw-score scale for XGBoost, from XGBoost's float32 summation.
- **Truncation.** At most 1.8e-5 of the probability mass was dropped by the truncation.
- **Compute cap.** The cap stopped the τ sweep in 5 of 42 RandomForest runs and 4 of 42 ExtraTrees
  runs. In those runs, τ values of 0.2 and above were unavailable on the larger datasets. The cap
  was set before the run and can only make smoothing look worse.

## Pre-registered result

| Model | Median change | Wins / losses / ties | p (Holm) | M1 | M2 vs temperature scaling (clf) |
|---|---|---|---|---|---|
| DecisionTree | **−10.4%** | 14 / 0 / 0 | 0.0003 | **PASS** | better, 6 wins and 1 loss (p = 0.016) |
| RandomForest | 0.00% (largest gain −0.6%) | 6 / 0 / 8 | 0.047 | **PASS**, barely | worse, 1 win and 6 losses |
| ExtraTrees | 0.00% (largest gain −1.1%) | 4 / 1 / 9 | 0.125 | FAIL | worse, 0 wins and 6 losses |
| XGBoost | 0.00% (largest gain −0.9%) | 4 / 1 / 9 | 0.125 | FAIL | 4 wins and 2 losses (p = 0.16) |
| HistGB | −0.09% (largest gain −5.4%) | 8 / 1 / 5 | 0.023 | **PASS** | 4 wins and 3 losses (p = 0.29) |
| *LightGBM (round 3c, context)* | −0.03% | 7 / 1 / 6 | 0.012 | PASS | FAIL |
| *CatBoost (round 3d, context)* | −0.00% | 9 / 4 / 1 | 0.040 | PASS | FAIL |

**Verdict under the pre-registered rule: PARTLY GENERALISES.** M1 passes for 3 of the 5 models:
DecisionTree, RandomForest and HistGB. The rule needs 4 for "GENERALISES".

## What this means

1. **Smoothing almost never hurts.** Across 70 model-and-dataset pairs, the worst result is
   +0.11% (HistGB on wine_quality). Validation picks τ = 0, which is the original model, whenever
   smoothing does not help.
2. **How much it helps depends on how step-like the model already is**, as predicted before the
   run.
   - **Single tree.** Large gain: −10% median, and up to −40% (house_16H), −38% (MagicTelescope)
     and −34% (california). This is the known benefit of soft decision trees. A smoothed single
     tree is still far behind the ensembles: about 13–20% worse in median than RandomForest,
     LightGBM and CatBoost from round 3b, and worse on all 14 datasets.
   - **Boosting** (HistGB, XGBoost, LightGBM, CatBoost). A small gain on the same smooth-target
     datasets as before: pol, elevators, MagicTelescope, house_16H and Ailerons. HistGB gains
     5.4% on pol and 2.1% on elevators. On the other datasets the gain is zero. 3 of these 4
     models pass M1.
   - **Forests** (RandomForest, ExtraTrees). Almost no gain (at most −1.1%), and only on
     regression. Averaging hundreds of trees already smooths the surface, and ExtraTrees already
     draws its cuts at random. On classification, plain temperature scaling beats smoothing on
     both forests, so here smoothing is at best a weak recalibration.
3. **On classification, the gain for boosted models is not separable from recalibration.** M2
   fails or is not significant for every boosted model. It succeeds only for the single tree.
4. **Novelty.** None of this is new as an idea: soft or probabilistic trees (for example
   Alkhoury et al., NeurIPS 2020) and post-hoc smoothing of forests (Liu, Luong, Boley & Schmidt,
   arXiv 2505.06852) cover it. What these rounds add is a careful, pre-registered measurement of
   how much a single validation-chosen smoothing width helps strong tuned models.

## Bottom line

Split smoothing is a safe, cheap post-processing step that helps step-like models.

- It helps a single tree a lot.
- It helps boosted models a little, mainly on smooth-target data.
- It hardly helps forests.

It is not a general improvement for all tree models, and it is not a new algorithm.
