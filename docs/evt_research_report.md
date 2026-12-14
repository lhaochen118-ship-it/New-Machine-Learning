# Round 3 — Evidence Trees: research report and final assessment

**Final rating: Failed.** All three pre-registered directions failed the Wave 0 gates, so
Waves 1 and 2 were not run, as the plan requires. Nothing here supports a claim that the
method beats strong baselines.

## 1. Audit of the state of the art (Phase 1)

The algorithms to beat are histogram GBDTs (XGBoost, LightGBM, CatBoost, HistGB), random
forests, ExtraTrees, and kernel SVMs. They share three root limitations that round 3 targeted:

1. **Hard cuts.** A tree's prediction is a step function. The cut location is a point estimate
   picked from a noisy score surface, so small data changes move it, and the steps add variance
   near boundaries. Ensembles reduce this only by averaging many trees.
2. **Ad-hoc complexity control.** Depth, number of leaves, min_child_weight, γ and λ are set by
   grid search. XGBoost's structure score is a Gaussian evidence without its Occam term (see
   Proposition 1), so it cannot penalise complexity by itself.
3. **No posterior over structure.** Bayesian tree methods (BART and its soft variants) have one,
   but they need MCMC and are far slower than histogram GBDT.

## 2. Directions considered (Phases 2–3), ranked before experiments

| rank | id | idea | expected gain | main risk |
|---|---|---|---|---|
| 1 | E1 PSB | route through each split by the exact posterior over its cut location, computed from the split-search histogram; refit leaves under the soft routing | smoother trees at almost no cost | the posterior may be too narrow, so no change, or too wide, so blur |
| 2 | E2 PAB | exact CTW average over all prunings of each boosted tree | data-driven depth control | shrinking each tree may only act like a smaller learning rate |
| 3 | E3 PSF | bagged conjugate-evidence trees with posterior routing | calibrated forest probabilities | overlaps with WildWood |
| dropped | — | information-criterion stopping inside boosting | — | already done by agtboost |
| dropped | — | evidence ("bf") stopping rule inside boosting | — | in development, trees stopped growing after ~30 rounds |

## 3. Prior art (Phase 5)

| work | venue | what it does | overlap with this round |
|---|---|---|---|
| WildWood (Gaïffas, Merad, Yu) | arXiv 2109.08010, 2021 | random forest; exact aggregation of all subtrees by CTW with out-of-bag weights | E3 and the forest form of E2 |
| agtboost (Lunde, Kleppe, Skaug) | arXiv 2008.05926, 2020 | GBDT with an information criterion for split stopping and tree count | the dropped stopping direction |
| Probabilistic regression trees (Alkhoury et al., NeurIPS 2020; Seiller et al., arXiv 2406.14033) | NeurIPS 2020 / arXiv 2024 | smooth trees: each split routes by a probability from the input's noise | E1 (soft routing), with a different source of softness |
| Soft BART (Linero & Yang, JRSS-B 2018); ASBART (arXiv 2310.13975) | JRSS-B / arXiv | Bayesian sum of soft trees by MCMC | E1 goal, by sampling instead of closed form |
| Soft decision trees (Irsoy et al. 2012; Frosst & Hinton 2017); Variational boosted soft trees (arXiv 2302.10706) | ICPR / arXiv | learned sigmoid gates | E1 output form |
| Buntine 1992; CTW (Willems et al. 1995) | Stat. Comput. / IEEE-IT | averaging over prunings | the recursion used in E2 |
| Mondrian forests (Lakshminarayanan et al., NeurIPS 2014) | NeurIPS | Bayesian hierarchical smoothing in forests | E3 leaf priors |

**Novelty status.** In the searches run (arXiv, venue sites, general web), no paper used the
closed-form posterior over cut locations from GBDT split histograms to soft-route Newton boosting
(E1), or CTW pruning averaging inside gradient boosting with Taylor evidence (E2). That shows only
that these combinations were not found. It does not establish novelty, and every component is
known.

## 4. Theory (Phase 4)

See `docs/evt_theory.md`. Four propositions are proved and tested: the Taylor evidence as the
XGBoost score plus an Occam term, the exact cut-posterior routing, soft refit as a Newton step, and
exact CTW pruning averaging. There is no generalisation theorem; one stated conjecture.

## 5. Experiments (Phases 7–8)

The plan, `docs/evt_experiment_plan.md`, was committed (fc360fe) before any benchmark run.
Configurations were chosen only on synthetic data.

Wave 0 used breast_cancer, wine, diabetes and friedman1 with seeds 0–2. HistGB and LightGBM were
tuned by 3-fold grid search; the candidates ran at one fixed configuration. Mean test scores (log
loss for classification, RMSE for regression; lower is better):

| method | breast_cancer | wine | diabetes | friedman1 | median fit s |
|---|---|---|---|---|---|
| E1-EvBoostSoft | **0.1316** | 0.0828 | **57.33** | 1.688 | 3.9 |
| E12-EvBoostHard (ablation) | 0.1407 | 0.0809 | 58.56 | 1.735 | 1.2 |
| E2-EvBoostPrune | 0.1377 | 0.1124 | 57.69 | 1.738 | 1.6 |
| E3-EvForestSoft | 0.1411 | 0.2088 | 57.33 | 2.471 | 36.5 |
| E3-EvForestHard (ablation) | 0.1421 | 0.1806 | 57.53 | 2.362 | 36 |
| HistGB (tuned) | 0.1346 | 0.0231 | 60.80 | 1.585 | 17 |
| LightGBM (tuned) | 0.2221 | **0.0217** | 60.70 | **1.512** | 1.3 |

Gates, as pre-registered (`results/round3/wave0_gates.csv`):

| gate | E1 | E2 | E3 |
|---|---|---|---|
| G0.1 tests | PASS | PASS | PASS |
| G0.2 mean ratio to ablation ≤ 0.98 | **FAIL** (1.080) | **FAIL** (1.132) | **FAIL** (1.050) |
| G0.3 geometric mean ratio to the better of HistGB and LightGBM ≤ 1.05 | **FAIL** (1.408) | **FAIL** (1.550) | **FAIL** (1.986) |
| G0.4 median fit ≤ 120 s | PASS | PASS | PASS |

**Reading the results honestly.**

- E1's soft routing beat its hard ablation in 9 of 12 cells, with a median ratio of 0.97. The
  pre-registered gate uses the *mean* ratio, which one wine cell drives (ratio 2.98, log loss
  0.111 vs 0.037). Under that gate E1 fails, and the gate is not changed after the fact. Even if
  G0.2 had passed, E1 fails G0.3: on wine its log loss is 3.8× the baselines', and on friedman1 its
  RMSE is 12% worse than LightGBM's.
- E1 and E3 had lower error than both tuned GBDTs on diabetes (about −6%) and E1 also on
  breast_cancer. These are 3-seed observations from a single Wave 0 and carry no significance.
- E2 (pruning average) was worse than no averaging on average. Shrinking each boosted tree toward
  its prefixes did not help.
- E3 was far behind on friedman1 and wine, which confirms the low rank given to it in §2.

## 6. Final assessment

- **Rating: Failed** (scale: Strong Success / Promising / Inconclusive / Failed). Every candidate
  failed Wave 0, so no Wave 1 statistical comparison against the 8 baselines was run. Running it
  would break the plan's rule against running jobs that depend on failed ones.
- **What was learned:**
  1. The exact cut posterior from GBDT histograms is cheap to compute, but for the data sizes here
     it is usually narrow, so soft routing changes predictions only slightly.
  2. Where it is wide (small n, as on wine), it blurs class boundaries that the tuned GBDTs keep
     sharp.
  3. Evidence-based stopping inside boosting stalls growth, because a root split must be
     justified before deeper structure is visible.
- **Limits of this study.**
  - Only small public datasets could be reached from this environment (OpenML, UCI, PMLB and
    Hugging Face were blocked).
  - Wave 0 used 4 datasets and 3 seeds.
  - The candidates were not tuned while the baselines were.
  - The implementation is pure NumPy.
- **If continued,** the most defensible next step is a new pre-registered round that tests E1 at
  larger n with a temperature on the cut posterior chosen by validation. That would be a new
  hypothesis, not a rescue of this round.

## 7. Addendum: round 3b

At the user's request, E1 was run on 14 Grinsztajn benchmark datasets with a tuning budget equal to
that of 7 baselines, under a separately pre-registered plan. Result: **Failed**. E1 ranks 8th of 9
and is significantly worse than LightGBM, CatBoost and HistGB. See `docs/evt_benchmark_results.md`.

## 8. Addendum: round 3c (root cause and fix)

See `docs/evt_root_cause.md`. The cut posterior is the wrong uncertainty under misspecification,
and that is structural. Post-hoc smoothing of LightGBM at the sampling scale gives a small gain:
2nd of 9 by mean rank, significantly worse than CatBoost, close to prior art. Rated Promising
only through the mean-rank clause of the pre-registered rule.

## 9. Addendum: round 3d (smoothing CatBoost)

Smoothing the tuned CatBoost gives a PASS under the pre-registered rule: rank 1 of 9, and
significantly better than XGBoost, LightGBM, CatBoost, HistGB and RandomForest. The M1 test
against CatBoost itself passes narrowly (p = 0.040). M2 against temperature scaling fails. The
improvement over CatBoost is at most 1.8% and zero on half the datasets, and plain CatBoost was
already significantly better than the other four. The honest reading is a small, cheap,
prior-art-adjacent post-processing gain, not a new algorithm. Details are in
`docs/evt_smooth_catboost_results.md`.

## 10. Addendum: round 3e (generalisation of smoothing)

Smoothing was applied to 5 more tree models. M1 passes (Holm) for DecisionTree (−10% median),
RandomForest (barely, gains of at most 0.6%) and HistGB (−0.09% median, up to −5.4%). It fails
for ExtraTrees and XGBoost. The verdict under the pre-registered rule is PARTLY GENERALISES.

The size of the effect follows how step-like the model is: large for a single tree, small for
boosting, near zero for forests. On classification, the gain is not separable from temperature
scaling except for the single tree. Details are in `docs/evt_smooth_general_results.md`.
