# Round 9 experiment plan: GRAFT, OQB, SCD (pre-registered)

Written and committed **before** any Wave 0 run. The gates below are not changed after results are seen. Every
run, including failures, is reported in `docs/graft_results.md`.

## Candidates (round 9)

| Id | Name | One line | Code |
|---|---|---|---|
| D1 | **GRAFT** (Gaussian-process Residual Adjustment over a Forest of Trees) | CatBoost + LOO-gated posterior mean of the infinite-random-oblivious-forest GP fitted to honest 5-fold cross-fitted residuals | `graft/`, `benchmark/plugins/graft_plugin.py` |
| D2 | **OQB** (Optimal-Quantisation Borders) | CatBoost whose 254 split borders follow the density (E[(df/du)^2 \| u])^{1/3} in rank space | `benchmark/plugins/oqb_plugin.py` |
| D3 | **SCD** (Stein-Copula Directions) | CatBoost + 3 columns: first-order Stein direction and 2 principal-Hessian directions in Gaussian-copula space | `benchmark/plugins/scd_plugin.py` |

All three use exactly the 8 CatBoost baseline configurations (`CATBOOST_GRID`), choose one on the benchmark
validation split by the main metric (accuracy / R^2), and touch only the training rows in `fit`. Protocol v1.0
(`benchmark/protocol.py`) unchanged.

## Development disclosure

GRAFT's design was iterated on **seed 0 of cpu_act, pol and elevators** (three smoke runs that showed the
noise estimate collapsing under type-II ML; fixes: kernel geometry from the response as in round 8, noise ratio
and gate by closed-form LOO on the training rows). The final smoke result (`seed 0`): elevators R^2 0.9014 vs
CatBoost 0.8939, pol and cpu_act identical to CatBoost (gate = 0). Those three (dataset, seed) cells are therefore
not clean test cells for GRAFT; Wave 0 includes them, and the Wave 1 analysis is repeated **without seed 0** as
a robustness check. OQB and SCD were only checked on synthetic data.

## Error measure

Per (dataset, seed): error e = 1 - accuracy (classification) or 1 - R^2 (regression); relative change against a
reference r: (e - e_r) / e_r. Per dataset: mean over seeds of the relative change. Reference values come from
`benchmark/results/baselines_v1.0.jsonl` (same splits, same seeds, same versions).

## Wave 0 (screening)

Datasets: MagicTelescope, pol, eye_movements, cpu_act, elevators, wine_quality (the repo's standard Wave 0 set).
Seeds 0, 1, 2. Reference: stored CatBoost.

* **G0 (sanity, GRAFT only).** GRAFT_ZERO (gate forced to 0) equals CatBoost on every cell run (|diff| < 1e-9).
* **G1 (signal).** Mean relative error over the 6 datasets <= -1.0 % **and** better than CatBoost on >= 4/6
  datasets.
* **G2 (no harm).** No dataset with mean relative error > +2.0 %.
* **G3 (cost).** Median training time (selected configuration, incl. setup) <= 120 s per job on this machine.

A candidate goes to Wave 1 only if it passes G1, G2 and G3 (and G0 for GRAFT). If none passes, the round stops
at Wave 0 and is reported as a negative result.

## Wave 1 (main test)

All 14 datasets, seeds 0-4, every passing candidate plus its controls:

* GRAFT: GRAFT_NOGATE (gamma = 1), GRAFT_INSAMPLE (in-sample residuals), GRAFT_SURE (SURE gate).
* OQB: OQB_UNIFORM (same pipeline, uniform rank borders).
* SCD: none beyond CatBoost (the ablation is CatBoost itself).

Comparisons against all 10 stored baselines. Primary set of strong baselines:
**CatBoost, LightGBM, XGBoost, RandomForest, ExtraTrees**.

Statistics (per candidate vs each baseline, unit = dataset, value = mean over seeds of the paired error
difference):

* one-sided Wilcoxon signed-rank (candidate better), Holm correction over the 5 strong baselines, alpha = 0.05;
* two-sided Wilcoxon for "significantly worse", Holm over the 10 baselines, alpha = 0.05;
* effect sizes: mean relative error change, win/tie/loss count over 14 datasets, matched-pairs rank-biserial r;
* 95 % bootstrap CI (10 000 resamples over datasets) of the mean relative change;
* per-dataset paired t-test over 5 seeds is reported descriptively only;
* mean rank among the 11 methods (10 baselines + candidate).

Gates (fixed now):

* **W1-A (main claim, "beats >= 3 strong algorithms").** Significantly better (Holm-adjusted p < 0.05) than at
  least 3 of the 5 strong baselines.
* **W1-B (no significant loss).** Not significantly worse than any of the 10 baselines.
* **W1-C (strong, vs the best baseline).** Better than CatBoost on >= 9/14 datasets **and** one-sided Wilcoxon
  p < 0.05 vs CatBoost (unadjusted; reported with the Holm value).
* **W1-D (mechanism).** For GRAFT: GRAFT beats GRAFT_NOGATE and GRAFT_INSAMPLE on mean relative error. For OQB:
  OQB beats OQB_UNIFORM on mean relative error. Failing W1-D does not fail the candidate but is reported as
  evidence against the stated mechanism.

## Wave 2 (external check)

Only if a candidate passes W1-A and W1-B: the 21 extra datasets of `benchmark/results/v1.1` (if their data are
available here), seeds 0-2, vs CatBoost, same statistics. Otherwise Wave 2 is skipped and the reason recorded.

## Final classification (fixed now)

* **Strong Success**: W1-A, W1-B and W1-C pass.
* **Promising**: W1-A and W1-B pass, W1-C fails.
* **Inconclusive**: passes Wave 0 but fails W1-A or W1-B without being significantly worse than CatBoost, or
  Wave 1 could not be completed.
* **Failed**: no candidate passes Wave 0, or the candidate is significantly worse than any baseline.

---

## Amendment 1 (written after Wave 0 and an exploratory 14 x 5 run, before any run on the datasets below)

**What happened.** All three candidates failed the Wave 0 gates, so under the rule above round 9 stops and the
pre-registered pipeline is rated **Failed**. That rating stands and is not changed by anything below.

An exploratory (not confirmatory) run of OQB and SCD on all 14 datasets x 5 seeds was then made, clearly
labelled as such. OQB came out with a small but consistent gain over CatBoost (9 wins / 2 ties / 3 losses,
mean -0.46 %, one-sided Wilcoxon p = 0.0034) and over LightGBM and XGBoost. Because those 14 datasets were used to
look, they cannot confirm the effect.

**Confirmatory test of OQB on untouched data (Wave 2-C).** The 21 extra datasets of `benchmark/protocol.py`
(`EXTRA`), seeds 0-4, protocol v1.0, against the CatBoost, LightGBM and XGBoost results already stored in
`benchmark/ega_study/results/extended.jsonl` (same protocol, same grids). OQB has never been run on them. Control:
OQB_UNIFORM (same pipeline, uniform rank borders), also run on the 14 main datasets.

Gates (fixed now):

* **C1.** OQB better than CatBoost: one-sided Wilcoxon signed-rank over the datasets, p < 0.05, and mean
  relative error change < 0.
* **C2.** OQB significantly better (Holm over the 3 baselines, alpha = 0.05) than all three of CatBoost, LightGBM,
  XGBoost.
* **C3.** OQB not significantly worse (two-sided, Holm) than any of the three.
* **C4 (mechanism, reported, not a pass/fail condition).** OQB has lower mean relative error than OQB_UNIFORM on
  the 21 datasets and on the 14.

Classification rule for OQB (fixed now): C1, C2 and C3 pass -> **Promising** (it cannot be Strong Success,
because it was selected after failing the registered Wave 0 gate). Otherwise -> **Failed**.
Datasets with fewer than 5 ok seeds for OQB or for a baseline are dropped and reported.

## Amendment 2 (written after the exploratory GRAFT 14 x 5 run, before any GRAFT run on the datasets below)

**What happened.** OQB's confirmatory test (Amendment 1) failed C1 (vs CatBoost 9 wins / 3 ties / 9 losses,
p = 0.50), so OQB is rated **Failed**. An exploratory run of GRAFT on 14 x 5 (same code as Wave 0, no change
since) gave 10 wins / 3 ties / 1 loss vs CatBoost, mean -2.56 %, one-sided Wilcoxon p = 0.0010; without seed 0
(the development seed) the same 10/3/1, p = 0.0010. These 14 datasets were used to look, so this cannot confirm.

**Confirmatory test of GRAFT on untouched data (Wave 2-G).** Same design and the same gates C1, C2, C3 as
Amendment 1, with GRAFT in place of OQB, on the 21 extra datasets, seeds 0-4, against the stored CatBoost,
LightGBM and XGBoost of `benchmark/ega_study/results/extended.jsonl`. GRAFT has never been run on them; code
frozen at the commit that adds this amendment.

Operational note fixed now: Bioresponse has 419 features, and type-II ML keeps d x m x m arrays (about 7 GB), so
it runs alone (one worker) after the other 20; nothing in the algorithm changes. Datasets with fewer than 5 ok
seeds are dropped and reported.

Classification rule for GRAFT (fixed now): C1, C2 and C3 pass -> **Promising** (not Strong Success, because it was
selected after failing the registered Wave 0 gate). Otherwise -> **Failed**. The pre-registered pipeline of the
original plan stays **Failed** at Wave 0 whatever happens here.
