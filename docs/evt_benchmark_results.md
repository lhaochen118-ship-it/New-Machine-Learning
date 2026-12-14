# Round 3b — E1 on the Grinsztajn numerical benchmark: results

The plan, `docs/evt_benchmark_plan.md`, was pushed in commit 277b333 before any run, and the
analysis followed it with no deviations. All 378 jobs finished without errors: 9 methods × 14
datasets × 3 seeds, each method tuned over 8 configurations on a validation split.

**Verdict under the pre-registered rule: FAIL.** E1 is significantly *worse* than 3 strong
baselines after Holm correction (LightGBM, CatBoost, HistGB). It is significantly better than none
of them, and its mean rank is 6.36, 8th of 9 methods. **Rating of this study: Failed.**

## Mean rank over the 14 datasets (1 = best)

| CatBoost | HistGB | LightGBM | XGBoost | ExtraTrees | RandomForest | E1-hard | **E1** | Linear |
|---|---|---|---|---|---|---|---|---|
| 1.71 | 3.36 | 3.57 | 4.21 | 5.07 | 5.86 | 5.93 | **6.36** | 8.93 |

## E1 against each baseline

r = mean score of E1 / mean score of B − 1, per dataset; r < 0 means E1 is better.

| baseline | median r | 95% bootstrap CI | E1 wins / losses | p(E1 worse), Holm |
|---|---|---|---|---|
| CatBoost | +5.0% | [+2.3%, +10.2%] | 0 / 14 | 0.0003 |
| HistGB | +3.0% | [+0.3%, +6.2%] | 2 / 12 | 0.008 |
| LightGBM | +2.5% | [+0.5%, +6.6%] | 2 / 12 | 0.016 |
| XGBoost | +3.2% | [−0.4%, +7.3%] | 4 / 10 | 0.12 |
| RandomForest | +0.1% | [−1.5%, +3.7%] | 6 / 8 | 0.31 |
| ExtraTrees (not strong) | +1.1% | [−1.8%, +5.8%] | 4 / 10 | — |
| Linear (not strong) | −25.1% | [−34.5%, −10.8%] | 14 / 0 | — |
| **E1-hard (ablation)** | +0.5% | [−0.5%, +1.3%] | 5 / 9 | p(better) = 0.84 |

## Secondary metrics

Classification accuracy and AUC, and regression R², are averaged over datasets and seeds. Fit
times are medians per configuration and per 8-configuration search.

| method | accuracy | AUC | R² | fit s (1 config) | fit s (8 configs) |
|---|---|---|---|---|---|
| CatBoost | 0.835 | 0.896 | 0.803 | 1.1 | 6.9 |
| HistGB | 0.832 | 0.895 | 0.794 | 0.2 | 1.9 |
| LightGBM | 0.831 | 0.895 | 0.794 | 0.1 | 1.2 |
| E1 | 0.823 | 0.885 | 0.779 | 22 | 172 |
| E1-hard | 0.824 | 0.888 | 0.780 | 3.0 | 19 |

Per-dataset means are in `results/round3b/bench_means.csv` and the tests in
`results/round3b/bench_tests.csv`.

## What this says about E1

1. **The soft mechanism gives no measurable gain at n ≤ 5000.** E1 beats its own hard ablation on
   only 5 of 14 datasets, with a median change of +0.5%. With thousands of rows, the posterior over
   cut locations is too narrow to change predictions much. This matches the round-3 hypothesis
   that it helps only at small n with small leaves, and the wine and friedman1 diagnosis.
2. **The base booster is weaker than mature GBDTs.** It uses depth-wise trees, 64 bins, the Taylor
   evidence split score and diagonal-Hessian multiclass. The hard ablation already ranks 7th,
   behind every GBDT.
3. **It costs about 10× more** than the hard version and about 100× more than LightGBM, because
   soft prediction and the leaf refit run in pure NumPy.

The bright spots are small and not significant: E1 was second of 9 on `credit` (0.4812 vs
CatBoost 0.4800) and close to the leaders on `house_16H`. It was best on no dataset.

## Rating

- Round 3 (Wave 0): **Failed**, unchanged.
- Round 3b (this study, E1 with an equal tuning budget on 14 benchmark datasets): **Failed**.

There is no evidence that E1 beats strong baselines. Continuing with E1 would require a new
hypothesis, for example a different base booster or using the cut posterior only at small n. That
would need its own pre-registration, not more runs of this one.
