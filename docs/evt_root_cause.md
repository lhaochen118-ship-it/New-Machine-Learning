# Why E1 fails, and whether it can be fixed (rounds 3b → 3c)

## 1. Root causes

### Cause A: the Bayesian cut posterior is the wrong uncertainty and collapses at large n

`experiments/diag/posterior_width.py`, output in `results/round3b/diag_posterior_width.txt`. The
truth is smooth, y = sin(2πx) + N(0, 0.5²); the measurement is the first split on 256 bins, over
200 replicate datasets per n.

| n | sd of E1's cut posterior | real sampling sd of the fitted cut | ratio |
|---|---|---|---|
| 200 | 0.0131 | 0.0321 | 2.4 |
| 1 000 | 0.0046 | 0.0170 | 3.7 |
| 5 000 | 0.0014 | 0.0107 | 7.5 |
| 20 000 | 0.0008 | 0.0061 | 7.7 |
| 100 000 | 0.0001 (one bin) | 0.0039 | 26 |

- **[Empirical]** The real spread of the fitted cut shrinks at about the n^(-1/3) rate predicted
  by cube-root asymptotics: ×0.53–0.63 per 5× more data, against 5^(-1/3) = 0.585. See Bühlmann &
  Yu, *Analyzing bagging*, Ann. Statist. 30(4), 2002, and Banerjee & McKeague, *Confidence sets
  for split points in decision trees*, Ann. Statist. 35(2), 2007.
- **[Empirical]** The posterior shrinks much faster, roughly like 1/n, until it collapses into a
  single bin.

The reason is misspecification. The posterior assumes the truth *is* a step function. When the
truth is smooth, the step model is wrong, and a correctly specified Bayesian posterior over the
step location has no reason to match the sampling uncertainty. At n = 5000, the benchmark size,
the posterior is about 8× too narrow, so E1's soft routing barely changes anything. That matches
round 3b: E1 beat its own hard ablation on only 5 of 14 datasets, with a median change of +0.5%.
**This cause is structural, not a tuning problem.** No setting of E1's prior fixes it, because the
evidence term grows linearly in n.

### Cause B: E1's boosting core is weaker than mature GBDTs

On the 14 benchmark datasets, the hard ablation (same trees, no soft routing) ranks 7th of 9,
behind every GBDT. The post-hoc wine and friedman1 analysis
(`docs/evt_diagnosis_wine_friedman1.md`) found the same: the hard version loses as much as E1.
Depth-wise growth with min-leaf limits, 64 bins and the Taylor-evidence split score are the
candidate reasons. Not decomposed further.

### Cause C: cost

Soft routing is built into training and the leaf refit. E1 is about 10× slower than its hard
ablation and about 100× slower than LightGBM.

## 2. The fix tested (round 3c, pre-registered in `docs/evt_smooth_plan.md`, commit f312a00)

The fix keeps the one useful idea, routing across a cut with a width, and removes all three
causes:
- the width comes from the sampling scale, with one τ on the robust feature scale chosen on
  validation, instead of the collapsed posterior;
- it is applied post hoc to the tuned LightGBM of round 3b;
- training is unchanged, so the cost is only at prediction (median 2.4 s per split).

**This is close to prior art.** Probabilistic regression trees (Alkhoury et al., NeurIPS 2020)
route by a Gaussian spread around each cut. Liu, Luong, Boley & Schmidt (arXiv 2505.06852) smooth
fitted random forests post hoc. What is new here is at most applying this to a *boosted* model
with a single validation-chosen width.

## 3. Results on the 14 datasets (same splits and seeds as round 3b, results/round3c/)

- **Sanity check:** S-LGBM at τ = 0 reproduces round-3b LightGBM exactly (difference 0).
- **M1, mechanism: PASS.** S-LGBM beats its own LightGBM on 7 datasets and loses on 1. On the
  other 6, validation chose τ = 0, so nothing changed. One-sided Wilcoxon p = 0.012.
  - The effect is small: median −0.03% (95% CI [−0.96%, 0%]).
  - Where it helps, it helps by −0.1% to −4.6%: pol −4.6%, Ailerons −1.6%, MagicTelescope −1.4%,
    elevators −1.2%, house_16H −0.8%.
- **M2, not just calibration: FAIL.** On the 7 classification datasets, S-LGBM is not
  significantly better than T-LGBM, which only rescales LightGBM's probabilities (p = 0.15). For
  classification, the gain cannot be told apart from calibration.
- **Competitiveness: Promising under the pre-registered rule.** Mean rank 3.57, 2nd of 9 methods,
  behind CatBoost (1.79). Against the 5 strong baselines after Holm correction:
  - significantly better than none (best: against RandomForest, p = 0.16 after correction);
  - significantly worse than CatBoost (13 losses of 14, median +1.2%, p = 0.0006).

| method | mean rank |
|---|---|
| CatBoost | 1.79 |
| **S-LGBM** | **3.57** |
| HistGB | 3.79 |
| LightGBM | 4.21 |
| XGBoost | 4.57 |
| ExtraTrees | 5.43 |
| RandomForest | 6.14 |
| E1 | 6.57 |
| Linear | 8.93 |

## 4. Honest conclusion

- **E1 itself cannot be fixed** in the sense of making the Bayesian cut posterior useful at
  realistic n. The posterior is the wrong uncertainty under misspecification (cause A), and that
  is structural.
- **What survives is ordinary split smoothing at the sampling scale.** It gives a small, real
  improvement over the hard LightGBM it is applied to, and lifts LightGBM from rank 4.2 to 3.6.
  Under the pre-registered rule that rates **Promising**, but only through the "top 3 of 9 by mean
  rank" clause. It does not beat any strong baseline significantly, it remains significantly worse
  than CatBoost, and on classification its gain is indistinguishable from calibration.
- **It is not a new algorithm.** It is a known idea (PR-trees, post-hoc forest smoothing) applied
  to boosting.
- **A possible next step,** only as a new pre-registered study: smoothing CatBoost's symmetric
  trees, to see whether the same small gain carries over to the strongest baseline. Even if it
  does, it would be an incremental improvement, not a new method.
