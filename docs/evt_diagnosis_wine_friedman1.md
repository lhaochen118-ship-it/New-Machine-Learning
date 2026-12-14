# Why E1 lost on wine and friedman1 in round-3 Wave 0 (post-hoc diagnosis)

This is exploratory analysis done **after** Wave 0, at the user's request. It does not change any
gate or rating. Setup: the round-2/3 splits (70/30, seeds 0–2) of `wine` (178 rows, 3 classes) and
`friedman1` (500 rows), each of the 8 E1 configurations in `experiments/evt_bench.py`, in soft
and hard mode. Mean test score over 3 seeds; lower is better. References: tuned LightGBM scored
0.0217 on wine and 1.512 on friedman1; untuned LightGBM defaults scored 0.031 and 1.645.

## wine: the gap is in the base booster, not in soft routing

| E1 config (lr, depth, min_leaf, λ) | soft | hard |
|---|---|---|
| 0.1, 6, 20, 1 (frozen round-3 config) | 0.083 | 0.081 |
| 0.1, 6, 5, 1 (best) | 0.075 | **0.064** |
| 0.1, 6, 50, 1 | 0.165 | 0.177 |
| 0.1, 6, 20, 10 | 0.085 | 0.095 |

- The hard ablation is just as far behind LightGBM as soft, so the 3–4× gap comes from the
  boosting core: one tree per class, a diagonal Hessian, and depth-wise growth with min-leaf
  limits.
- With only about 105 fitting rows, min_leaf ≥ 20 caps each tree at a handful of leaves, so depth
  4, 6 and 8 give identical results.
- Lowering min_leaf to 5 helps (0.064). Going lower (2), changing λ (0.01–10), or dropping early
  stopping (300 fixed rounds) did not close the gap (0.064–0.10).
- The cause is **not fully identified**. Leaf-wise growth with 31 leaves (LightGBM) works much
  better here than E1's depth-wise growth.
- Soft routing hurts slightly at the best config (0.075 vs 0.064). With so few rows the cut
  posterior is wide and blurs class boundaries.

## friedman1: soft routing helps, but the base booster is weaker

- Soft beats hard in 6 of 8 configs. With min_leaf 5: 1.79 vs 2.26. With depth 8: 1.68 vs 1.79.
- It is worse with min_leaf 50 (1.95 vs 1.80), where leaves are already large.
- The best E1 (depth 4, soft) reaches 1.632. That beats untuned LightGBM (1.645) but is still 8%
  behind tuned LightGBM (1.512).
- Depth 2–3 did not help (1.70–1.86).
- friedman1 is a smooth additive-plus-one-interaction function. Soft routing smooths the steps as
  intended, but on 350 training rows the remaining gap is again the base booster.

## Implication for the benchmark study

E1's soft mechanism helps most when trees have small leaves and moderate n, and it can hurt on very
small n. The wider question of whether E1 beats tuned GBDTs is decided only by the pre-registered
benchmark study in `docs/evt_benchmark_plan.md`, which gives E1 the same 8-configuration tuning
budget as each baseline.
