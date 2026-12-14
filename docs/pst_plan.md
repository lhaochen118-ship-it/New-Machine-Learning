# Round 4, direction H2: PST (partially shared-split trees), Wave 0 plan

This plan is written and pushed **before Wave 0 runs**. The idea comes from §2 (H2) of
`docs/next_directions.md`.

## Mechanism

Newton gradient boosting with depth-d trees, implemented in `pst/boost.py`.

- At each level, one shared split (feature, bin) is chosen by the gain summed over all nodes of
  that level. This is the same as an oblivious tree, the kind CatBoost uses.
- A node replaces the shared split with its own best split only if:

  > gain_own − gain_shared > c · σ̂²_node · 2 log K_node

  - σ̂²_node = Var(g)/mean(h) over the node's rows. Under no signal, the Newton gain of a fixed
    split is roughly σ²·χ²₁.
  - K_node is the number of valid candidate splits at the node.
  - 2 log K is roughly the expected maximum of K draws of χ²₁.

  So a node deviates only when its own split beats the shared one by more than the optimism of
  picking the best of K candidates.
- **PST uses c = 1.** The penalty is derived from that argument, not tuned.
- c = ∞ gives an oblivious tree (**PST-oblivious**). c = 0 gives a free depth-wise tree
  (**PST-free**).
- All three variants share everything else:
  - 128 quantile bins;
  - Newton leaves −G/(H + λ);
  - min 20 rows per side for a deviating split (shared splits have no minimum, as in oblivious
    trees);
  - internal 15% early-stopping split, patience 30, at most 1000 rounds.

This breaks rule 1 of `next_directions.md` (no rewritten boosting core). That is why the main
mechanism test compares variants **within the same engine**. LightGBM and CatBoost are the
external yardsticks.

**Correctness (G4).** Unit tests in `tests/test_pst.py`, all passing before this plan:
- c = ∞ never deviates, and its first split maximises the pooled gain (brute-force check);
- leaves are exact Newton steps;
- c = 0 deviates more often than c = 1.

**Disclosure.** Before writing this plan I ran an untuned smoke test on pol and elevators, seed 0,
with default settings (lr 0.1, depth 6, λ 3). On both datasets, PST-oblivious was best, PST was
second and PST-free was last. c = 1 was **not** changed after that.

## Wave 0

- **Datasets.** The same 6 datasets that the SEB plan chose in advance, with the round-3b
  splits and seeds 0–2.
  - Classification: MagicTelescope, pol, eye_movements.
  - Regression: cpu_act, elevators, wine_quality.
- **Tuning.** Each PST variant uses the 8 CatBoost configurations of round 3b
  (learning_rate, depth, l2_leaf_reg) and is selected on validation.
- **Baselines.** LightGBM and CatBoost tuned in round 3b on the same splits.
- **Score.** Log loss or RMSE, averaged over the 3 seeds. r = PST / reference − 1 per dataset.
  Tests are one-sided Wilcoxon signed-rank tests over the 6 datasets.

### Gates (all must pass)

- **G1, mechanism.** Compare PST with the better of its own two endpoints on each dataset,
  min(PST-oblivious, PST-free). r < 0 on at least 4 of 6 datasets, and mean r ≤ −0.5%.
- **G2, against LightGBM.** r < 0 on at least 5 of 6 datasets, and Wilcoxon p < 0.05.
- **G2b, against CatBoost.** Not clearly worse: mean r ≤ +1%, and the one-sided "PST is worse"
  Wilcoxon p ≥ 0.05.
- **G3, cost.** The median total tuning time of PST is at most 30× CatBoost's. This allows for a
  pure-Python engine against C++.
- **G4, correctness.** The unit tests above pass.

### Decision

- **If all gates pass:** run the 14-dataset benchmark of round 3b, with Holm-corrected Wilcoxon
  tests against the 5 strong baselines and the round-3b rating rule.
- **If any gate fails:** stop PST, report it as Failed at Wave 0, and do not run the 14 datasets.
- **Reported as context, not gated:** PST-oblivious against PST-free within the same engine,
  which measures the value of symmetric trees, and PST's deviation rate.

## Prior expectation

The smoke test above suggests that sharing helps and that deviating costs more than it gains. G1
may therefore fail, because the oblivious endpoint is likely the best variant. The gates are
fixed anyway.
