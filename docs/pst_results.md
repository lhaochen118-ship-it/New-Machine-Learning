# Round 4, direction H2: PST Wave 0 results, rated Failed at Wave 0

- **Plan.** Pushed before the run (`docs/pst_plan.md`, commit ae8fffb).
- **Run.** 6 datasets, 3 seeds and 3 variants, 54 runs with no errors. Run time 14.2 minutes on
  4 CPUs.
- **Raw output.** `results/round4_pst/wave0.jsonl`; the gates are in
  `results/round4_pst/wave0_gates.txt`.
- **Reproduce:**
  ```bash
  cd experiments && python pst_wave0.py --out ../results/round4_pst/wave0.jsonl
  python pst_wave0_stats.py ../results/round4_pst/wave0.jsonl
  ```

## Gates

| Gate | Result | Decision |
|---|---|---|
| G1: PST against the better of its own endpoints (oblivious, free) | better on 4 of 6, but mean r = **+0.12%**; p = 0.42 | **FAIL** (needs mean ≤ −0.5%) |
| G2: PST against LightGBM | better on **6 of 6**, mean r = −3.5%; p = 0.016 | PASS |
| G2b: PST against CatBoost | worse on **6 of 6**, mean r = **+3.7%**; p(worse) = 0.016 | **FAIL** |
| G3: cost | median tuning time 4.6× CatBoost | PASS |
| G4: correctness | 4 unit tests pass | PASS |

**Wave 0: FAIL.** Under the plan, PST stops here and the 14-dataset benchmark is **not** run.

## Scores (mean over 3 seeds; log loss or RMSE)

| Dataset | CatBoost | LightGBM | PST | PST-free | PST-oblivious |
|---|---|---|---|---|---|
| MagicTelescope | **0.3313** | 0.3413 | 0.3338 | 0.3398 | 0.3350 |
| cpu_act | **2.3295** | 2.5425 | 2.3878 | 2.4325 | 2.4597 |
| elevators | **0.00222** | 0.00241 | 0.00235 | 0.00237 | 0.00229 |
| eye_movements | **0.6468** | 0.6517 | 0.6493 | 0.6500 | 0.6504 |
| pol | **0.0364** | 0.0447 | 0.0408 | 0.0428 | 0.0409 |
| wine_quality | **0.6610** | 0.6728 | 0.6629 | 0.6616 | 0.6627 |

## What we learned

1. **Partial sharing does not beat simply choosing between the two endpoints.** PST deviates from
   the shared split at only 0.2–4% of nodes. It sits between the oblivious and free trees, and is
   not better than the better of the two on average. On elevators it is 2.9% worse than the
   oblivious tree.
2. **The derived penalty is not the problem.** The gap is the same size as the gap between the
   endpoints themselves. Within the same engine, oblivious and free trees each win 3 of 6 datasets
   (mean −1.3% for oblivious, p = 0.22), so neither endpoint dominates.
3. **CatBoost's advantage is not only its symmetric trees.** Our own oblivious-tree engine, with
   the same tuning grid, is still 1–12% worse than CatBoost on all 6 datasets. That contradicts
   the assumption in §1 of `docs/next_directions.md`, which a small, untuned check had suggested.
   CatBoost differs in other ways too, for example:
   - border selection;
   - random strength in split scoring;
   - Bayesian bagging;
   - its leaf estimation.

   Which of these matters was not isolated here.
4. **The engine itself is reasonable.** All three variants beat the tuned LightGBM on most
   datasets. The weakness is not the code; it is the PST idea measured against CatBoost.

## Rating

**Failed at Wave 0.** PST beats LightGBM but not its own simpler endpoints, and it is
significantly worse than CatBoost. No claim of a new, better algorithm is made.
