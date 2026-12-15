# EGA (EGOP-Guided Augmentation): index of all results

This branch collects every EGA file in the repo. Everything here is also on `main`.

## Algorithm code
- `benchmark/plugins/ega_plugin.py`: original EGA (CatBoost pilot, EGOP by central differences, top-3 eigenvector projections, CatBoost refit)
- `benchmark/plugins/ega_variants.py`: ablation variants (K1, K5, PCA, PLGB, LGB_EGA, DUP, DOM, RMIX, EGA3)
- `benchmark/plugins/ega2.py`: EGA-2 (exact Gaussian-smoothed gradient of oblivious trees, eigengap k, axis filter)

## Benchmark results on 14 datasets (protocol v1.0, 5 seeds)
- `benchmark/results/new_algorithms/EGA.jsonl`, `compare_EGA.md`, `compare_EGA.xlsx`, `compare_EGA_overall.json`
- Random-direction control: `RAND.jsonl`, `rand_runs.jsonl`, `compare_RAND.*`, `ega_vs_rand.md`
- Overview with all algorithms: `overview.md`, `ML_Benchmark_14_Datasets_new_algorithms.xlsx`

## EGA study (theory, ablations, 35 datasets, EGA-2, EGA-3)
Folder `benchmark/ega_study/`:
- `PREREG.md`, `EGA2.md`, `EGA3.md`: pre-registered gates, committed before each run
- `THEORY.md`: propositions (axis-tree lower bound, EGOP in index space, Davis–Kahan)
- `RESULTS.md`: summary of all outcomes
- `results/`: raw runs (`synthetic`, `ablation`, `extended`, `ega2`, `diag`, `dup`, `ega3` .jsonl and .log), `RESULTS_raw.md`, `EGA3_results.md`
- Scripts: `synthetic.py`, `analyze.py`, `diag.py`, `analyze_ega3.py`

## Headline
- 35 datasets: EGA beats tuned CatBoost on 22/35 (mean −3.5% error, one-sided Wilcoxon p=0.048); beats random directions 23/35 (p=0.010)
- EGA-2 and EGA-3 did not improve on EGA; the mechanism behind the large gains (pol, pol_reg, Brazilian_houses) is still unexplained
