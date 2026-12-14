# PST against the 5 best-suited algorithms per dataset: plan

Written and pushed **before the run**, at the user's request: "So sánh PST với 5 thuật toán khác
chuyên dụng cho mỗi bài toán / dataset đó".

This is a **descriptive comparison**. It does not change the Wave 0 verdict (`docs/pst_results.md`,
Failed).

## Candidates

The pool has 9 algorithms. For each dataset, the 5 "best-suited" algorithms are the 5 with the
best mean **validation** score over the 3 seeds. Test scores are not used to choose them, so the
choice is not tilted for or against PST.

- **From round 3b** (tuned with 8 configs each, same splits): XGBoost, LightGBM, CatBoost, HistGB,
  RandomForest, ExtraTrees, and Linear (logistic or ridge regression).
- **New**, tuned the same way (8 configs, chosen on validation):
  - **MLP:** quantile-normal input transform, early stopping, standardised target for regression.
  - **kNN:** standardised inputs, k ∈ {5, 10, 20, 50}, uniform or distance weights.

SVM is left out because an RBF SVM with probabilities on 5000 rows costs too much for this pool.

## PST

- **Settings.** Exactly as in Wave 0: c = 1, and the 8 CatBoost-grid configs chosen on
  validation.
- **Datasets.** All 14 datasets of round 3b. For the 6 Wave-0 datasets, the existing PST runs are
  reused. PST is deterministic for a given seed.

## What is reported

- **Per dataset:**
  - PST's test score;
  - the 5 chosen algorithms;
  - PST's rank among the 6;
  - how many of the 5 PST beats;
  - r against the validation-best of the 5.
- **Overall:**
  - PST's mean rank among the 6 across datasets;
  - one-sided Wilcoxon over the 14 datasets of PST against the validation-best specialised
    algorithm;
  - mean rank of all 10 algorithms;
  - pairwise Wilcoxon tests of PST against each algorithm, with Holm correction.
