# Round 3 — Evidence Trees: algorithm specification

Module: `evtrees/` (binning.py, leafmodels.py, tree.py, boost.py, forest.py). Public estimators:
`EvidenceBoostClassifier`, `EvidenceBoostRegressor`, `EvidenceForestClassifier` and
`EvidenceForestRegressor`, all scikit-learn compatible.

## EvidenceTree.fit(Xb, S, n_bins, rows)
```
stack ← [(rows, depth 0, root prior)]
while stack:
    r, d, ctx ← pop
    A ← Σ_{i∈r} S_i ; ℓ_v ← model.score(A, ctx) ; μ_v ← model.value(A, ctx)
    if d = max_depth or |r| < 2·min_leaf: leaf; continue
    H[j,b,:] ← histogram of S over bins (one bincount per stat column)
    L[j,c] ← cumsum_b<c H ; R ← A − L ; valid ← both sides ≥ min_leaf
    s[j,c] ← score(L) + score(R)   (−∞ if not valid)
    (j*,c*) ← argmax s
    support_v ← {(j*, c, p_c)}, p_c ∝ exp s[j*,c], top 99.9% mass, ≤ 32 cuts
    split_rule "always": split at (j*,c*); "bf"/"max": split only if Bayes factor/best > ℓ_v
    push children with prior model.child_ctx(A, ctx)
compute CTW stop weights w_v (Proposition 4)
```

## Prediction modes
- `hard`: route by (j*, c*), output μ_leaf.
- `soft`: route left with π_v(x) = Σ_c p_c 1[bin_{j*}(x) < c], so leaf weight = product along the path;
  output Σ_leaf weight · μ_leaf (Proposition 2).
- `prune`: pred(v) = w_v μ_v + (1 − w_v) pred(child), with hard routing (Proposition 4).

## Evidence boosting
```
split off 15% validation (stratified for classification); bin on the fit rows only
F ← 0 (regression: y standardised)
for t = 1..max_rounds:
    β ← 1 / MSE_val (squared loss) or 1 (log loss)
    for each output k (one tree per class, diagonal Hessian):
        g, h ← loss derivatives at F ; S ← [g, h]
        tree ← EvidenceTree(TaylorGaussian(λ, β)).fit(Xb, S)
        if mode = soft and refit: tree.refit_leaves(Xb, S, soft)   (Proposition 3)
        F_k += η · tree.predict(Xb, mode)
    stop when the validation loss has not improved for `patience` rounds; keep the best prefix
```
Frozen configuration: η 0.1, depth 6, min_leaf 20, λ 1, 64 bins, patience 30.

## Evidence forest
200 bootstrap trees, depth ≤ 16, min_leaf 2, mtry √d (classification) or d/3 (regression), with
Dirichlet(strength K) or NIG(0, 1, 1, 1) leaves on standardised y. The output is the mean of the
tree outputs in the chosen mode.

## Complexity
See `docs/evt_theory.md` §6. The implementation is pure NumPy with no compiled kernels, so fit
times are 2–20× those of LightGBM on the same data.

## Logging and outputs
The boosting estimators store `val_curve_` (validation loss per round) and `n_rounds_`. The runner
writes one JSON line per (dataset, method, seed) with metrics, fit and predict time, and peak
Python memory.
