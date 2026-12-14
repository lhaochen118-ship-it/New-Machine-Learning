# Round 3 — Evidence Trees: mathematical theory

Every statement is labelled **[Proved]** (proof given here and checked by a unit test in
`tests/test_evt.py`), **[Standard]** (known result, reference given), **[Conjecture]** or
**[Empirical]**.

## 1. Setting

A tree partitions binned inputs by axis-aligned cuts `x_j < c`. Each node v holds the column sums
A_v = Σ_{i∈v} S_i of per-row statistics S_i. A *leaf model* gives a closed-form log marginal
likelihood (evidence) ℓ(A) and a posterior-mean value μ(A).

## 2. Leaf models

**Taylor-Gaussian (boosting).** At round t, with gradient g_i and Hessian h_i of the loss at the
current prediction, use the pseudo-likelihood exp(−β(Gf + ½Hf²)), G = Σg_i, H = Σh_i, and prior
f ~ N(0, 1/λ).

*Proposition 1 [Proved].* ℓ(G,H) = β²G² / (2(βH+λ)) − ½ log(1 + βH/λ) and
E[f | data] = −βG/(βH+λ).

*Proof.* Complete the square in f: −βGf − ½(βH+λ)f² = −½(βH+λ)(f + βG/(βH+λ))² + β²G²/(2(βH+λ)).
Integrating the Gaussian gives √(2π/(βH+λ)); times the prior normaliser √(λ/2π) gives
(1+βH/λ)^(−1/2). The posterior is Gaussian with the stated mean. ∎ (test: numerical quadrature.)

*Remark.* With β = 1 the first term is exactly XGBoost's structure score; the second is an Occam
factor that penalises leaves with large curvature mass. With β = 1 the posterior mean is XGBoost's
leaf weight. For squared loss the temperature β is set to 1/(validation MSE), i.e. the plug-in
noise precision.

**Dirichlet (forest classification)** and **Normal-Inverse-Gamma (forest regression)** use the
standard conjugate evidences [Standard; e.g. Murphy, *Machine Learning: a Probabilistic
Perspective*, 2012, §3.4 and §4.6]. Tests check them against the Pólya-urn and Student-t
predictive chains. Children inherit a prior centred on the parent posterior (hierarchical
shrinkage).

## 3. Direction E1 — posterior split routing (PSB)

At node v with MAP feature j, the posterior over the cut location c, with a uniform prior over the
valid cuts (at least m rows on each side), is

  p(c | data_v) ∝ exp(ℓ(A_L(c)) + ℓ(A_R(c))).

*Proposition 2 [Proved].* For a new input x, the posterior probability that the split at v sends
x left is π_v(x) = Σ_c p(c | data_v) 1[bin_j(x) < c]. All the p(c) come from the same histogram
that split search builds, so the cost is O(B) extra per node.

*Proof.* Marginalise the indicator over the posterior of c. The p(c) use only the cumulative
histograms A_L(c), which split search computes anyway. ∎ (test: brute-force enumeration of cuts
for a stump.)

Prediction routes x through the MAP tree with these probabilities, so a leaf's membership is the
product of π or 1−π along its path. **Caveat.** This is not the full posterior mean of a tree,
because the subtree structure and leaf values come from the MAP cut. The prediction is a
deterministic *soft tree* whose softness is set by the data instead of a learned temperature.
Truncation keeps 99.9% of the mass and at most 32 cuts.

*Proposition 3 (soft leaf refit) [Proved].* Given the soft memberships P_{i,ℓ}, the leaf values
that maximise the second-order Taylor objective Σ_i Σ_ℓ P_{iℓ}(g_i f_ℓ + ½ h_i f_ℓ²) − ½λ Σ f_ℓ²
(with temperature β) are f_ℓ = −β Σ_i P_{iℓ} g_i / (β Σ_i P_{iℓ} h_i + λ).

*Proof.* The objective separates over leaves and is a concave quadratic in each f_ℓ; set the
derivative to zero. ∎ (test.)

*Conjecture 1.* Soft routing lowers the variance of a boosted ensemble near split boundaries at a
bias cost of the order of the posterior width of the cut. It helps when the true function is
smooth across cut locations and hurts with genuine discontinuities.

## 4. Direction E2 — exact averaging over prunings (PAB)

Grow the MAP tree to depth D and give each node of depth d the split prior p_d = α(1+d)^(−β_s)
(α = 0.95, β_s = 2, as in BART; Chipman, George & McCulloch 2010). For each node define
P_v = (1−p_d) e^{ℓ_v} + p_d P_left P_right, with P_v = e^{ℓ_v} at leaves.

*Proposition 4 [Proved; Standard — CTW, Willems, Shtarkov & Tjalkens 1995; Buntine 1992].* P_root is
the prior-weighted sum, over every pruning T' of the grown tree, of Π_{leaves of T'} e^{ℓ}. With the
stop weights w_v = (1−p_d)e^{ℓ_v}/P_v, the recursion
pred(v, x) = w_v μ_v + (1−w_v) pred(child(x), x) gives the exact posterior-mean prediction over
prunings in O(depth) per row.

*Proof.* Induction on height: expand the product P_left P_right over the prunings of each child. ∎
(test: brute-force enumeration of every pruning of a depth-3 tree.)

*Caveat.* Leaf evidences use the per-round Taylor pseudo-likelihood, so the "posterior" is a
generalised-Bayes object. In boosting it shrinks each tree towards its shallower prefixes.

## 5. Direction E3 — posterior-routed evidence forest (PSF)

E3 bags evidence trees with conjugate leaves and uses Proposition 2 routing. With hard routing and
pruning averaging, it is close to WildWood (Gaïffas, Merad & Yu, 2021), which does exact subtree
aggregation in random forests with out-of-bag weights. E3 differs only in using in-sample
conjugate evidence and cut-posterior routing.

## 6. Complexity [Proved]

Growth costs the same as histogram GBDT: O(n d') per level for the histograms plus O(d' B) for the
scores. E1 adds O(B) per node for the cut posterior. Soft prediction costs O(n · E[#leaves reached]
· s), where s ≤ 32 is the support size; the worst case is 2^D leaves per row. The soft refit adds
one membership pass per round. E2 adds O(#nodes) per tree and O(depth) per row.

## 7. What is not claimed

There is no consistency or generalisation-bound theorem for E1–E3. Any accuracy claim is
**[Empirical]** and rests only on the pre-registered experiments in
`docs/evt_experiment_plan.md`.
