---
title: "R2SL · Research Execution Specification"
subtitle: "GRAFT V2 / Replicated Residual Subspace Learning — v1.0"
date: "16 December 2026"
---

# 0. Mission, scope, and immutable rules

**Research target:** improve held-out prediction risk of strong supervised tabular models, initially numeric regression, by estimating reproducible recoverable residual energy, selecting a small complementary function space, and certifying a frozen correction. Preserve GRAFT as a comparator, not a compulsory kernel. The proposed R2SL is not an established SOTA result. The principal claim is a testable *selection mechanism*, not the novelty of cross products, ridge regression, or confidence bounds.

**Source anchor:** [New-Machine-Learning, GRAFT commit 6a7805b](https://github.com/lhaochen118-ship-it/New-Machine-Learning/tree/6a7805b71f3cb9cce7147ad745ccee8b0c21cc9f). Read `docs/graft_theory.md`, `docs/graft_results.md`, `docs/graft_experiment_plan.md`, `graft/core.py`, `graft/model.py`, `benchmark/run.py`, `benchmark/protocol.py` before integration. Do not edit original GRAFT or stored results. Original result: 21 datasets, GRAFT vs CatBoost 13/4/4, mean relative error -1.04%, median -0.08%; original Wave 0 failed; 49/105 final models had gamma=0. Baselines on the 21 datasets were stored, not rerun. These facts motivate but do not validate R2SL.

**Hard mandates:**

- Freeze this version, seed list, dataset manifests, definitions, and gates before looking at new test outcomes. Record commit hash, package versions, CPU/GPU, data hashes, split hashes, time, and all errors. Do not silently edit thresholds or reinterpret claims. Any change requires a new version, reason, and fresh confirmation data.
- No validation/test leakage, no repeated certification after changing models, no same-split residual masquerading as independent evidence. Never train on final test outcomes or compute oracle selection on test for deployable methods.
- Primary deliverable is R2SL-S (strict), R2SL-E (exploratory, no no-harm claim), and R2SL-NS (single moment ablation). Certification compares against the exact frozen split-matched backbone. Full-train CatBoost is a separate practical comparator. The strict guarantee is for **capped squared loss**, not raw MSE, RMSE, R², every sample, every subgroup, OOD, or full-data retraining.
- Do not claim finite-sample safety of original GRAFT's LOO. Do not claim no-harm under heavy tails unless bounded/capped loss or another proven assumption is used. Do not claim universal dominance; if baseline is Bayes optimal, improvement is impossible in expected squared loss.
- Keep numeric regression primary. Binary classification is extension only; multiclass/categorical support is deferred. No manual dataset-specific switches. Data scarcity is a failure mode, not permission to shrink certification split or weaken gates.
- Reference code in this handoff demonstrates core numerics and deterministic split/feature/certificate pipeline. It is NOT a full repo integration, GPBoost run, or result on real datasets.

# 1. Data contract and split firewall

Inputs: X (n,d), finite float64 numeric; y (n,), finite real. Missing/categorical preprocessing only via training-fit transformer in future extension. Row IDs unique, duplication audit by feature/target hash. Reject constant y for relative-R² comparisons (report raw MSE), nonfinite arrays, n < 200 or d=0. External test remains untouched till freeze. For datasets using temporal, grouped, or duplicate-related structure use split by valid independent units; do not certify i.i.d. row claims unless justified. Group/temporal experiments reported separately.

**R2SL-S v1.0 honest partition:** within outer TRAIN only, deterministic PCG64(seed+104729) shuffle indices. B0=floor(0.55n), A=floor(0.125n), B=floor(0.125n), C=remainder (about 20%). Require A,B >= 20, C >= 30. Regression random split; synthetic and i.i.d. only. B0: fit backbone b, all transformations and candidate feature banks, whitening/covariance W, y mean and std, capped loss scale. A,B: compute residuals against THE SAME frozen b, screen groups and fit ridge. C: certify fixed candidate predictions; no model refit after C. Outer validation V: choose original baseline hyperparameters only on a development protocol that does not touch C (default fixed config for mechanism tests); do not use V to choose certified model unless candidates and selection are covered by a new independent C. Outer TEST: once only after freeze. For mechanism runs, compare the same b fitted on B0. For practical results, compare additionally with full-train tuned CatBoost on identical outer split (no certified claim relative to full-train comparator).

Use standardized target t=(y-mu0)/sigma0, sigma0=max(std(y_B0),1e-12). Backbone fitted on standardized labels. For original CatBoost baseline additionally reproduce stored config as appropriate; do not conflate standardized-target run with stored original. All features fit only on B0. Use standardization from B0 only; evaluation unstandardizes predictions. Strict certificate loss l= min((t-p)^2,L), L=16 fixed; raw MSE and R² are reported separately. Candidate corrections must not clip or modify baseline prediction at gamma=0. Certificate remains valid if y unbounded because loss is capped; numerical overflow must be prevented by clipping error before squaring.

**Alternative R2SL-CF:** full-data backbone with cross-fitted residuals may be studied as separate exploratory variant after main results. A/B residuals then dependent due to shared training; T3/T4 do not apply automatically. To certify full model, freeze that model and all variants before an independent holdout; never refit afterward. No automatic replacement of strict split.

# 2. Normative algorithm R2SL v1.0

## 2.1 Feature bank and covariance

All operator candidates fixed on B0. Let U be empirical mid-rank per feature defined by (# training values < x + # training values <= x)/(2 n_B0), in [0,1]. Deterministic sorted-array search. For future missing values impute B0 medians; not part of numeric v1.0. Build group maps below; center by B0 mean, remove columns with sd < 1e-8, divide by B0 sd, clip transformed features to [-5,5]. For feature group j compute p_j<=128, use capped columns (seeded fixed sample for >128), Sigma_j=Phi_B0^T Phi_B0/|B0|. No centering after this step. Fixed ridge lambda=0.1 on standardized columns; W_j=(Sigma_j+lambda I)^-1. Use Cholesky linear solves, no explicit inverse for production; W is notation. Do not align or alter features using A/B/C labels.

| Group | Raw map before B0 standardization | Locked limits |
|:--|:--|:--|
| 00 intercept | 1, retained separately, uncentered | 1 |
| 01 rank linear | U_j | max 128 columns |
| 02 hinges | max(U_j-q,0), q=.25,.5,.75 | max 128 |
| 03 pair interaction | (U_j-.5)(U_k-.5), j<k | max 128 |
| 04 RFF | sqrt(2/128) cos(U Omega + phase) | 128, Omega~N(0,4/d), phase U[0,2pi] |
| 05 raw linear | original X_j | max 128 |

If a group empty, skip with reason. Groups 00-05 mandatory; do not add high-order interactions in v1.0. Random draws use independent PCG64 seed+1009+group ID; ordered column selection by sorted sampled index, canonical lexicographic pair order. For large d do not enumerate all pairs in memory: sample rank indices then decode pairs. Feature bank fitting is label-independent conditional on B0. Add ORL, wavelet, partition groups only as named extension, separately frozen. Intercept must not be accidentally removed by centering. B0 normalization and W are deterministic, no C dependence.

## 2.2 Replicated recoverable energy

For group j, a=mean_A(r phi_j), b=mean_B(r phi_j), r=t-b_backbone(X) (notation b_backbone distinct from b moment). Define S_j=a^T W_j b. Keep signed score. Negative scores are not clipped in logs. Only S_j>0 eligible. Rank by descending S_j, ties group ID ascending; take top K=3. If none eligible, return frozen baseline, gamma=0 (do not consult C). There is NO p-value claim about S_j>0 alone. Score estimates a regularized opportunity, not realized risk gain. For optional cost-aware branch rank S_j / max(1,cost proxy), proxy frozen on B0; do not change main algorithm.

Ablations: NS replaces S_j with a_pool^T W_j a_pool (pooled A+B); same rows; biased nonnegative score. NOSELECT takes all six groups as candidates (more multiplicity); RAND samples up to K nonempty groups with fixed seed, without using score; fixed RFF and fixed rank linear. Fit each selected group independently; never concatenate after inspecting C. Optional JOINT group concatenates preselected groups and is a separately enumerated candidate before C.

## 2.3 Fit and freeze correction

On P=A union B, h_j(x)=Phi_j(x)^T w_j, with w_j=(Phi_P^T Phi_P/|P|+lambda I)^-1 Phi_P^T r_P/|P|. Candidate amplitude gamma in fixed grid [0.25,0.5,0.75,1.0]. Thus at most 12 distinct candidates plus baseline. Predictions f_jg=b+gamma*h_j. For R2SL-S do not use C to adjust weights, features, scales, lambdas or baseline. For R2SL-E choose candidate maximizing mean **raw** squared loss improvement on C; if <=0 fallback. This uses C as ordinary validation and makes no statistical safety claim. All variants use same split.

## 2.4 Certification (C-GRAFT, R2SL-S)

Set delta=0.05 (per fit; not simultaneous across entire benchmark; optional joint family needs adjusted delta). For each frozen candidate m compute paired improvement D_i = l(t_i,b_i)-l(t_i,f_m_i) in [-L,L]. n_c>=30, M=# frozen nonbaseline candidates. Sample mean dbar and unbiased sample variance s² (ddof=1). Use one-sided empirical Bernstein with Bonferroni:

r_m = sqrt(2 s² log(2M/delta)/n_c) + 14 L log(2M/delta)/(3(n_c-1)).

LCB_m=dbar-r_m. Alternative Hoeffding radius L sqrt(2 log(M/delta)/n_c) is a named ablation, never take min of both without allocating error to both. If max LCB > 0 select highest LCB, tie lexicographic (group ID, ascending gamma), else fallback baseline. If M=0 return baseline. Return diagnostics including all S, candidates, mean, variance, radius, LCB, selected group, gamma, reason, n_c, L, delta, SHA-256 candidate fingerprint, timings. Certification must be computed once. Strict gate may have low power; do not lower threshold after outcomes. If all candidates fail, report abstention and evaluate E separately. Certificate is per-fit and conditional on all non-C construction. For any population guarantee with uncapped squared error see T15 (open).

# 3. Normative pseudocode and API

```python
FIT(X_train, y_train, seed, cfg, mode):
    assert input_valid
    ids = split_indices(n, seed)  # B0,A,B,C
    train_stats = fit_target_scale(y[B0])
    t = train_stats.transform(y)
    base = fit_backbone(X[B0], t[B0], cfg)
    bank = fit_feature_bank(X[B0], seed)
    for group in bank:
        W[group] = regularized_covariance(group(X[B0]))
        a = mean((t[A]-base(X[A]))[:,None] * group(X[A]),0)
        b = mean((t[B]-base(X[B]))[:,None] * group(X[B]),0)
        score[group] = a @ solve(Sigma[group]+lam*I, b)
    chosen = deterministic_top_positive(score, K=3)
    if empty(chosen): return FROZEN_BASE
    frozen = []
    for group in chosen:
        w = ridge(group(X[A+B]), residual[A+B], lam)
        for gamma in [0.25,0.5,0.75,1.0]:
            frozen.append(FrozenCandidate(base, group,w,gamma))
    # all choices / predictions frozen BEFORE labels C are read
    if mode == "strict":
        selection = certify(frozen, base, X[C],t[C], L=16, delta=.05)
    elif mode == "explore":
        selection = empirical_raw_gain(frozen,base,X[C],t[C])
    return FrozenPredictor(base,selection,train_stats)

PREDICT(model,X):
    p = model.base(X)
    if model.gamma != 0: p += model.gamma*model.phi(X)@model.w
    return p*model.sigma0 + model.mu0
```

Expected class API: `R2SLRegressor(seed=0, backbone_factory=None, mode="strict", variant="full")`, fit(X,y)->self, predict(X)->(n,), extra_info()->JSON-serializable dict. Immutable fit config. State fields base_, group_, w_, gamma_, selected_, certificate_, scaler_, split_hash_, diagnostics_. Agent must not call predict on test during tuning. Return fallback exactly b in normalized space and same unstandardization (bitwise if possible). Deterministic reference defaults to Ridge solely for smoke; repo integration uses fixed CatBoost config #0 from CATBOOST_GRID or frozen baseline config. Never report reference Ridge as CatBoost.

Production module layout:
```text
r2sl/
  config.py          # frozen dataclasses, modes, config hash
  splits.py          # split firewall, group-aware extension
  backbone.py        # fit/predict adapters, no refit post-C
  features.py        # rank, raw, hinge, pair, RFF, small sparse bank
  moments.py         # covariance, replicated energy, scores
  operators.py       # ridge plus extension registry
  screening.py       # deterministic ranking and ablations
  certify.py         # paired capped loss, Bernstein, Hoeffding
  model.py           # fit/predict state machine
  diagnostics.py     # JSON, hashes, timing, failure reasons
  extensions/        # c_graft, h_graft, s_graft, orl, crop, dsd
benchmark/plugins/r2sl_plugin.py
experiments/r2sl/{synthetic,run,aggregate,stats,audit}.py
tests/{unit,mechanism,integration,stress}/
results/r2sl/{wave0,wave1,wave2,wave3}/
```

# 4. Mathematical theorem registry (proof obligations)

Each proof file must include exact statement, assumptions, lemma chain, constants or order terms, counterexamples/limitations, mapping to tests, and status PROVED / STANDARD / OPEN / FALSE. Experiments cannot turn OPEN into PROVED. No theorem may silently swap population and empirical quantities. Distinguish conditioning on B0 from unconditional inference.

## T01 — Exact residual risk decomposition (PROVED)

Assume squared loss, finite second moments, frozen b,h and iid new observation. Let f*=E[Y|X], g=f*-b. Show R(b+h)-R(b)=||h-g||²-||g||² by expanding and using E[(Y-f*)h]=0. Corollary: achievable gain <=||g||²; if g=0 no nonzero h improves expected MSE. Test U01/S01.

## T02 — Optimal projection and ridge energy (PROVED)

For fixed phi, m=E[r phi], Sigma=E[phi phi^T], G(w)=2w^T m-w^T Sigma w. Sigma PD -> w*=Sigma^-1m, optimal gain m^T Sigma^-1m. For PSD use Moore-Penrose pseudoinverse and m in range(Sigma), which follows by zero-variance null directions. Ridge w_lambda=(Sigma+lambda I)^-1m, penalized gain E_lambda=m^T w_lambda; unpenalized G(w_lambda)=E_lambda+lambda||w_lambda||² >= E_lambda. This equality needs population Sigma; empirical W from B0 is an approximation, not automatically a lower bound on true gain. Test U02/U03.

## T03 — Conditional unbiasedness of replicated energy (PROVED)

Conditional on B0, fixed feature map, W symmetric measurable in B0 alone and frozen b; A,B iid disjoint independent samples with finite second moments, m=E[r phi|B0]. Then E[a^T W b|B0]=m^T Wm by independence. E[a^T W a|B0]=m^TWm+tr(W Cov(a)). For W PSD bias nonnegative. No such guarantee for arbitrary cross-fitted residual dependence or W fitted on A/B; do not use pooled covariance for screening. Test U04/U05/S09.

## T04 — Exact variance of replicated energy (PROVED)

Let a=m+u,b=m+v with independent zero-mean u,v and covariance C_A,C_B conditional on B0. Expand cross terms; covariance terms with unmatched centered independent variable vanish. Var(a^T Wb)=m^T W C_A W m + m^T W C_B W m + tr(W C_B W C_A). Under null m=0, variance is trace term; for equal fold sizes n and fixed covariance C, scales as n^-2. This does not itself provide a valid p-value or dimension-free consistency. Tests U06, S07, S10.

## T05 — Confidence-aware scalar gate (PROVED)

For frozen h,b define A=E[rh], B=E[h²]. G(gamma)=2gamma A-gamma²B. If valid simultaneous bounds A>=A_L, B<=B_U and B_U>0, gamma=clip(A_L/B_U,0,1) maximizes lower quadratic; gain nonnegative. If A_L in (0,B_U), bound A_L²/B_U; if >=B_U, bound 2A_L-B_U. If B=0 return zero. Main implementation uses finite grid paired *capped* loss instead because raw squared loss is unbounded and capped risk does not admit quadratic decomposition globally. Test U07.

## T06 — Finite-sample capped-risk no-harm (STANDARD application)

Condition on construction data. Candidate list size M fixed before C; i.i.d. C and test; l in [0,L]. D in [-L,L]. Apply Maurer-Pontil one-sided bound to (D+L)/(2L), then union bound at delta/M. Formula section 2.4. On simultaneous coverage event, any LCB>0 implies population capped gain positive, and fallback has zero gain. Thus P(R_cap(selected)<=R_cap(b)|construction)>=1-delta. No claim about uncapped MSE or full-train baseline. Include Hoeffding variant proof via length 2L. Test U08/U09/S01/S12, report binomial CI on false acceptance.

## T07 — Finite-library oracle inequality (PROVED, not new)

For two-sided uniform error |Ghat_m-G_m|<=r with r=L sqrt(2 log(2M/delta)/n_c), select max(Ghat-r,0) with fallback. Show G_selected >= max(0,max_m G_m-2r). Proof: on uniform event, true gain >= selected LCB, which >= best oracle LCB or 0. Empirical Bernstein candidate-specific version gives G_selected >= max(0,max_m(G_m-2r_m)) if valid two-sided bounds with log(4M/delta) hold. Operational one-sided gate does not automatically give this two-sided event; use named version for proof validation. Q-aggregation already has oracle rates. Test U10.

## T08 — Local risk decomposition (PROVED)

For fixed mutually exclusive exhaustive partition C_j built without certification labels, overall improvement equals sum P(C_j) times conditional improvement. Certify simultaneously all candidate-region combinations, with independent calibration conditional on region and count; ensure minimum n_j >=30 or fallback baseline in that region. Shrink learned gate on construction data before certification. Never reuse same labels to define region and certify. Test U11/S06.

## T09 — Sparse random-partition approximation (STANDARD application)

Normalize PSD forest kernel by total positive mixture mass q=sum s_r². Sample order r with probability s_r²/q, subset of size r uniformly, Poisson thresholds per selected coordinate, one-hot leaf. Collision feature kernel estimate q/T sum indicator. For fixed finite n rows and fixed hyperparams, Hoeffding and union bound give T>=log(2n²/delta)/(2 eps²) for normalized entrywise error eps. For prediction bound derive resolvent identity: ||(K+lambda I)^-1-(Khat+lambda I)^-1|| <= ||K-Khat||/lambda² with PSD and lambda>0; include cross-kernel test term. Entrywise error alone not a guarantee of predictive accuracy. Test U12/S11.

## T10 — Orthogonal calibration/structural error (PROVED population)

Let B=b(X), g=f*-b, m(B)=E[g|B], q=g-m(B). E[q|B]=0, L2 Pythagorean decomposition. phi_tilde=phi-E[phi|B] orthogonal to any square-integrable function of B. Empirical projection is approximate; derive error bound in T14. Test U13/S08.

## T11 — Operator pursuit descent (PROVED population oracle)

For fixed g=f*-f_t, direction h, step gamma=<g,h>/||h||² gives exact decrease <g,h>²/||h||². If squared correlation >=rho>0 each step and signed unconstrained steps allowed, ||g_T||² <= (1-rho)^T ||g_0||². For gamma in [0,1], need positive alignment and nonbinding optimum or weaker decrease. Certification can refuse steps, so geometric convergence is NOT claimed for finite-sample CROP. Test U14.

## T12 — Uniform consistent subspace selection (OPEN, priority P1)

Given J fixed groups and B0 covariance W_j, derive uniform bound on |S_j - m_j^T W_j m_j| using finite moments, T04, Chebyshev + union (baseline proof) or sharper concentration. Then transfer to population ridge energy using covariance estimation error: |m^T(W_hat-W_star)m| <= ||m||²||Sigma_hat-Sigma||/lambda². If separation between K-th and K+1 score exceeds twice uniform error and top-K signals positive by margin, recover selected groups. Prove exact dependence on n_A,n_B,p,J,lambda, tails; state if p or J grows. Target stronger bound with effective rank, not merely union bound. A score gap can be zero; cannot guarantee rankings then. Tests S05/S10/S12.

## T13 — Effective-dimension risk and selection oracle (OPEN, primary novelty target)

For population covariance Sigma, d_eff(lambda)=tr[ Sigma(Sigma+lambda I)^-1 ]. Derive finite-sample prediction risk for selected ridge learner conditional on split, including bias lambda, effective dimension, estimation variance, selection regret, covariance approximation and screening error. Must distinguish reusing A/B for selection and fitting vs independent fit. Baseline theorem: use independent D_fit and condition on selection; extension: uniform over fixed family with A/B reuse. Do not assert d_eff rate without bounded/sub-Gaussian design, concentration and spectral assumptions. Compare to KRR/Ridge oracle results and Q-aggregation. Tests S08/S10/L01.

## T14 — Stability under feature orthogonalization and backbone refit (OPEN)

If q_hat approximates E[phi|B] with L2 norm error e, derive deviation of m, Sigma, energy and excess risk via Cauchy-Schwarz and resolvent. For baseline refit b' with ||b'-b||2<=eta, bound |G_b(h)-G_b'(h)|<=2eta||h||2 for fixed h and raw MSE. This does not preserve capped certificate after refit; show counterexample and keep no-refit mandate. Tests U15/U16/S08.

## T15 — Unbounded-loss certificate and detection boundary (OPEN)

Investigate robust paired loss estimation under explicit variance/tail assumptions (median-of-means or empirical Bernstein with known truncation bias). Derive uniform bound and lower bound for detecting weak recoverable energy; use Gaussian mean test with null m=0 vs local alternative, compare cross U-statistics literature. No distribution-free raw MSE no-harm claim with arbitrary heavy tails. Tests S07/S10/S12.

## T16 — Cost-aware adaptive operator selection (OPEN)

Define cost as pre-declared FLOP/time proxy measured without C. Prove regret relative to same budget feasible set, using uniform gain bounds and exact or approximate knapsack/greedy conditions. Counterexample to greedy optimality for non-submodular/redundant features required. If sequentially certifying, use fresh independent C_t and delta_t with sum<=delta; account for adaptivity. Tests U17/S11/L02.

# 5. Extension contracts (do not silently combine)

| ID | Locked construction | Conditions / primary comparison |
|:--|:--|:--|
| CG | Frozen b + GP trained on A+B true residual; kernel geometry and lambda set on B0 or A+B; same candidate grid, C certificate | Compare original GRAFT, no gate and RBF GP; T05/T06 |
| HG | Freeze shallow depth<=2 tree partition on A+B using predicted gain proxy; per region candidate h and gamma grid; certify region candidates jointly with delta/(K*M); n_region>=30 else baseline | Compare CG global and matched local stacking; T08 |
| SG | Replace dense forest kernel using sampled Poisson partitions, T in {64,128,256}; Ridge sparse CG/LSQR, tolerance 1e-6, maxiter 1000, record non-convergence | Compare dense kernel predictions and wall/RSS on n ladder; T09 |
| ORL | Freeze b, estimate m(b) with univariate spline using A, orthogonalize raw group features by B0-only regression on b (or independent fit); train structural component on B; all candidates including calibration-only certified on C | Compare calibrated baseline alone, ORL without residualization; T10/T14 |
| CROP | Up to 3 rounds, operators linear/hinge/RFF/forest. Separate discovery and certification folds per round, alpha spending delta/3, freeze candidate before each round's cert. Stop on no positive LCB or cost cap. No replacement of R2SL main | Compare equal-budget L2Boost and operator selection; T11/T16 |
| DSD | Fixed forest partition from B0; local linear correction centered within leaf; min support 30; smooth ridge feature correction separate; certify frozen candidates | Compare linear-leaf boosting, local linear forest, plain spline; T08/T11 |
| CLF | After regression freeze: binary logits offset, optimize penalized logistic NLL on A+B (not IRLS approximation claim). Use capped log loss, L=log(1/eps), eps=1e-6; candidates clipped probabilities only for loss; compare raw AUC/accuracy/log loss separately | New version, no regression certificate transfer; ensure both classes in training; multiclass deferred |

Extension stages are research directions, not completed implementations. If CG/SG uses original GRAFT settings, document any mismatch from original code (e.g., different residual construction, regularization). Prioritize R2SL mechanism, CG/SG, then ORL; only after evidence HG/CROP/DSD.

# 6. Test program and wave DAG

The accompanying TEST_REGISTRY.json is normative for individual tests. Each ID has dependencies, reproducible setup, metric, threshold, and action. U-tests deterministic; S-tests Monte Carlo; L-tests scale/integration; B-tests benchmark. Run U tests before S or integrations, no GPU required. For statistical tests, seeds are replicates, not independent datasets; for real benchmark use datasets as statistical unit.

**Registry execution rules:** PASS means all prescribed conditions satisfied; FAIL means at least one criterion violated; BLOCKED means dependency not PASS; ERROR means execution/environment error; SKIPPED only for explicitly optional extensions. No failure deletion. Store a JSON result per test with test ID, git SHA, config hash, seed(s), actual values, PASS/FAIL, runtime, peak RSS, error. A test cannot be called PASS based on prose alone. Run specified seeds 0..N-1, RNG numpy PCG64, test tolerance float64 unless otherwise specified. Monte Carlo use independent streams across folds, seed and evaluation. For mechanism tests use oracle b fixed equal to known base component, so residual family truly controlled; repeat with learned CatBoost only as additional realism, not replacement.

## Wave 0 — smoke and theory

U01-U17, S01-S12 and L01-L03. Default synthetic n=4000 (B0/A/B/C split), d=12 iid uniform [-1,1], noise N(0,0.2²), baseline b=2x0+x1, held-out test n=20000 independent. For R2SL core mechanism use E (no certificate) to measure screening and achievable raw gain; strict S for valid capped certificate. For small signal, report abstention. Pure-noise null uses independent fixed b and Gaussian noise; evaluate strict certificate using capped risk, plus known oracle raw gain <=0. For the Gaussian null with constant noise scale, E[min((eps-h)^2,L)] is minimized at h=0: the symmetric unimodal Gaussian places maximal mass in any centered interval, and integrate tail probabilities over [0,L]. Thus count any accepted nonbaseline correction as a false certification under S01; no population Monte Carlo classification is necessary for this test. Monte Carlo 200 replicates for null, 40 for other S cases unless registry overrides. Report observed false acceptance, exact binomial 95% interval, and test against null <=delta via one-sided binomial at .05 (not merely observed <=.05). Do not force 80% recovery if dictionary cannot represent truth; compare against population finite-library oracle approximated on large independent synthetic data. Oracle must use known residual function or independent massive generated labels; never use empirical test for deployable selection. For each group estimate m and Sigma on 200000 independent X rows using g*(X) instead of noisy residual; use the SAME feature map frozen on B0 and lambda=.1. Oracle opportunity E_j=m^T(Sigma+.1I)^-1m; top-K recovery ratio=max(E_j for selected)/max(E_j over bank), zero if no selected and denominator positive; omit only zero denominator with explicit reason. S09 score target is m_oracle^T W_B0 m_oracle (hold empirical W fixed); score MSE averaged over groups/replicates; rank error = fraction of strictly ordered group pairs inverted (ties in estimate count 0.5); use same W and groups for NS. Spearman and raw gain are additional diagnostics.

Hard gates: U01-U17 PASS for implemented branches; main U01-U10, U15-U16 required; branch tests U11-U14/U17 block corresponding extensions only. S01, S09, S12 required integrity; S02-S05, S07-S11 evidence; S06 for HG. Mechanism gate: on each of S02-S05 median top-K true oracle opportunity >=80% of library oracle, E median realized raw gain >0 in all four, strict false acceptance null not significantly >.05, and replicated score improves weak/noise ranking vs NS (S09). If FAIL, diagnose mechanism; no external confirmation, no post-hoc threshold override. L01 must show peak RSS <=2 GiB and no n-by-n allocation at n=100000 for core feature implementation. L02/L03 mandatory for claims about corresponding extensions and scalability.

## Wave 1 — development 35 datasets

Use original 14+21 numeric datasets as development only. Load benchmark/protocol.py; verify SHA, task, data provenance and dedup. Use common outer splits; correct eye_movements leakage (exclude if cannot sanitize), record all lineage. Prefer regression subset first. Seeds 0..4. Never combine old stored metrics with new split protocol. Rerun CatBoost on full outer train and B0 exact same config, preprocessing, target scale, and seeds. Same outer V and test; final strict method must not select model on C then optimize backbone on V unless a fresh C after selection. Version v1.0 default fixed CatBoost cfg[0] in mechanism comparisons; run tuned regime separately using V before independent certification (construct/pre-freeze all cfg candidates, allocate independent gate later; or choose cfg only inside B0). For equal-compute baseline allow more configs, seed ensemble, use actual elapsed budget and CPU threads; log tuning, total fit, peak RSS, prediction per 1k rows.

Models: CB-B0, CB-FULL, CB-B0 ensemble, CB-FULL ensemble/time-matched, linear residual, spline residual, RBF KRR, RFF ridge, GPBoost, original GRAFT, R2SL-S/E/NS/RAND/NOSELECT/fixed groups, optional CG SG ORL HG DSD CROP after relevant U/S/L pass. All residual baselines use same B0/A+B/C partition and matched gate mode where relevant; include ungated comparisons, but label. GPBoost and ML baselines train per official recommended interfaces. Do not equate equal 8 configs with equal compute.

Primary method comparison in Wave 1: R2SL-E vs NS and fixed group (selection efficacy), strict S vs E (risk/coverage), both vs GRAFT and full-tuned CatBoost (practical). Gate to Wave 2: R2SL-E mean relative raw MSE reduction >=1% and >=60% dataset wins against CB-FULL (regression), plus median >0; R2SL-E beats NS in paired dataset mean raw loss and scoring mechanism (exploratory p<.05); S safety diagnostics valid and strict coverage >=10% of seed fits or classify as conservative/no practical gain; time median tuning <=5x matched full CB. If not met: classify FAILED or INCONCLUSIVE with exact reason; retain negative results; may create new version on same dev pool only. Do not activate external tests until new version gates pass.

## Wave 2 — component ablations and compute frontier

Freeze candidate variants before jobs: NOREP/NS, RAND (seeded), NOSELECT, FIXED_RFF, FIXED_LINEAR, NO_CERT/E, ORL on/off (if used), exact GP vs SG. Match feature budget, fit rows, gate family and candidate count where possible; NOSELECT must account for actual number of C tests. Compare screening correlation between score and realized gain using nested training/evaluation, bootstrap over datasets. Record coverage, per-dataset raw MSE, capped loss, gamma, candidate distribution, variance term, threshold, total time, RSS, inference time. Use paired Wilcoxon signed ranks (dataset average raw loss difference, ties omitted, one-sided), Holm over predeclared comparisons. 95% bootstrap percentile CI on mean relative MSE (10000 resamples, seed 0). Also median, W/T/L (ties abs diff <=1e-10 relative to baseline), rank-biserial, worst degradation, fraction with >2% increase in MSE. If denominator zero, report absolute and exclude relative with reason; no silent drop. No p-value from pooling seeds as iid datasets.

Require primary R2SL-E selection better than NS and random with Holm p<.05 and practical gain >=0.5% relative on dev population, at least one Pareto-improving variant (raw MSE and total time vs GRAFT: <= both, strict in one), mechanism ablations not contradictory. If none, stop and report failure. Choose one primary model and one runner-up using preregistered dev score; freeze config and code hash. If strict S underpowered, primary E allowed but no certified no-harm claim for E.

## Wave 3 — independent confirmation

Collect manifest of at least 50 unique eligible external datasets never used for development in repo, ideally 50 regression plus separate classification when supported. Deduplicate against prior datasets by source and content. Source TabArena/OpenML/UCI, document versions, task, feature types, sample size, licenses. Numeric regression primary; mixed types and grouped data separate until supported. Fix splits (5 seeds) and matching budgets, no exploratory access to test outcomes before all jobs complete. Compare frozen selected method against CatBoost, LightGBM, XGBoost, ExtraTrees, SVM, KRR, GPBoost, TabM, RealMLP, TabPFN/TabICL when supported, AutoGluon; explain unsupported tasks/versions. No model-specific data hand cleaning. Foundation-model pretrained comparisons disclose compute and dataset exposure.

Primary hypothesis: R2SL vs full-tuned CatBoost in raw regression MSE. Secondary vs XGB/LGBM and selection controls; Holm over fixed primary set of 3 GBDT comparisons; report GPBoost and others descriptively or define separate Holm family before run. Acceptance: mean relative MSE improvement >=1%, median >0, W >=60%, primary adjusted p<.05, no catastrophic >10% degradation on >5% datasets, tuning median <=5x CatBoost and time-matched comparison not worse in mean. STRONG success: >=3% mean, >=1% median, >=70% wins, <=3x, significant vs all three GBDT, no major negative result hidden. "Promising" if primary statistical gain but practical/cost fails. "Inconclusive" if uncertainty spans trivial gain, not "equivalent"; "Failed" if worsens or lacks mechanism. Capped-risk claims apply only strict S vs exact frozen B0 model, report separately. No claim of SOTA without comparable modern baseline coverage. Do not discard outliers; report sensitivity leave-largest-out and across regimes after primary result.

## Wave dependency policy

Read DAG JSON. Within one wave parallelize only independent jobs; run successor wave only on predecessor PASS. Apply user compute convention: if >=70% of a job's input dependencies come from earlier incomplete results, defer to next wave (in fact any *required* incomplete dependency blocks). B0 data hashes and theoretical checks must precede scheduled compute. Max concurrency according to actual hardware/account limits (do not assume GPU allocation); CPU reference first. No private account credentials in code. Resource budgets documented per wave; record failed and queued jobs.

# 7. Outputs and reproducibility

Every run outputs:
- `run_manifest.json` (version, SHA, data hashes, split hashes, config, hardware, package versions, seed, mode, constraints);
- `test_results.jsonl` or `benchmark_runs.jsonl` (one immutable row per ID/seed/dataset including status and reasons);
- `theorem_registry.md` and proofs/counterexamples;
- `wave_summary.md` (gate checklist, observed metrics, decision and limitations);
- raw predictions for train/val/test tagged by partition, calibration scores, candidate hashes, elapsed times, peak RSS;
- `benchmark_summary.csv`, matrix by dataset and model, statistics CSV, optional XLSX;
- `CHANGELOG.md`, frozen config, dependency DAG, source and tests.

Required metrics: raw MSE, normalized MSE/1-R², R², RMSE, MAE, capped MSE at training-defined scale, win/tie/loss, confidence interval, Holm p, effect size, selected correction coverage, median/mean gain, negative tail, total runtime/tuning, per-1000 inference ms, peak RSS. For classification additionally accuracy, AUC, log loss and capped log loss, calibration error, class counts. Store baseline/predictions aligned by row IDs, not positional assumptions. Record no-harm false certification on synthetic population under known null; on real data avoid claiming observed losses verify population statement.

# 8. Prior-art matrix and publication limits

| Prior work (verified title/URL) | Overlap | Necessary control / novelty question |
|:--|:--|:--|
| [GPBoost, Sigrist 2022](https://jmlr.org/papers/v23/20-322.html) | boosting + GP, scalable inference | GPBoost and RBF residual baseline |
| [Additive Gaussian Processes, 2011](https://proceedings.neurips.cc/paper_files/paper/2011/hash/4c5bde74a8f110656874902f07378009-Abstract.html) | interaction kernel | no claim forest ANOVA kernel is wholly new |
| [Mondrian Kernel, 2016](https://proceedings.mlr.press/r14/balog16a.html) | partition/Laplace random features | SG relative to generic random features |
| [Kernel Conditional Moment Test, 2020](https://proceedings.mlr.press/v124/muandet20a.html) | residual moment energy | compare kernel-moment screening; distinguish risk-directed selection |
| [Dimension-agnostic inference using cross U-statistics](https://arxiv.org/abs/2011.05068) | split cross-products and self-normalization | compare null detection and power; no claim cross-products new |
| [Learn then Test, 2025](https://doi.org/10.1214/24-aoas1998) | risk calibration/multiple testing | certificate is application; compare valid alternatives |
| [Maurer–Pontil 2009](https://arxiv.org/abs/0907.3740) | empirical Bernstein | verify exact constants and assumptions |
| [Q-aggregation, 2013](https://arxiv.org/abs/1301.6080) | oracle inequalities | compare risk aggregation and theoretical rates |
| [Multicalibration as Boosting for Regression, 2023](https://proceedings.mlr.press/v202/globus-harris23a.html) | level-set residual boosting | CROP needs more than generic boosting |
| [Bayesian Hierarchical Stacking](https://arxiv.org/abs/2101.08954) | input-dependent weights | HG compare localized stacking |
| [Local Linear Forests](https://arxiv.org/abs/1807.11408) | smoothing linear correction | DSD compare direct local linear method |
| [TabArena, 2025](https://arxiv.org/abs/2506.16791) | modern tabular benchmarking | strong contemporary baselines and standard splits |

Key research question not answered by the basic identities: does replicated, covariance-aware recoverable energy predict *realized* finite-sample improvement better than ordinary CV, single-sample correlation, kernel specification tests, or Q-aggregation controls, under matched computational budget? T12-T16 need genuine new results and comparison. Claim only supported mechanism and regime. If null signal or calibration-data cost defeats performance, report negative discovery.

# 9. Final agent delivery checklist

- [ ] Original GRAFT preserved; branch/commit and assumptions logged.
- [ ] Reference tests run and whole registry implemented or explicitly BLOCKED.
- [ ] Proofs T01-T11 independently checked and T12-T16 status documented.
- [ ] All modes, feature maps, scoring, grid, tie rule, and fallback match specification.
- [ ] Calibration leakage assertions, mutation tests, independent source of W and no refit after certificate pass.
- [ ] Synthetic and regression datasets evaluated with frozen gates; negative results preserved.
- [ ] Equal row-budget and time-budget baseline comparisons included.
- [ ] Independent final external benchmark only after wave gate PASS.
- [ ] No false claims about proof, novelty, generalization, acceleration, or SOTA.
- [ ] Provide complete handoff with exact commit, run status, next actionable dependency.

**Version decision:** strict split and capped loss are deliberately conservative to make the initial certificate defensible. This sacrifices training data and certification power; compare with full-data baseline separately. Reference implementation uses numeric arrays and small dense group matrices (no dense n-by-n kernel). All extensions and open theorems are unresolved research tasks. No real benchmark results have been manufactured.
