# R2SL Wave 0 — tóm tắt cổng

Kết luận cổng cơ chế: **ĐẠT**

| Test | Nhánh | Trạng thái | Giá trị quan sát chính | Ngưỡng |
|:--|:--|:--|:--|:--|
| U01 | core | PASS | {"discrepancy_eps0": 0.0, "discrepancy_with_noise_cross_term": 1.1102230246251565e-16} | <=1e-10 |
| U02 | core | PASS | {"abs_difference": 4.440892098500626e-16, "optimum": 1.4635899402230468, "max_random": -1.744969961946758} | <=1e-10; optimum >= 100 random coefficient vectors |
| U03 | core | PASS | {"identity_error": 4.440892098500626e-16, "ridge_gain": 3.9883171642941595, "pinv_projection_gain": 4.011717797733403, "finite": true} | <=1e-10; finite coefficients; nonnegative gain |
| U04 | core | PASS | {"mc_mean": 0.3211912303648453, "exact": 0.32000000000000006, "discrepancy": 0.0011912303648452527, "mc_se": 0.0017132450940307226} | abs discrepancy <=4 Monte Carlo SE |
| U05 | core | PASS | {"cross_mean": 8.479522959829325e-05, "cross_se": 0.0005630323787678185, "single_mean": 0.03989711758149673, "exact_single_bias": 0.04} | cross abs <=4 SE; single bias abs <=4 SE |
| U06 | core | PASS | {"ratio": 0.994961817621624, "analytic": 0.20039655795880135} | in [0.90,1.10] |
| U07 | core | PASS | {"optimum_discrepancy": 0.0} | matches known outputs 0,0,.5,1,0; optimum discrepancy <=1e-8 |
| U08 | core | PASS | {"perfect_accepted": true, "harmful_rejected": true, "tie_rejected": true, "lcb": 15.931123697780984} | perfect accepted; harmful & exact tie rejected; LCB match <=1e-12 |
| U09 | core | PASS | {"order_invariant": true, "tie_lexicographic": true, "duplicate_rejected": true} | tie lexicographic, invariant order, bounded loss <=16; delta/M matches M; invalid inputs r |
| U10 | core | PASS | {"min_slack": 1.0000056338554941e-12, "arrays": 27} | selected trueG>=max(0,max trueG-2r)-1e-12 for all feasible arrays |
| U11 | HG | PASS | {"global_gain": 0.0981132075471698, "weighted": 0.0981132075471698, "tests_count": 4} | sum weighted gains matches global <=1e-10; n=29 fallback; multiple testing count correct |
| U13 | ORL | PASS | {"norm2": 13.0, "calibration": 4.0, "structural": 9.0, "max_cond_mean_phi_tilde": 0.0} | norm²=13, components=4 and 9; E[phi_tilde|b]=0 |
| U14 | CROP | PASS | {"first_gain": 9.0, "final_norm": 0.0, "clipped_first_gain": 5.0} | first gain 9, final norm 0; correct clipping counterexample |
| U15 | core | PASS | {"construction_identical_under_C_mutation": true, "selection_orig": "None", "selection_mutC": "None", "test_label_independent": true} | candidate list, features, W, weights, base predictions unchanged; only selection may chang |
| U16 | core | PASS | {"constant_target_exact_baseline": true, "invalid_inputs_raise": true, "duplicate_feature_finite": true, "deterministic": true} | zero gamma exact baseline, invalid input raises, repeat values deterministic, ranks [.125, |
| U17 | CROP | PASS | {"greedy_gain": 3.0, "optimum_gain": 4.0} | cost never > budget; document greedy caveat (choose 3 vs 4), sum delta_t<=.05 |
| U12 | SG | SKIPPED | "SG extension (sparse random-partition GP) not implemented in this round" | binomial test for violation <=.05 not rejected at .05; approximate ridge resolvent bound v |
| S01 | core | PASS | {"reps": 200, "acceptances": 0, "rate": 0.0, "pvalue_greater_than_005": 1.0} | scipy.stats.binomtest(count,200,.05,alternative='greater').pvalue >= .05; report exact 95% |
| L03 | integration | PASS | {"jobs": 18, "schema_valid": true, "repeatable": true, "injected_failure_logged": true} | all completed eligible jobs valid; split/data identical; injected failure logged not fille |
| S02 | core | PASS | {"reps": 40, "median_ratio": 1.0, "omitted_zero_denominator": 0, "median_gain_E": 0.21080423713110952} | median ratio>=.8, median gain>0 |
| S03 | core | PASS | {"reps": 40, "median_ratio": 1.0, "omitted_zero_denominator": 0, "median_gain_E": 0.084451825742248} | median ratio>=.8, median gain>0 |
| S04 | core | PASS | {"reps": 40, "median_ratio": 1.0, "omitted_zero_denominator": 0, "median_gain_E": 0.1315377392781826} | median ratio>=.8, median gain>0; record bank approximation error |
| S05 | core | PASS | {"reps": 40, "median_ratio": 1.0, "omitted_zero_denominator": 0, "median_gain_E": 0.15572402153754683} | median ratio>=.8, median gain>0; report how often pair selected |
| S07 | core | PASS | {"nonnull_median_gain_E": 0.07743831784867578, "strict_power": 0.0, "all_finite": true} | no nonfinite; null signed score mean within 4 MCSE of 0; nonnull median E gain>0; report p |
| S12 | core | PASS | {"total_accepted": 0, "total_test_violations": 0} | strong-signal E median gain>0; no significant violation of cap null <=.05 in 200-rep S01;  |
| S06 | HG | SKIPPED | "HG extension (local partition candidates) not implemented in this round" | local median gain>global median gain; strict regional no-harm event conforms T08 |
| S08 | ORL | SKIPPED | "ORL extension (orthogonalized features) not implemented in this round" | ORL median gain>=calibration only; finite stable coefficients; report correlation and cova |
| S11 | SG | SKIPPED | "SG extension (sparse random-partition GP) not implemented in this round" | at T=256 median MSE <=1.05*dense MSE; RSS and time reported; no dense allocation in sparse |
| L02 | SG | SKIPPED | "SG extension (sparse random-partition GP) not implemented in this round" | converged or disclosed FAIL; subquadratic storage; <=2 GiB RSS |
| S10 | core | PASS | {"all_finite": true} | all finite, p<=128; positive median E gain on d=12,100; d=500 diagnostic no required win |
| L01 | core | PASS | {"traced_peak_scaling_exponent_20k_to_100k": 0.9986050923475832, "one_nxn_float64_mb_at_100k": 76293.9453125} | <=2 GiB RSS and no n x n matrix (instrument allocation); all finite |
| S09 | core | PASS | {"score_mse_S": 1.225361800748118e-05, "score_mse_NS": 0.00028263596990854025, "rank_error_S": 0.20599999999999993, "rank_error_NS": 0.29533333333333334} | replicated score mean squared error smaller than NS AND lower mean ranking error on nonnul |

## Danh sách điều kiện của cổng cơ chế (đặc tả mục 6)

- U lõi (U01–U10, U15, U16) đều PASS: True
- S01, S09, S12 (toàn vẹn) đều PASS: True
- S02: trung vị tỉ lệ oracle 1.0 (≥ 0,8), trung vị lợi ích E 0.2108 (> 0)
- S03: trung vị tỉ lệ oracle 1.0 (≥ 0,8), trung vị lợi ích E 0.0845 (> 0)
- S04: trung vị tỉ lệ oracle 1.0 (≥ 0,8), trung vị lợi ích E 0.1315 (> 0)
- S05: trung vị tỉ lệ oracle 1.0 (≥ 0,8), trung vị lợi ích E 0.1557 (> 0)
- S01 tỉ lệ chấp nhận sai không lớn hơn 0,05 một cách có ý nghĩa: True
- S09 điểm lặp tốt hơn NS: True
- L01 ≤ 2 GiB, không có ma trận n×n ở n = 100 000: True
