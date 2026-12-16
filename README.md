# CSAK – Centered‑Stump ANOVA Kernel machine

Nguyên mẫu nghiên cứu một thuật toán học có giám sát cho **dữ liệu bảng cỡ nhỏ và vừa**, nằm giữa
cây quyết định và phương pháp nhân.

> **Benchmark cố định 10 baseline × 14 bộ dữ liệu** để đánh giá thuật toán mới: xem [`benchmark/`](benchmark/README.md).

**Ý tưởng trong một câu:** đặt đặc trưng vào không gian thứ hạng (copula); khi đó hiệp phương sai
của một *ensemble vô hạn các stump đã trừ trung bình, ngưỡng đều theo phân vị* đúng bằng nhân
Sobolev bậc 1 trung bình 0, và của các *hàm bản lề đã khử xu hướng* đúng bằng nhân Sobolev bậc 2.
CSAK trộn hai loại này (cộng phần tuyến tính) cho **từng đặc trưng**, ghép bằng nhân tích ANOVA,
giải chính xác bằng quá trình Gauss và học trọng số trộn bằng evidence.

Hệ quả (chứng minh trong [REPORT.md](REPORT.md)):

* bất biến với mọi biến đổi đơn điệu của đặc trưng, như cây;
* mỗi đặc trưng tự chọn "bậc thang" (kiểu cây) hay "trơn" (kiểu spline);
* phân rã Hoeffding/ANOVA **chính xác** của hàm đã học; mọi chỉ số Sobol toàn phần trong $O(n^2d)$;
* độ nhạy của ma trận nhân với $m$ hàng outlier ở đặc trưng bị chặn bởi $O(m/n)$;
* cận tổng quát hoá có tính đến sai số của copula thực nghiệm (DKW).

> **Trạng thái trung thực.** Đây là một *tổ hợp mới có nguyên lý* của các mảnh đã biết
> (stump kernel của Lin & Li 2008, SS‑ANOVA của Wahba, nhân ANOVA trung bình 0 của Durrande et al.
> 2013), không phải một mô hình học máy mới về nguyên lý. Smoke test trên 6 dataset (5 seed)
> **không** cho thấy CSAK ngang hoặc vượt XGBoost/LightGBM/SVM nói chung: nó tốt ở hồi quy với hàm
> trơn hoặc độ trơn hỗn hợp, nhưng kém hơn ở phân loại và chậm hơn ($O(n^3)$). Xem mục 11–13 của
> báo cáo.

## Vòng 2: phát triển CSAK thành thuật toán mới (kết quả: Failed)

Module riêng `qsa/` (không sửa `csak/`) thử bốn hướng sửa các nguyên nhân gốc của CSAK:
D1 GAM nhóm lồi trên đặc trưng cầu phương của nhân CSAK, D2 CSAK + likelihood Bernoulli (Laplace),
D3 đặc trưng tương tác ngẫu nhiên, D4 cộng tính + cặp chọn bằng vi phạm KKT. Kế hoạch và ngưỡng
PASS/FAIL được ghi trước khi chạy.

**Kết quả trung thực:** cả bốn hướng đều FAIL gate Wave 0, nên Wave 1 (14 dataset, 8 baseline,
kiểm định thống kê) và Wave 2 không chạy; đánh giá cuối là **Failed**. Điều sửa được: log loss
phân loại giảm khoảng một nửa so với CSAK (D1, D4). Điều không đạt: hồi quy có tương tác
(mixed_smoothness) vẫn kém CSAK hơn 5%. Không có bằng chứng nào về ưu thế so với XGBoost,
LightGBM, SVM hay CatBoost.

| Tệp | Nội dung |
|---|---|
| `docs/qsa_research_report.md` | kiểm toán, các hướng, prior art, kết quả, đánh giá cuối |
| `docs/qsa_theory.md` | định nghĩa, mệnh đề Q1–Q7 kèm chứng minh, nhãn đã chứng minh / giả thuyết |
| `docs/qsa_algorithm_spec.md` | đặc tả và mã giả, cách tái lập |
| `docs/qsa_experiment_plan.md` | kế hoạch đăng ký trước, kết quả Wave 0, mọi thay đổi kèm lý do |
| `qsa/` | `features.py`, `solvers.py` (FISTA), `models.py` (D1, D3), `laplace.py` (D2), `pairs.py` (D4) |
| `tests/test_qsa.py` | 20 test |
| `experiments/qsa_*.py`, `results/round2/` | script chạy, chấm gate, số liệu thô |
| `experiments/fetch_seaborn_data.py` | tải CSV seaborn‑data vào `data/seaborn/` (không lưu trong repo; OpenML/UCI không truy cập được khi chạy) |

## Cài đặt

```bash
pip install -e .                    # chỉ numpy, scipy, scikit-learn
pip install -e ".[experiments,test]"  # thêm xgboost, lightgbm, pandas, pytest
```

## Dùng

```python
from csak import CSAKRegressor, CSAKClassifier

reg = CSAKRegressor(random_state=0).fit(X_train, y_train)
y_hat = reg.predict(X_test)

s = reg.sobol_indices()          # {"variance", "first_order", "total"} theo từng đặc trưng gốc
w = reg.component_weights()      # trọng số stump / linear / hinge đã học cho từng đặc trưng

clf = CSAKClassifier().fit(X_train, y_train)
proba = clf.predict_proba(X_test)
```

Tham số chính: `components` (mặc định `("stump","linear","hinge")`), `max_order`
(`None` = tích đầy đủ, `2` = tương tác bậc ≤2, `1` = cộng tính), `copula_mode`
(`"linear"` hoặc `"step"` cho bất biến đơn điệu chính xác cả lúc dự đoán), `n_bins`
(mật độ ngưỡng học được; thực nghiệm cho thấy dễ quá khớp), `kernel="rbf"` (baseline GP‑RBF).

## Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `csak/kernels.py` | nhân stump, bin, tuyến tính, bản lề; tích phân Gram chính xác |
| `csak/copula.py` | biến đổi copula thực nghiệm (mid‑rank) |
| `csak/model.py` | `CSAKRegressor`, `CSAKClassifier`, evidence + gradient, chỉ số Sobol |
| `tests/test_csak.py` | 20 test: các đồng nhất thức (Bổ đề 1–2), PSD, gradient, Định lý 1 bằng Monte Carlo, bất biến, API |
| `docs/derivations.md` | các phép tính chi tiết |
| `experiments/` | dataset, baseline, script chạy, khôi phục Sobol, tổng hợp bảng |
| `results/` | CSV kết quả thô và `summary.md` |
| `REPORT.md` | báo cáo nghiên cứu 14 mục |

## Tái lập

Mọi seed cố định (0–4), mọi phép chia giống nhau giữa các phương pháp. Trên 4 lõi CPU:

```bash
pytest -q                                              # ~1 phút
cd experiments
python run.py --suite main --jobs 4                    # ~7 phút
CSAK_CACHE_GB=3 python run.py --suite digits --jobs 1  # CSAK trên digits chậm (xem báo cáo)
python run.py --suite ablation --jobs 3
python run.py --suite robust --jobs 4
python sobol_recovery.py
python summarize.py                                    # ghi results/summary.md
```

Phiên bản đã dùng: Python 3.13, numpy 2.5, scipy 1.18, scikit‑learn 1.10, xgboost 3.4,
lightgbm 4.7. Dataset chỉ gồm các bộ đi kèm scikit‑learn và bộ tổng hợp, vì OpenML/UCI không truy
cập được từ môi trường chạy thí nghiệm.

## Kết quả smoke test (tóm tắt)

RMSE (hồi quy, thấp hơn là tốt) và accuracy / log loss (phân loại), trung bình 5 seed:

| dataset | CSAK | GP‑RBF | SVM | XGBoost | LightGBM | RF |
|---|---|---|---|---|---|---|
| diabetes (RMSE) | 55.57 | **54.77** | 54.78 | 57.59 | 60.23 | 57.67 |
| friedman1 (RMSE, sàn 1.0) | 1.063 | **1.013** | 1.735 | 1.547 | 1.563 | 2.220 |
| mixed_smoothness* (RMSE, sàn 0.5) | **0.567** | 0.803 | 1.090 | 0.616 | 0.616 | 0.713 |
| breast_cancer (acc / logloss) | 0.959 / 0.175 | 0.957 / 0.165 | **0.967 / 0.108** | 0.960 / 0.130 | 0.964 / 0.211 | 0.959 / 0.269 |
| wine (acc / logloss) | 0.970 / 0.121 | 0.956 / 0.131 | 0.989 / 0.085 | **0.996** / 0.053 | 0.989 / **0.027** | 0.993 / 0.139 |
| friedman1, biến đổi đơn điệu (RMSE) | **1.063** | 3.435 | 3.766 | 1.547 | 1.563 | 2.225 |
| mixed*, 5% ô outlier (RMSE) | **0.807** | 1.478 | 1.943 | 0.823 | 0.824 | 0.931 |

\* dataset tổng hợp được thiết kế để kiểm tra giả thuyết của CSAK; thắng ở đó không chứng minh
vượt trội nói chung. CSAK chậm hơn SVM/GBDT (1–24 s mỗi lần fit so với 1–6 s kể cả tìm kiếm lưới).
Biến thể cộng tính (`max_order=1`) tốt hơn rõ ở phân loại (log loss 0.048 trên wine, 0.123 trên
breast_cancer).

Bảng đầy đủ: [results/summary.md](results/summary.md).

## Round 3: Evidence Trees (`evtrees/`), rated Failed

This round is a new algorithm family, independent of CSAK and of the round-2 `qsa/` module.
It does exact Bayesian averaging inside histogram trees:

- **E1:** soft routing by the closed-form posterior over cut locations, in Newton boosting.
- **E2:** exact CTW averaging over prunings of boosted trees.
- **E3:** a posterior-routed conjugate forest.

The four core formulas are proved in `docs/evt_theory.md` and checked by `tests/test_evt.py`. The
gates were pre-registered in `docs/evt_experiment_plan.md` before any benchmark run. All three
directions failed Wave 0, so Waves 1 and 2 were not run. See `docs/evt_research_report.md` and
`results/round3/`.

```bash
python -m pytest tests/test_evt.py
cd experiments && python evt_run.py --methods E1-EvBoostSoft,E12-EvBoostHard,HistGB,LightGBM --out ../results/round3/wave0.jsonl
python evt_gates_wave0.py ../results/round3/wave0.jsonl 1
```

### Round 3b: E1 on 14 Grinsztajn benchmark datasets, rated Failed

E1 was compared with 7 tuned baselines, every method getting the same budget of 8 configurations.
The plan was pre-registered in `docs/evt_benchmark_plan.md` and the results are in
`docs/evt_benchmark_results.md`.

- **Ranking:** E1 ranks 8th of 9 methods.
- **Significance:** it is significantly worse than LightGBM, CatBoost and HistGB after Holm
  correction.
- **Soft routing:** no measurable gain over the hard ablation.

A post-hoc diagnosis of the earlier wine and friedman1 losses is in
`docs/evt_diagnosis_wine_friedman1.md`.

The data come from the user's mirror of `inria-soda/tabular-benchmark` (see the plan). Put the CSVs
in `data/grinsztajn/{clf_num,reg_num}/`, then run:

```bash
cd experiments && python evt_bench.py --out ../results/round3b/bench.jsonl && python evt_bench_stats.py ../results/round3b/bench.jsonl
```

### Round 3c: root cause and attempted fix, rated Promising under the pre-registered rule (small effect)

- **Root cause.** E1's Bayesian cut posterior shrinks roughly like 1/n, while the real spread of a
  fitted cut shrinks like n^(-1/3). At n = 5000 the posterior is about 8× too narrow. E1's own
  boosting core is also weaker than LightGBM.
- **Fix tested.** Post-hoc Gaussian smoothing of a tuned LightGBM's splits, with one width chosen
  on validation (`evtrees/smooth.py`).
- **Result.** It ranks 2nd of 9 by mean rank, but its gain over plain LightGBM is small, it is
  significantly worse than CatBoost, and it is close to prior art.

See `docs/evt_root_cause.md`; the plan is in `docs/evt_smooth_plan.md`.

### Round 3d: smoothing the tuned CatBoost, rated PASS under the pre-registered rule (small effect)

- **Method.** The same post-hoc split smoothing, applied to the tuned CatBoost's oblivious trees
  (`soft_raw_catboost`).
- **Result.** It ranks 1st of 9 and is significantly better than all five strong baselines,
  including plain CatBoost (9 wins, 4 losses; p = 0.040).
- **Caveat.** Most of that comes from CatBoost itself. The smoothing gain is up to −1.8% on
  pol and elevators, zero on 7 datasets, not separable from temperature scaling on classification,
  and close to prior art.

See `docs/evt_smooth_catboost_results.md`; the plan is in `docs/evt_smooth_catboost_plan.md`.

### Round 3e: does smoothing generalise to other tree models? Rated PARTLY GENERALISES

- **Models tested.** The same post-hoc smoothing on DecisionTree, RandomForest, ExtraTrees,
  XGBoost and HistGB, each compared with its own unsmoothed version.
- **Result.** It passes for 3 of 5 models (DecisionTree, RandomForest, HistGB):
  - single tree: −10% median gain;
  - boosting: small gains on smooth-target data;
  - forests: almost none.
- **Caveat.** It rarely hurts, but it is not a new algorithm.

See `docs/evt_smooth_general_results.md`; the plan is in `docs/evt_smooth_general_plan.md`.

### Round 4, direction PST (partially shared-split trees), rated Failed at Wave 0

- **Result.** PST beats the tuned LightGBM on 6 of 6 Wave-0 datasets, but is worse than CatBoost on
  6 of 6 (mean +3.7%). It is also not better than simply using its own oblivious or free trees.
- **Consequence.** The 14-dataset benchmark was not run.

See `docs/pst_results.md`; the plan is in `docs/pst_plan.md`.

**PST against the 5 best-suited algorithms per dataset** (descriptive, not pre-registered as a
benchmark):

- PST ranks 2nd of 10 overall and is significantly better than XGBoost, LightGBM, HistGB,
  RandomForest, MLP, kNN and Linear.
- It is significantly worse than CatBoost, and beats the best-suited algorithm on only 2 of 14
  datasets.

See `docs/pst_vs_specialised_results.md`.

## Round 9: GRAFT (`graft/`), rated Promising

**GRAFT** (Gated Residual Adjustment with Forest-kernel Tikhonov) adds a closed-form Gaussian-process
correction to CatBoost: margin = CatBoost(x) + γ·kᵀ(K + λD)⁻¹z. The kernel is the round-8 infinite random
oblivious-forest kernel in rank space. λ is chosen by leave-one-out on honest cross-fitted residuals, and the
gate γ ∈ [0, 1] by a closed-form LOO criterion; γ = 0 is exactly CatBoost. Two other directions were tried in
the same round: OQB (density-optimal CatBoost borders) and SCD (Stein/pHd directions as extra features).

- **Pre-registered pipeline: Failed.** All three directions failed the Wave 0 gate (GRAFT: cpu_act +2.09%).
- **Exploratory, 14 datasets × 5 seeds:** GRAFT beat CatBoost on 10, lost 1 (−2.56%, p = 0.001) and was
  Holm-significantly better than all 5 strong baselines; mean rank 1.96 of 11.
- **OQB confirmatory test on 21 unused datasets: Failed** (ties CatBoost, 9/3/9, p = 0.50).
- **GRAFT confirmatory test on 21 unused datasets (Amendment 2): passed C1–C3 → Promising.** Better than CatBoost on 13, tied 4, worse 4 (mean −1.04%, median −0.08%, one-sided Wilcoxon p = 0.028, CI touches 0); better than LightGBM 19/2 and XGBoost 20/1 (Holm p ≤ 0.0001); not significantly worse than any. The edge over CatBoost is small and fragile (without nyc-taxi: p = 0.052).**
- **Costs:** about 20–30× CatBoost's training time and O(n²) memory.

Docs (Vietnamese): `docs/graft_research_report.md`, `docs/graft_theory.md`, `docs/graft_algorithm_spec.md`,
`docs/graft_experiment_plan.md`, `docs/graft_results.md`. Code: `graft/`, `benchmark/plugins/{graft,oqb,scd}_plugin.py`,
`tests/test_graft.py`. Raw results: `benchmark/results/round9/`.

```bash
export BENCH_DATA=/path/to/data
python -m benchmark.run --algos benchmark.plugins.graft_plugin:GRAFT --datasets elevators --seeds 0 --out /tmp/graft.jsonl
python experiments/round9_confirm.py benchmark/results/round9/confirm21_graft.jsonl GRAFT
```

## Round 10: R2SL v1.0 (`r2sl/`, branch `r2sl`), rated Failed

R2SL (Replicated Residual Subspace Learning) was executed from the supplied research package
(`docs/r2sl/spec_v1.0/`, all 11 SHA-256 sums verified). A CatBoost backbone is fitted on 55% of the training rows
(B0); six label-free feature groups are scored by the replicated cross-moment a'Wb between two disjoint folds A and B;
the top-3 groups are fitted on A+B and frozen; the fourth fold C either certifies a candidate (strict mode, empirical
Bernstein with Bonferroni, capped loss) or picks the best raw gain (exploratory mode).

- The production package matches the normative reference exactly (39 tests in `tests/test_r2sl.py`).
- **Wave 0** (synthetic, oracle backbone): 27 registry tests PASS, 5 extension tests SKIPPED, 0 FAIL; the mechanism
  gate passes (oracle-energy recovery 1.0 on S02-S05, 0/200 false certifications, replicated score beats the pooled
  score in S09, 445 MB peak RSS at n = 100 000). The strict certificate never accepted a correction: its fixed
  term 14L log(2M/delta)/(3(n_C-1)) exceeds the largest possible standardized gain at these sample sizes.
- **Wave 1** (19 regression datasets x 5 seeds, CatBoost config 0): R2SL-E is +14.7% MSE vs CatBoost on the full
  training split (wins 2/19); it improves on its own 55%-data backbone by 1.6% (19/19 wins), which recovers about a
  tenth of the data lost to the split. Strict coverage 0%. Gate failed; Waves 2-3 not run.

Details: `docs/r2sl/results_round10.md`, `docs/r2sl/theorem_registry.md`, `results/r2sl/`.
