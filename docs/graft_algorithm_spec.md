# Vòng 9 — Đặc tả thuật toán: GRAFT, OQB, SCD

Lý thuyết: `docs/graft_theory.md`. Kế hoạch và cổng (đăng ký trước): `docs/graft_experiment_plan.md`.
Kết quả: `docs/graft_results.md`.

## 1. GRAFT — Gaussian-process Residual Adjustment over a Forest of Trees

Mã: `graft/core.py` (số học), `graft/model.py` (mô hình), `benchmark/plugins/graft_plugin.py` (plug-in).

### Đầu vào / đầu ra
* `fit(X, y)`: $X\in\mathbb R^{n\times d}$ (số), $y$ (hồi quy: số thực; phân loại: 0/1), `task`, `seed`, `cfg`
  (một trong 8 cấu hình CatBoost của baseline).
* `predict(X)`, `predict_proba(X)` (phân loại), `extra_info()` (γ, LOO gain, tr S, siêu tham số).

### Hằng số cố định
`R = 8` (bậc tương tác tối đa của nhân), `m_fit = 1000` (hàng dùng cho ML-II và chọn λ), `maxiter = 60`,
5 fold cho phần dư chéo, lưới λ ∈ {2^-6, …, 2^10}, cận log α ∈ [−7, 7], log τ² ≥ −12.

### Mã giả

```
SETUP(X, y, task, seed)                       # chạy 1 lần cho mỗi (dataset, seed), có cache
  rm  ← RankMap.fit(X);  U ← rm(X)            # hạng mid-rank, (0,1)
  t   ← standardise(y)        (phân loại: 2y−1 rồi chuẩn hoá)
  θ   ← argmax_θ  log N(t_S | 0, K_θ(U_S,U_S) + τ² I)     # ML-II, L-BFGS-B, gradient giải tích, S = 1000 hàng
  m0  ← CROSSFIT(X, y, cfg = CATBOOST_GRID[0])             # biên OOF 5-fold
  z0, d0 ← WORKING_RESPONSE(y, m0);  s ← sqrt(mean(z0²/d0));  d0 ← d0 / mean(d0)
  λ   ← argmin_{λ ∈ grid}  mean_i∈S' e_i(λ)² / d0_i       # e = LOO dạng đóng trên tập con S' (1000 hàng)
  K   ← K_θ(U, U)
  return rm, θ, λ, s, K

CROSSFIT(X, y, cfg):  for k = 1..5:  b_k ← CatBoost(cfg) huấn luyện ngoài fold k (early stopping trên 15% bên trong)
                                     m[fold k] ← raw(b_k, X[fold k])

FIT(X, y, cfg)
  S ← SETUP(...)
  b ← CatBoost(cfg) trên toàn bộ hàng huấn luyện             # y hệt baseline
  m ← CROSSFIT(X, y, cfg);  z, d ← WORKING_RESPONSE(y, m);  d ← d / mean(d)
  A ← K + λ diag(d);  a ← A⁻¹ (z / s);  e ← a / diag(A⁻¹);  μ_LOO ← z/s − e
  γ ← clip( Σ (z/s) μ_LOO / d  /  Σ μ_LOO² / d , 0, 1 )      # cổng LOO
  c ← γ · s · a

PREDICT_MARGIN(x) = raw(b, x) + K_θ(rm(x), U) · c
```

WORKING_RESPONSE: hồi quy `(y − m, 1)`; phân loại `p = σ(m)`, `w = max(p(1−p), 1e−3)`, `((y − p)/w, 1/w)`.

### Độ phức tạp
* Thời gian: 5·(số cấu hình) lần fit CatBoost cho phần dư chéo + 1 fit đầy đủ; ML-II $O(\text{iter}\cdot m^2 dR + m^3)$;
  mỗi cấu hình một Cholesky $O(n^3)$, $n\le 5000$.
* Bộ nhớ: $O(n^2)$ cho $K$ (≈ 200 MB với n = 5000).
* Dự đoán: $O(n\,d\,R)$ mỗi điểm.

### Ablation có sẵn
`GRAFT_ZERO` (γ = 0, phải trùng CatBoost), `GRAFT_NOGATE` (γ = 1), `GRAFT_INSAMPLE` (phần dư trong mẫu),
`GRAFT_SURE` (cổng SURE).

## 2. OQB — Optimal-Quantisation Borders

Mã: `benchmark/plugins/oqb_plugin.py`.

```
SETUP(X, y):  b0 ← CatBoost(CATBOOST_GRID[0]) trên split bên trong
  for mỗi cột j có > 255 giá trị khác nhau:
     u ← hạng của 2000 hàng;  g ← (raw(b0, x với u_j+δ) − raw(b0, x với u_j−δ)) / 2δ      (δ = 0.02)
     m(bin) ← trung bình g² theo 40 ô đều của u;   λ ← (1−η)·m^{1/3}/mean + η     (η = 0.2)
     ngưỡng_j ← Q_j( Λ⁻¹((k − ½)/254) ), k = 1..254       (Q_j = phân vị thực nghiệm)
  ghi file "j<TAB>ngưỡng"
FIT(cfg):  CatBoost(cfg, input_borders = file)
```
Đối chứng: `OQB_UNIFORM` (cùng đường ống, λ đều).

## 3. SCD — Stein-Copula Directions

Mã: `benchmark/plugins/scd_plugin.py`.

```
SETUP(X, y):  Z ← Φ⁻¹(clip(hạng(X), 1e−4, 1−1e−4));  W ← (Z − mean) Σ^{−1/2}
  t ← chuẩn hoá(y)  (phân loại: 2y − 1)
  m1 ← mean(t W);   M2 ← mean(t W Wᵀ) − mean(t) I
  V ← [m1/‖m1‖, 2 véc-tơ riêng của M2 có |trị riêng| lớn nhất]
FIT(cfg):  CatBoost(cfg) trên [X, W V]
```
