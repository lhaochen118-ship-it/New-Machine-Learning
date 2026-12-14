# Đặc tả thuật toán — vòng 2

Mã nằm trong module riêng `qsa/`, không sửa `csak/`. Cả bốn hướng đều đã FAIL Wave 0 (xem
`docs/qsa_research_report.md`), nên đặc tả này mô tả thứ đã được kiểm thử, **không** phải một
thuật toán được khuyến nghị dùng thay baseline.

## D4 — QSPairScreen (hướng tốt nhất trong bốn, vẫn FAIL Wave 0)

**Tên đầy đủ:** Quantile‑Sobolev ANOVA bậc ≤ 2 với sàng lọc cặp theo KKT.
**Lớp:** `qsa.pairs.QSPairScreenRegressor`, `qsa.pairs.QSPairScreenClassifier` (API scikit‑learn).

Tham số (giá trị mặc định là cấu hình đã khoá trước Wave 0 của D4):

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `M` | 16 | số nút cầu phương cho hiệu ứng chính |
| `components` | stump, hinge, linear | ba mức độ trơn (Sobolev bậc 1, bậc 2, tuyến tính) |
| `pair_M` | 3 | số nút cho cơ sở rút gọn trong tích tensor (7 hàm/biến → 49 cột/cặp) |
| `max_pairs` | 20 | số cặp giữ lại sau sàng lọc |
| `alpha` | 0.9 | tỉ lệ chuẩn nhóm trong elastic net nhóm |
| `n_lambdas`, `lambda_ratio` | 15, 1e‑3 | lưới λ log, từ λ_max xuống λ_max·1e‑3 |
| `cv` | 5 | số fold chọn λ theo tổn thất chính |

```
Input: X (n×d), y; task ∈ {reg, clf}
1  bỏ cột hằng; U ← copula thực nghiệm (mid-rank, nội suy tuyến tính) của từng cột
2  Φ ← [Φ_c(U_j)] với mọi biến j, thành phần c        # p = d(2M+1) cột, nhóm (j,c)
3  (kind, Y) ← reg: chuẩn hoá y, tổn thất bình phương
               clf 2 lớp: logistic;  K>2 lớp: multinomial (one-hot)
4  (b1, B1) ← CVPATH(Φ, Y, nhóm chính)                 # = D1
5  G ← ∂L/∂Z tại Z = 1·b1ᵀ + Φ B1
6  với mọi cặp j<k:
       P_jk ← tích tensor của cơ sở rút gọn (M=3) của u_j và u_k, trừ trung bình,
               nhân thang để RMS cột bằng RMS cột của Φ
       score_jk ← ‖P_jkᵀ G‖_F / √49                     # mức vi phạm KKT (Mệnh đề Q3)
7  S ← 20 cặp có score cao nhất
8  D ← [Φ, P_jk với (j,k) ∈ S];  nhóm mới: mỗi cặp một nhóm
9  (b, B, λ) ← CVPATH(D, Y, mọi nhóm)
10 trả về mô hình; dự đoán: điểm số = b + D(x) B, rồi đảo chuẩn hoá / sigmoid / softmax

CVPATH(D, Y, nhóm):
   λ_max ← max_g ‖D_gᵀ ∂L(b0)‖ / (α√p_g);  λ_1..λ_15 log từ λ_max đến 1e-3 λ_max
   với mỗi fold (phân tầng nếu phân loại): FISTA khởi động ấm dọc λ, ghi tổn thất validation
   chọn λ* có tổn thất CV trung bình nhỏ nhất; khớp lại trên toàn bộ dữ liệu dọc λ_1..λ*
FISTA(D, Y, λ):  min L(b + D B) + λ[α Σ_g √p_g ‖B_g‖ + (1-α)/2 ‖B‖²]
   bước 1/L, L = κ σ_max([1 D])²/n + λ(1-α); prox = co khối; restart khi hàm mục tiêu tăng;
   dừng khi thay đổi tương đối < 1e-6 hoặc 500 bước
```

Đầu ra để diễn giải: `group_norms_` (độ lớn từng nhóm biến×độ trơn và từng cặp), `active_pairs_`,
`pair_scores_`, `cv_error_`.

## D1 — QSGroupAdditive
Các bước 1–4 ở trên rồi dừng (không có tương tác). `qsa.models.QSGroupAdditive{Regressor,Classifier}`.
Có `component_summary()` cho biết biến nào được chọn và ở độ trơn nào.

## D2 — LaplaceCSAKClassifier
Nhân CSAK (vòng 1) + likelihood Bernoulli, xấp xỉ Laplace (Rasmussen & Williams, thuật toán 3.1,
3.2, 5.1). Siêu tham số (trọng số từng biến×thành phần, phương sai tín hiệu) tối đa evidence
Laplace bằng L‑BFGS‑B với gradient giải tích (đã kiểm tra sai phân hữu hạn). Bậc ANOVA chọn trong
{1, 2, đủ} theo evidence. Đa lớp: one‑vs‑rest rồi chuẩn hoá. Dự đoán dùng xác suất có điều chỉnh
phương sai $\sigma(\mu/\sqrt{1+\pi v/8})$. `qsa.laplace.LaplaceCSAKClassifier`.

## D3 — QSRandomPairs
Đặc trưng hiệu ứng chính như D1 (chia √3) + 1000 đặc trưng tương tác ngẫu nhiên (Mệnh đề Q5),
một phạt L2 chung chọn bằng RidgeCV / LogisticRegressionCV. `qsa.models.QSRandomPairs*`.

## Tái lập
```
pip install -r requirements.txt
python -m pytest -q tests                       # 40 test (20 của CSAK, 20 của qsa)
cd experiments
PYTHONPATH=.. python qsa_run.py --methods D1-QSGroupAdditive,D2-LaplaceCSAK,D3-QSRandomPairs,D4-QSPairScreen \
    --out ../results/round2/wave0.jsonl --jobs 4
python qsa_gates_wave0.py                       # in bảng gate, ghi results/round2/wave0_gates.csv
```
Mỗi job ghi một dòng JSONL (dataset, seed, phương pháp, chỉ số, thời gian, bộ nhớ); chạy lại sẽ bỏ
qua job đã xong. Biến môi trường giới hạn mỗi job 1 luồng để thời gian so sánh được.
