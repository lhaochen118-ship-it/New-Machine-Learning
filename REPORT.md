# Báo cáo nghiên cứu: CSAK – Centered‑Stump ANOVA Kernel machine

*Phiên bản 0.1 – nguyên mẫu nghiên cứu, 2026‑12‑14.*

> **Tóm tắt.** Chúng tôi đề xuất CSAK, một phương pháp học có giám sát cho dữ liệu bảng cỡ nhỏ
> và vừa. Ý tưởng cốt lõi là một đồng nhất thức đơn giản: nếu đặt đặc trưng vào **không gian
> copula** (thứ hạng chuẩn hoá về $[0,1]$) và lấy **cây quyết định một nhát cắt (stump) được
> trừ trung bình**, với ngưỡng cắt phân bố đều theo *phân vị*, thì hiệp phương sai của họ stump vô
> hạn đó **đúng bằng** nhân Sobolev bậc 1 có trung bình 0 (Wahba). Thay stump bằng *hàm bản lề đã
> khử xu hướng* thì được đúng nhân Sobolev bậc 2. Nhân tích ANOVA của các nhân này là hiệp phương
> sai của một **ensemble vô hạn các "cây tương tác" đã trừ trung bình**, được giải chính xác bằng
> hồi quy ridge / quá trình Gauss. Hệ quả là: (i) mô hình bất biến với mọi biến đổi đơn điệu của
> đặc trưng như cây, nhưng tối ưu toàn cục và có nghiệm đóng như phương pháp nhân; (ii) độ trơn
> được học **riêng cho từng đặc trưng** (bậc thang như cây, hay trơn như spline) bằng evidence;
> (iii) hàm dự đoán có **phân rã Hoeffding/ANOVA chính xác** và mọi chỉ số Sobol toàn phần tính
> được ở dạng đóng trong $O(n^2d)$; (iv) độ nhạy với outlier ở đặc trưng bị chặn bởi $O(m/n)$.
>
> Smoke test (5 seed, CPU) cho thấy CSAK tốt nhất trên bài hồi quy tổng hợp "độ trơn hỗn hợp"
> mà nó được thiết kế để giải, ngang GP‑RBF và tốt hơn rõ rệt XGBoost/LightGBM/RF trên
> Friedman‑1, nằm giữa nhóm trên `diabetes`, nhưng **kém hơn SVM và cây trên các bài phân loại**
> (`wine`, `breast_cancer`) và chậm hơn baseline. Về tính mới: các thành phần riêng lẻ đều có
> tiền lệ (stump kernel của Lin & Li 2008, SS‑ANOVA của Wahba, nhân ANOVA với chỉ số Sobol đóng
> của Durrande và cộng sự 2013); đóng góp của chúng tôi là cách hợp nhất chúng qua đồng nhất thức
> "stump đã trừ trung bình theo phân vị = nhân Sobolev trung bình 0", cơ chế học độ trơn theo từng
> đặc trưng và các kết quả ổn định/tổng quát hoá đi kèm. Đây **không** phải một mô hình học máy
> mới về nguyên lý; chi tiết ở mục 13.

---

## Mục lục
1. Bài toán được chọn
2. Động lực
3. Tổng quan các phương pháp liên quan và đối chiếu prior art
4. Hạn chế của các phương pháp hiện tại
5. Quá trình chọn ý tưởng (các ứng viên đã loại)
6. Cơ chế toán học cốt lõi
7. Suy dẫn và thuật toán
8. Định lý và chứng minh
9. Phân tích độ phức tạp
10. Thiết kế thực nghiệm
11. Kết quả smoke test
12. Phân tích và đánh giá
13. Hạn chế, phản ví dụ và kết luận nghiên cứu
14. Hướng phát triển

Ký hiệu trạng thái của mỗi kết quả: **[Đã chứng minh]**, **[Đã kiểm chứng số]** (kiểm tra bằng
số, chưa có chứng minh đầy đủ), **[Giả thuyết]**, **[Trực giác]**.

---

## 1. Bài toán được chọn

Học có giám sát (hồi quy và phân loại) trên **dữ liệu bảng cỡ nhỏ và vừa** ($n\lesssim 2000$,
$d\lesssim 60$) có ba đặc điểm thường gặp trong thực tế:

* **Biên phân phối không đồng nhất:** đặc trưng lệch, đuôi nặng, rời rạc, có outlier.
* **Độ trơn hỗn hợp:** hàm mục tiêu nhảy bậc theo một số đặc trưng (ngưỡng, chính sách, mã) và
  trơn theo các đặc trưng khác.
* **Cần cấu trúc diễn giải được:** đặc trưng nào quan trọng, tương tác nào tồn tại, với một
  "ngân sách phương sai" chính xác thay vì độ quan trọng heuristic.

## 2. Động lực

Hai họ phương pháp mạnh nhất trên dữ liệu bảng có ưu điểm bù trừ nhau:

| Tính chất | Cây / boosting (RF, XGBoost, LightGBM, CatBoost) | Nhân (SVM, KRR, GP) |
|---|---|---|
| Bất biến với biến đổi đơn điệu của đặc trưng | Có (chỉ dùng thứ tự) | Không (phụ thuộc thang đo) |
| Bền với outlier ở đặc trưng | Có | Không |
| Mô hình bước nhảy | Tốt | Kém (nhân trơn) |
| Mô hình hàm trơn với ít dữ liệu | Kém (hằng từng khúc, tham lam) | Tốt |
| Tối ưu | Tham lam, không lồi | Lồi / nghiệm đóng |
| Diễn giải toàn cục chính xác | Không (MDI thiên lệch, SHAP xấp xỉ) | Chỉ với nhân có cấu trúc |

Câu hỏi nghiên cứu: **có một nguyên lý toán học nào cho phép một mô hình nhân thừa hưởng chính
xác các tính chất "kiểu cây" (bất biến thứ hạng, bước nhảy, chọn đặc trưng) mà vẫn giữ nghiệm đóng,
độ trơn khi cần và phân rã phương sai chính xác không?**

## 3. Tổng quan và đối chiếu prior art

Chúng tôi đã tra cứu các hướng gần nhất (nguồn ở cuối mục). Bảng dưới đây ghi rõ cái gì đã có.

| Công trình | Cơ chế | Quan hệ với CSAK |
|---|---|---|
| Lin & Li, *Support Vector Machinery for Infinite Ensemble Learning*, JMLR 2008 | Nhân "stump" $K=\Delta-\|x-x'\|_1$: tích phân vô hạn stump với ngưỡng đều trên khoảng giá trị **thô**; nhân "perceptron", nhân "cây" (≈ Laplace‑RBF) | Tiền lệ trực tiếp của ý tưởng "nhân = ensemble vô hạn stump". Họ **không** trừ trung bình stump, **không** đặt ngưỡng theo phân vị, **không** có cấu trúc ANOVA/Hoeffding, không học độ trơn. |
| Wahba (1990), Gu (2013): smoothing‑spline ANOVA | Nhân Sobolev trung bình 0 $k_1k_1+k_2(|u-v|)$, $k_2k_2-k_4(|u-v|)$; tích tensor cho tương tác | CSAK dùng đúng các nhân này; điểm mới là diễn giải chúng thành stump/bản lề theo phân vị và đặt chúng trong không gian copula. |
| Durrande, Ginsbourger, Roustant, Carraro, *ANOVA kernels and RKHS of zero mean functions…*, JMVA 2013 | Nhân $\prod(1+k_0)$ với $k_0$ trung bình 0; chỉ số Sobol dạng đóng cho GP | Định lý 1 của chúng tôi là phiên bản của kết quả này; chúng tôi chỉ thêm công thức tổng $O(n^2d)$ cho mọi chỉ số toàn phần và bản bậc ≤2, và việc đo theo tích các biên **thực nghiệm** nhờ copula. |
| Kamari, Huet, Taupin – RKHSMetaMod (2019); Da Veiga (2021); Sarazin và cộng sự (2022) "What is hidden behind the Sobolev kernels involved in the HSIC‑ANOVA decomposition?" | Phân rã Hoeffding qua RKHS, HSIC‑ANOVA với nhân Sobolev | Cùng họ nhân Sobolev trong phân tích độ nhạy. Chúng tôi **không đọc được toàn văn** bài Sarazin 2022 (trang bị chặn), nên không loại trừ khả năng bài đó đã nêu biểu diễn ánh xạ đặc trưng giống Bổ đề 1–2. |
| Breiman (2000), Scornet, *Random forests and kernel methods* (2016); Davies & Ghahramani (2014); "An RKHS perspective on tree ensembles" (2025) | Nhân sinh bởi phân hoạch ngẫu nhiên của cây | Cùng tinh thần "cây ↔ nhân" nhưng nhân dựa trên ô (cell) của cây, không trừ trung bình, không có phân rã Hoeffding. |
| Multiple Binary Kernel Learning (random stumps, 2013) | Học trọng số trên hàng chục nghìn stump ngẫu nhiên (ngưỡng đều theo khoảng giá trị) | Hữu hạn, không trừ trung bình, không phân vị, không tương tác. |
| Biến đổi thứ hạng / QuantileTransformer / "RankGauss" | Tiền xử lý phổ biến | Chúng tôi dùng nó, nhưng có lý do toán học (Định lý 1, Mệnh đề 3–4). |
| GP với ARD và tối đa hoá marginal likelihood (Rasmussen & Williams 2006); MKL (Bach 2004) | Học siêu tham số nhân | CSAK dùng chính cơ chế này để học trộn stump/tuyến tính/bản lề cho từng đặc trưng. |
| Recursive Feature Machines (Radhakrishnan và cộng sự, Science 2024) | Học metric bằng EGOP | Một ứng viên chúng tôi loại vì đã có. |

**Kết luận đối chiếu:** chúng tôi **không** tìm thấy công trình nào phát biểu và khai thác cụ thể
(a) đồng nhất thức stump/bản lề trừ trung bình với ngưỡng đều theo phân vị = nhân Sobolev trung
bình 0, (b) dùng nó làm từ điển học trong không gian copula với trộn độ trơn học riêng theo từng
đặc trưng, (c) kèm các kết quả ổn định outlier và tổng quát hoá qua DKW. Nhưng việc không tìm thấy
không chứng minh tính mới; các mảnh ghép đều quen thuộc với cộng đồng SS‑ANOVA/phân tích độ nhạy.

Nguồn đã tra: [Lin & Li 2008](https://jmlr.org/papers/v9/lin08a.html) ·
[Durrande et al. 2013](https://arxiv.org/pdf/1106.3571) ·
[Kernel‑based ANOVA decomposition and Shapley effects](https://arxiv.org/pdf/2101.05487) ·
[RKHSMetaMod](https://arxiv.org/pdf/1905.13695) ·
[Sarazin et al. 2022 (HAL)](https://hal-cea.archives-ouvertes.fr/cea-03701074) ·
[Scornet, Random forests and kernel methods](https://arxiv.org/abs/1502.03836) ·
[An RKHS Perspective on Tree Ensembles](https://arxiv.org/html/2512.00397v1) ·
[Random Binary Mappings / MBKL](https://arxiv.org/html/1307.5161v2).

## 4. Hạn chế của các phương pháp hiện tại (ở cấp nguyên lý)

1. **Cây/boosting:** hàm dự đoán hằng từng khúc; với hàm mục tiêu Lipschitz/trơn, sai số xấp xỉ
   của phân hoạch $k$ lá giảm chậm, nên cần nhiều dữ liệu; tối ưu tham lam (nhát cắt cục bộ), độ
   quan trọng đặc trưng (MDI) thiên lệch về đặc trưng nhiều giá trị.
2. **Nhân trơn (RBF):** phụ thuộc thang đo; chuẩn hoá bằng trung bình/độ lệch chuẩn không bền với
   outlier (Mệnh đề 5); một độ trơn duy nhất cho mọi đặc trưng; mô hình bước nhảy kém.
3. **SS‑ANOVA cổ điển:** dùng thang đo gốc hoặc min‑max, độ trơn cố định (thường spline bậc 3),
   không dùng thứ hạng.

## 5. Quá trình chọn ý tưởng (các ứng viên đã loại)

| Ứng viên | Lý do loại hoặc giữ |
|---|---|
| Bộ phân loại dựa trên hàm Christoffel (mô‑men) | Đã có (Lasserre & Pauwels); ma trận mô‑men tăng tổ hợp theo bậc. Loại. |
| Hồi quy nhiệt đới (max‑plus) | Đã có; tối ưu không lồi, không có lợi thế rõ. Loại. |
| Học metric bằng EGOP | Đã có (RFM 2024). Loại. |
| Boosting hình học Fisher–Rao trên mặt cầu xác suất | Đẹp nhưng không thấy lợi thế thực nghiệm khả dĩ. Loại sớm. |
| Phạt phương sai Sobol của thành phần tương tác (thay chuẩn RKHS) | Phạt không tương thích chuẩn RKHS nên mất định lý biểu diễn và nghiệm đóng. Loại. |
| **Mật độ ngưỡng học được** (học phân bố ngưỡng stump theo bin phân vị) | Có cơ sở toán học (Mệnh đề 2), đã cài đặt; thực nghiệm cho thấy evidence quá khớp với $dB$ siêu tham số. Giữ làm ablation, ghi nhận kết quả âm. |
| Stump trừ trung bình theo phân vị (bậc 0) | Giữ: Bổ đề 1. Một mình nó quá thô cho hàm trơn (thực nghiệm sớm: RMSE Friedman‑1 0.83 so với 0.34 của GP‑RBF). |
| **Trộn stump + tuyến tính + bản lề, học theo từng đặc trưng** | **Chọn.** Bổ đề 2 cho bản lề cùng cấu trúc; RMSE Friedman‑1 giảm xuống 0.41. |

## 6. Cơ chế toán học cốt lõi

### 6.1 Không gian copula
Với mẫu huấn luyện $\{x_i\}_{i=1}^n\subset\mathbb R^d$, đặt
$\hat u_{ij}=(\mathrm{midrank}(x_{ij})-\tfrac12)/n$. Mỗi cột $\hat u_{\cdot j}$ (khi không có giá trị
trùng) **chính xác** là lưới đều $\{\tfrac1{2n},\tfrac3{2n},\dots\}$, tức phân phối thực nghiệm của
nó là phân phối đều rời rạc. Điểm mới được ánh xạ bằng nội suy tuyến tính của ECDF (hoặc quy tắc
mid‑rank, chế độ `step`). Ký hiệu $\Phi$ là ánh xạ copula tổng thể ($u_j=F_j(x_j)$) và $\hat\Phi$
là bản thực nghiệm.

### 6.2 Stump đã trừ trung bình theo phân vị
$$\phi_s(u)=\mathbb 1[u>s]-(1-s),\qquad s\in[0,1].$$
$\phi_s$ là stump tại phân vị $s$, trừ đi trung bình của nó dưới $U[0,1]$.

### 6.3 Bản lề đã khử xu hướng
$$\psi_s(u)=(u-s)_+-(1-s)\,u+\tfrac{s(1-s)}2 .$$
Đây là hàm ReLU/bản lề (cơ sở của MARS) tại nút $s$, trừ đi đường cát tuyến nối hai đầu và trừ
trung bình, nên $\int_0^1\psi_s=0$ và $\psi_s(0)=\psi_s(1)$.

### 6.4 Nhân theo từng đặc trưng và nhân ANOVA
$$a_j(u,v)=w_{j,\mathrm{st}}\,6R(u,v)+w_{j,\mathrm{lin}}\,12k_1(u)k_1(v)+w_{j,\mathrm{hg}}\,360H(u,v),$$
với $R(u,v)=\mathbb E_s[\phi_s(u)\phi_s(v)]$, $H(u,v)=\mathbb E_s[\psi_s(u)\psi_s(v)]$,
$s\sim U[0,1]$ (các hằng số 6, 12, 360 chỉ để đường chéo trung bình bằng 1). Nhân của mô hình:
$$K(u,u')=\sum_{S\in\mathcal S}\ \prod_{j\in S}a_j(u_j,u'_j),\qquad
\mathcal S=\{S:|S|\le q\}\ (q\in\{1,2,d\}),$$
với $q=d$ là tích đầy đủ $\prod_j(1+a_j)$.

### 6.5 Mô hình xác suất
$f\sim\mathcal{GP}(0,s\,K)$, $y=f(\hat\Phi(x))+\varepsilon$, $\varepsilon\sim\mathcal N(0,\sigma^2)$.
Siêu tham số $\{w_{j,c}\},s,\sigma^2$ được học bằng cực đại log marginal likelihood (evidence) với
gradient giải tích (L‑BFGS‑B). Dự đoán là trung bình hậu nghiệm
$\hat f(u)=\sum_i c_iK(\hat u_i,u)$, $c=s\,(sK+\sigma^2I)^{-1}y$.

Phân loại: GP đa đầu ra trên one‑hot đã trừ trung bình (bộ phân loại bình phương tối thiểu),
xác suất $=\mathrm{softmax}(T\cdot\text{score})$ với nhiệt độ $T$ khớp trên **dự đoán leave‑one‑out
chính xác** của GP (không cần dữ liệu kiểm định riêng).

## 7. Suy dẫn và thuật toán

**Vấn đề toán học cần giải.** Tìm một họ hàm cơ sở (từ điển) sao cho: (a) chỉ phụ thuộc thứ tự
của đặc trưng; (b) chứa bước nhảy tại bất kỳ ngưỡng nào và cả các hàm trơn; (c) tổ hợp tuyến tính
vô hạn của chúng có thể giải chính xác; (d) các thành phần của tổ hợp trực giao theo một độ đo xác
suất có ý nghĩa, để phân rã phương sai là chính xác.

**Vì sao phương pháp hiện tại chưa làm được.** Cây đáp ứng (a)(b) nhưng tối ưu tham lam và không
trực giao (d). Stump kernel của Lin & Li đáp ứng (b)(c) nhưng ngưỡng đều theo **giá trị thô** (mất
(a)), stump không trừ trung bình nên các thành phần không trực giao (mất (d)), và không có hàm trơn.

**Bước 1 – độ đo ngưỡng.** Cây chỉ dùng thứ tự, nên một ensemble "vô tư" nên đặt ngưỡng đều theo
**phân vị** chứ không theo giá trị. Trong không gian copula, đó là $s\sim U[0,1]$.

**Bước 2 – trừ trung bình.** Trực giao Hoeffding đòi hỏi $\int f_S\,du_j=0$ với mọi $j\in S$.
Chỉ cần mỗi hàm cơ sở một chiều có trung bình 0 dưới $U[0,1]$, nên ta thay $\mathbb 1[u>s]$ bằng
$\phi_s$. Tính tích phân (docs/derivations.md §1) cho Bổ đề 1: hiệp phương sai của họ stump này là
nhân Sobolev bậc 1 trung bình 0.

**Bước 3 – độ trơn.** Lặp lại với bản lề (tích phân của stump). Để giữ trung bình 0 và có một
không gian Hilbert sạch, ta khử phần tuyến tính bằng cát tuyến; công thức Taylor với phần dư tích
phân dẫn đến Bổ đề 2: ta được đúng nhân Sobolev bậc 2 trung bình 0. Phần tuyến tính bị khử được
thêm lại thành một thành phần riêng $12k_1k_1$.

**Bước 4 – tương tác.** Tích tensor của ánh xạ đặc trưng cho các "cây tương tác"
$\prod_{j\in S}\phi_{s_j}(u_j)$ (mỗi đặc trưng dùng tối đa một lần, giống một cây "oblivious").
Tổng trên mọi tập con là $\prod_j(1+a_j)$ (Mệnh đề 1).

**Bước 5 – học.** Ridge trên từ điển vô hạn ⇔ trung bình hậu nghiệm GP với nhân $K$. Trọng số
$w_{j,c}$ quyết định đặc trưng $j$ "giống cây" (stump) hay "giống spline" (bản lề) hay tuyến tính,
và được chọn bằng evidence – tương tự MKL nhưng ở mức từng đặc trưng.

**Điều kiện để cơ chế hoạt động.** Biên phân phối liên tục (hoặc ít giá trị trùng) để copula gần
đều; cấu trúc hàm mục tiêu gần trục toạ độ (cộng tính + tương tác bậc thấp); $n$ đủ nhỏ để
$O(n^3)$ khả thi; số siêu tham số $3d$ không quá lớn so với $n$.

### Mã giả
```
Input: X (n×d), y; components C ⊆ {stump, linear, hinge}; order q
1. Bỏ đặc trưng hằng. U ← copula(X)                      # mid-rank/n
2. Khởi tạo w_{j,c} = 1/(|C| d), s = Var(y), σ² = 0.1 Var(y)
3. Lặp L-BFGS-B trên log(w, s, σ²):
     K ← Σ_{|S|≤q} Π_{j∈S} a_j      (tích đầy đủ, hoặc đa thức đối xứng sơ cấp cho q≤2)
     C ← sK + σ²I; Cholesky; NLML và gradient (docs/derivations.md §4)
   Dừng khi gradient chiếu < tol hoặc max_iter.
4. c ← s C⁻¹ y; lưu U, c.
5. Dự đoán: u ← copula(x_new); ŷ = K(u, U) c.
6. (Tuỳ chọn) Sobol: G_j = ∫ a_j(U_j, t) a_j(U_j, t)ᵀ dt; Định lý 1.
```
Khởi tạo: tổng trọng số mỗi đặc trưng $1/d$ để $K$ không bị trội bởi tương tác bậc cao lúc đầu.
Tiêu chí dừng: L‑BFGS‑B (`max_iter=150` trong thí nghiệm).

## 8. Định lý và chứng minh

Trong toàn mục, $\mu=U[0,1]^d$ trên không gian copula.

### Bổ đề 1 (stump phân vị = Sobolev bậc 1) [Đã chứng minh + kiểm chứng số]
Với mọi $u,v\in[0,1]$:
$$\int_0^1\phi_s(u)\phi_s(v)\,ds=k_1(u)k_1(v)+k_2(|u-v|)=:R(u,v).$$
RKHS của $R$ là $\mathcal H_1=\{f\in H^1[0,1]:\int f=0\}$ với chuẩn $\|f'\|_{L^2}$.

*Chứng minh.* Giả sử $u\le v$. Khai triển tích và tích phân từng hạng (docs/derivations.md §1) được
$\tfrac{u^2}2+\tfrac{v^2}2-v+\tfrac13$; khai triển $k_1(u)k_1(v)+k_2(v-u)$ cho cùng đa thức. Với
RKHS: mọi $f=\int w(s)\phi_s\,ds$, $w\in L^2$, thoả $f'=w$ (theo nghĩa yếu) và $\int f=0$; ngược lại
mọi $f\in\mathcal H_1$ có $f=\int f'(s)\phi_s\,ds$ (vì $\int_0^u f'=f(u)-f(0)$ và hằng số được xác
định bởi $\int f=0$). Ánh xạ $w\mapsto\int w\phi_s$ là song ánh đẳng cự $L^2\to\mathcal H_1$, nên theo
định lý ánh xạ đặc trưng (Aronszajn/Saitoh) $R$ là nhân tái sinh của $\mathcal H_1$. ∎

*Trực giác.* Hàm trong RKHS là "tổ hợp liên tục của stump", với chuẩn = năng lượng $L^2$ của trọng
số stump. Một bước nhảy thật là một stump đơn lẻ, có chuẩn vô hạn trong giới hạn, nhưng được xấp xỉ
bởi một đoạn dốc hẹp với chi phí $\propto 1/\text{độ rộng}$: mô hình có thể học bước nhảy sắc với
chi phí hữu hạn.

### Bổ đề 2 (bản lề khử xu hướng = Sobolev bậc 2) [Đã chứng minh + kiểm chứng số]
$$\int_0^1\psi_s(u)\psi_s(v)\,ds=k_2(u)k_2(v)-k_4(|u-v|),$$
và đây là nhân tái sinh của $\mathcal H_2=\{f\in H^2:\int f=0,\ f(0)=f(1)\}$ với chuẩn
$\|f''\|_{L^2}$.

*Chứng minh.* (docs/derivations.md §2.) Với $f\in\mathcal H_2$, Taylor:
$f(u)=f(0)+f'(0)u+\int_0^1(u-s)_+f''(s)ds$. Ràng buộc $f(1)=f(0)$ cho
$f'(0)=-\int(1-s)f''$, ràng buộc $\int f=0$ cho $f(0)=-\tfrac12 f'(0)-\tfrac12\int(1-s)^2f''$. Thay vào:
$f=\int f''(s)\psi_s\,ds$. Ngược lại với $w\in L^2$, $g=\int w\psi_s$ thoả $g''=w$ và các ràng buộc (vì
mỗi $\psi_s$ thoả). Vậy $w\mapsto\int w\psi_s$ là song ánh đẳng cự $L^2\to\mathcal H_2$, và
$\int\psi_s(u)\psi_s(v)ds$ là nhân tái sinh của $\mathcal H_2$. Wahba (1990, §10.2) chỉ ra nhân tái
sinh của cùng không gian ($\int f'=f(1)-f(0)=0$) là $k_2(u)k_2(v)-k_4(|u-v|)$; nhân tái sinh là duy
nhất nên hai biểu thức bằng nhau. Đẳng thức cũng được kiểm chứng số tới $10^{-7}$ (test). ∎

### Mệnh đề 1 (ensemble vô hạn cây tương tác) [Đã chứng minh]
Với $a_j=\sum_c w_{j,c}\kappa_c$ ($\kappa_c\in\{6R,12k_1k_1,360H\}$, mỗi cái có ánh xạ đặc trưng
$\xi^c_s$ như trên), mọi $f\in\mathcal H_K$ có dạng
$$f(u)=\beta_\emptyset+\sum_{\emptyset\ne S\in\mathcal S}\ \sum_{c\in\mathcal C^S}
\int_{[0,1]^S}\beta_{S,c}(s)\prod_{j\in S}\xi^{c_j}_{s_j}(u_j)\,ds,$$
$$\|f\|_K^2=\beta_\emptyset^2+\sum_{S,c}\frac{\|\beta_{S,c}\|^2_{L^2}}{\prod_{j\in S}w_{j,c_j}\,\gamma_{c_j}}$$
($\gamma$ là hằng số chuẩn hoá 6, 12, 360). Do đó trung bình hậu nghiệm là nghiệm ridge trên một
từ điển vô hạn các tích stump/bản lề/tuyến tính đã trừ trung bình, mỗi tích dùng mỗi đặc trưng tối
đa một lần.

*Chứng minh.* Tổng các nhân ⇔ tổng trực tiếp RKHS (Aronszajn); tích các nhân ⇔ tích tensor các
ánh xạ đặc trưng; áp dụng Bổ đề 1–2 cho từng thừa số và định lý biểu diễn cho bài toán ridge. ∎

### Mệnh đề 2 (mật độ ngưỡng) [Đã chứng minh]
Với phân hoạch $0=e_0<\dots<e_B=1$, $R=\sum_b R_{[e_{b-1},e_b]}$ với
$R_{[a,c]}(u,v)=\int_a^c\phi_s(u)\phi_s(v)ds$ (công thức đóng trong docs/derivations.md §1), mỗi
$R_{[a,c]}$ nửa xác định dương và trung bình 0 theo từng biến. Do đó $\sum_b\rho_bR_{[e_{b-1},e_b]}$
với $\rho\ge0$ là hiệp phương sai của stump có mật độ ngưỡng hằng từng khúc $\rho$. *Hiển nhiên từ
tính cộng của tích phân.* ∎

### Định lý 1 (phân rã Hoeffding chính xác và mọi chỉ số Sobol toàn phần trong $O(n^2d)$) [Đã chứng minh + kiểm chứng Monte Carlo]
Giả sử $\int_0^1a_j(v,t)\,dt=0$ với mọi $v,j$. Cho $f(u)=\sum_ic_iK(\hat u_i,u)$. Đặt
$G_j\in\mathbb R^{n\times n}$, $(G_j)_{il}=\int_0^1a_j(\hat u_{ij},t)a_j(\hat u_{lj},t)dt$. Khi đó dưới
$\mu=U[0,1]^d$:

1. $f_\emptyset=\sum_ic_i$ và với $S\in\mathcal S$, $S\neq\emptyset$:
   $f_S(u)=\sum_ic_i\prod_{j\in S}a_j(\hat u_{ij},u_j)$ là thành phần Hoeffding (ANOVA hàm) của $f$;
   $f_S\equiv0$ với $S\notin\mathcal S$.
2. $\mathrm{Var}(f_S)=c^\top\big(\bigodot_{j\in S}G_j\big)c$ ($\odot$: tích Hadamard).
3. Tổng phương sai và phương sai hiệu ứng toàn phần của đặc trưng $j$:
   * tích đầy đủ: $V=c^\top\big(\bigodot_l(\mathbf 1+G_l)-\mathbf 1\big)c$,
     $V_{T_j}=c^\top\big(G_j\odot\bigodot_{l\ne j}(\mathbf 1+G_l)\big)c$;
   * bậc ≤2: $V=c^\top(e_1+e_2)c$, $V_{T_j}=c^\top\big(G_j\odot(\mathbf 1+e_1-G_j)\big)c$, với
     $e_1=\sum_lG_l$, $e_2=\tfrac12(e_1\odot e_1-\sum_lG_l\odot G_l)$;
   * bậc 1: $V_{T_j}=V_{S_j}=c^\top G_jc$.

   Chỉ số Sobol toàn phần $T_j=V_{T_j}/V$ và bậc nhất $S_j=c^\top G_jc/V$. Với $G_j$ cho trước, mọi
   $T_j$ tính trong $O(n^2d)$ (dùng $P=\bigodot_l(\mathbf 1+G_l)$ và $P\oslash(\mathbf 1+G_j)$, hoặc
   tích tiền tố/hậu tố khi có phần tử 0).

*Chứng minh.* (1) Khai triển $K$ thành tổng theo $S\in\mathcal S$ cho $f=\sum_Sf_S$ với $f_S$ như
trên. Với $k\in S$, $\int f_S\,du_k=\sum_ic_i\big(\int a_k(\hat u_{ik},t)dt\big)\prod_{j\in S\setminus k}
(\cdot)=0$. Một phân rã $f=\sum_Sf_S$ trong đó mỗi $f_S$ chỉ phụ thuộc $u_S$ và có tích phân 0 theo
mỗi biến của nó là duy nhất (Hoeffding 1948; Sobol 1993; Efron–Stein), nên đây là phân rã Hoeffding.
(2) Các $f_S$ trực giao trong $L^2(\mu)$; theo Fubini với $\mu$ tích,
$\mathbb E[f_S^2]=\sum_{i,l}c_ic_l\prod_{j\in S}(G_j)_{il}$. (3) $V=\sum_{S\neq\emptyset}\mathrm{Var} f_S$,
$V_{T_j}=\sum_{S\ni j}\mathrm{Var} f_S$; đại số Hadamard: $\sum_{S\subseteq[d]}\bigodot_{j\in S}G_j=
\bigodot_j(\mathbf 1+G_j)$ và $\sum_{S\ni j}=G_j\odot\sum_{S'\subseteq[d]\setminus j}$; với bậc ≤2 dùng
đồng nhất thức Newton cho đa thức đối xứng sơ cấp. ∎

*Phạm vi.* Phân rã là của **hàm đã học** $f$, không phải của hàm thật, và theo **tích các biên**
($\mu$ trong không gian copula ≙ tích các biên thực nghiệm đã nội suy trong không gian gốc). Khi các
đặc trưng phụ thuộc mạnh, phân rã theo tích biên đánh giá $f$ ngoài giá đỡ dữ liệu (vấn đề cổ điển
của chỉ số Sobol, Hooker 2007). Phần đóng góp riêng của chúng tôi so với Durrande et al. (2013) chỉ
là công thức $O(n^2d)$ cho mọi $T_j$, bản bậc ≤2 và việc độ đo là tích biên thực nghiệm.

### Mệnh đề 3 (bất biến với biến đổi đơn điệu) [Đã chứng minh + test]
Cho $g_1,\dots,g_d$ tăng ngặt. Thay $x_{ij}$ bằng $g_j(x_{ij})$ ở cả dữ liệu huấn luyện và kiểm
tra. Khi đó: (a) $\hat U$, ma trận $K$, mọi siêu tham số, $c$ và mọi chỉ số Sobol không đổi;
(b) ở chế độ `step`, mọi dự đoán không đổi; ở chế độ `linear`, dự đoán chỉ đổi qua phép nội suy giữa
hai điểm huấn luyện kề nhau (sai khác $\le\Lambda/n$ trong $u$, xem dưới).

*Chứng minh.* Mid‑rank chỉ phụ thuộc thứ tự, và $g_j$ bảo toàn thứ tự; toàn bộ thuật toán sau bước
1 chỉ dùng $\hat U$. Ở chế độ `step`, $u$ của điểm mới cũng là mid‑rank so với dữ liệu huấn luyện. ∎

### Mệnh đề 4 (ổn định với outlier ở đặc trưng) [Đã chứng minh]
Gọi $B_j=2w_{j,\mathrm{st}}+3w_{j,\mathrm{lin}}+3w_{j,\mathrm{hg}}$,
$L_j=6w_{j,\mathrm{st}}+6w_{j,\mathrm{lin}}+18w_{j,\mathrm{hg}}$ và
$\Lambda=\sum_jL_j\prod_{k\ne j}(1+B_k)$. Thay **tuỳ ý** (kể cả giá trị cực lớn) $m$ hàng của $X$.
Với siêu tham số cố định, mọi cặp hàng $i,l$ không bị thay thoả
$$|K_{il}-K'_{il}|\le 2\Lambda\,m/n .$$

*Chứng minh.* Thay $m$ giá trị trong một cột làm mid‑rank của mỗi điểm khác thay đổi tối đa $m$,
nên $|\hat u_{ij}-\hat u'_{ij}|\le m/n$. Ta có $|R|\le\tfrac13$, $|12k_1k_1|\le3$, $|360H|\le3$
(vì $H(u,u)\le\tfrac1{120}$ và Cauchy–Schwarz), nên $|a_j|\le B_j$. Đạo hàm: $|\partial_vR|\le|k_1(u)|+
|k_2'(|u-v|)|\le1$, $|\partial_v12k_1k_1|\le6$, $|\partial_v360H|\le360(\tfrac1{24}+\tfrac{\sqrt3}{216})<18$,
nên $a_j$ là $L_j$‑Lipschitz theo mỗi biến. Bất đẳng thức "telescoping"
$|\prod x_j-\prod y_j|\le\sum_j|x_j-y_j|\prod_{k\ne j}\max(|x_k|,|y_k|)$ áp dụng cho cả hai đối số cho
kết quả (với bậc cắt cụt, đạo hàm theo $a_j$ có trị tuyệt đối không vượt $\prod_{k\ne j}(1+B_k)$ nên
cùng cận). ∎

### Mệnh đề 5 (đối chứng: RBF trên dữ liệu chuẩn hoá z‑score không có tính chất này) [Đã chứng minh]
Với chuẩn hoá $z=(x-\bar x)/\mathrm{sd}(x)$ và một hàng bị thay giá trị $M$ ở một đặc trưng, khi
$M\to\infty$, giá trị chuẩn hoá của mọi điểm sạch hội tụ về cùng một hằng số $-1/\sqrt{n-1}$; với
độ dài thang cố định, mọi khoảng cách theo đặc trưng đó giữa các điểm sạch → 0, nên thông tin của
đặc trưng bị xoá. Độ nhạy không bị chặn theo $M$. *Chứng minh:* $\bar x'=\bar x+(M-x)/n$,
$\mathrm{sd}'\sim|M|\sqrt{n-1}/n$, nên $z'_i=(x_i-\bar x')/\mathrm{sd}'\to-1/\sqrt{n-1}$. ∎

### Định lý 2 (cận tổng quát hoá với copula thực nghiệm) [Đã chứng minh, cận lỏng]
Giả sử các biên $F_j$ liên tục; siêu tham số cố định; hàm mất mát $\ell(y,t)$ $\rho$‑Lipschitz theo
$t$ và nằm trong $[0,c]$. Đặt $\kappa^2=\prod_j(1+B_j)\ge\sup_uK(u,u)$ và
$\varepsilon_n=\sqrt{\log(4d/\delta)/(2n)}+1/n$. Khi đó với xác suất $\ge1-\delta$, **đồng thời** với
mọi $f$ có $\|f\|_K\le B$:
$$\mathcal R(f\circ\hat\Phi)\le\hat{\mathcal R}(f\circ\hat\Phi)+\frac{2\rho B\kappa}{\sqrt n}
+c\sqrt{\frac{\log(2/\delta)}{2n}}+2\rho B\sqrt{2\Lambda\,\varepsilon_n}.$$

*Chứng minh.* (i) Lớp $\{f\circ\Phi:\|f\|\le B\}$ không phụ thuộc dữ liệu; cận Rademacher chuẩn cho
quả cầu RKHS (Bartlett & Mendelson 2002) cho ba số hạng đầu với xác suất $\ge1-\delta/2$.
(ii) Bất đẳng thức DKW–Massart và hợp trên $d$ cột cho
$\sup_x|\hat F_j(x)-F_j(x)|\le\sqrt{\log(4d/\delta)/(2n)}$ với xác suất $\ge1-\delta/2$; mid‑rank và
nội suy thêm tối đa $1/n$, nên $\|\hat\Phi(x)-\Phi(x)\|_\infty\le\varepsilon_n$ với mọi $x$.
(iii) Với $\|f\|\le B$: $|f(u)-f(u')|\le B\|K_u-K_{u'}\|_K=B\sqrt{K(u,u)-2K(u,u')+K(u',u')}\le
B\sqrt{2\Lambda\|u-u'\|_\infty}$ (Lipschitz của $K$ như Mệnh đề 4). (iv) Do đó
$|\mathcal R(f\circ\hat\Phi)-\mathcal R(f\circ\Phi)|$ và
$|\hat{\mathcal R}(f\circ\hat\Phi)-\hat{\mathcal R}(f\circ\Phi)|$ đều $\le\rho B\sqrt{2\Lambda\varepsilon_n}$;
ghép lại. ∎

*Giới hạn trung thực của Định lý 2.* (a) Số hạng copula có tốc độ $n^{-1/4}$, lỏng hơn $n^{-1/2}$.
(b) $\kappa$ và $\Lambda$ tăng theo cấp số nhân với $d$ khi trọng số không nhỏ, nên cận trống rỗng
với $d$ lớn. (c) Cận dành cho siêu tham số cố định; CSAK chọn siêu tham số bằng evidence trên cùng
dữ liệu, nên cần hợp trên một lưới hữu hạn (thêm $\log N$) để áp dụng chặt chẽ. Đây là bảo đảm
"học được", không phải lời giải thích cho hiệu năng thực nghiệm.

### Hội tụ của tối ưu [Không có bảo đảm toàn cục]
Log evidence không lồi theo siêu tham số. Ta chỉ có: L‑BFGS‑B hội tụ về điểm dừng dưới các điều
kiện chuẩn. Với siêu tham số cố định, bài toán theo $c$ là lồi chặt với nghiệm đóng duy nhất.

### Giả thuyết nghiên cứu (chưa chứng minh)
* **[Giả thuyết H1]** Trên lớp hàm "cộng tính + tương tác bậc thấp" với mỗi thành phần thuộc
  hoặc $\mathcal H_1$ hoặc $\mathcal H_2$ trong không gian copula, CSAK với evidence đạt tốc độ minimax
  thích nghi tương ứng với độ trơn của từng thành phần. Hợp lý theo lý thuyết SS‑ANOVA, chưa có
  chứng minh cho việc chọn bằng evidence.
* **[Trực giác]** Evidence ưu tiên thành phần stump khi hàm có bước nhảy (chuẩn $\mathcal H_2$ của
  đoạn dốc hẹp bùng nổ nhanh hơn chuẩn $\mathcal H_1$).

## 9. Phân tích độ phức tạp

| Bước | Thời gian | Bộ nhớ |
|---|---|---|
| Copula | $O(nd\log n)$ | $O(nd)$ |
| Một lần đánh giá evidence + gradient | $O(n^3+n^2dP)$ ($P\le3$ thành phần) | $O(n^2)$ (stream) hoặc $O(n^2dP)$ (cache) |
| Huấn luyện | $O(I(n^3+n^2dP))$, $I\le150$ | như trên |
| Dự đoán $m$ điểm | $O(mndP)$ | $O(mn)$ |
| Mọi chỉ số Sobol | $O(n^2dQ)$ với $Q=1024$ nút cầu phương (trộn thành phần) hoặc $O(n^2d)$ chính xác (chỉ stump) | $O(n^2)$ |

So với GBDT ($O(nd\log n)$ mỗi cây), CSAK đắt hơn nhiều khi $n$ lớn; với $n\gtrsim5000$ cần xấp
xỉ (Nyström, inducing points) – chưa cài đặt.

## 10. Thiết kế thực nghiệm

*Môi trường:* 4 lõi CPU, không GPU. OpenML và kho UCI **không truy cập được** từ môi trường chạy
(proxy chặn), PMLB chỉ trả về con trỏ Git LFS. Vì vậy chúng tôi dùng các dataset thật đi kèm
scikit‑learn và ba bài tổng hợp có đáp án đã biết. Đây là hạn chế lớn của smoke test.

| Dataset | Loại | $n$ | $d$ | Vì sao chọn |
|---|---|---|---|---|
| breast_cancer | phân loại 2 lớp | 569 | 30 | thật, nhiều đặc trưng tương quan |
| wine | phân loại 3 lớp | 178 | 13 | thật, rất ít dữ liệu |
| digits | phân loại 10 lớp | 1797 | 64 | thật, nhiều chiều, đặc trưng rời rạc |
| diabetes | hồi quy | 442 | 10 | thật, nhiễu cao |
| friedman1 | hồi quy | 500 | 10 (5 nhiễu) | trơn, có tương tác, biết chỉ số Sobol thật |
| mixed_smoothness | hồi quy | 600 | 8 (3 nhiễu) | **thiết kế để kiểm tra giả thuyết**: bước nhảy + trơn + tương tác, biên đuôi nặng |

*Giao thức:* chia train/test 70/30 (phân tầng với phân loại), seed 0–4, cùng phép chia cho mọi
phương pháp. Không phương pháp nào nhìn thấy tập test. Baseline được tinh chỉnh bằng lưới nhỏ
3‑fold CV cố định trước (SVM: $C\in\{0.1,1,10,100\}$, $\gamma\in\{0.1,1,10\}/d$ trên dữ liệu chuẩn
hoá; XGBoost: lr ∈ {0.03, 0.1} × depth ∈ {2,4,6}, 400 cây; LightGBM: lr ∈ {0.03, 0.1} × leaves ∈
{7,15,31}, 400 cây; RF: max_features ∈ {sqrt, 0.5, 1.0}, 500 cây). GP‑RBF là GP với nhân ARD‑RBF
trên dữ liệu z‑score, dùng **cùng mã tối ưu evidence** với CSAK, để tách ảnh hưởng của nhân/không
gian khỏi bộ máy GP. CSAK dùng cấu hình mặc định duy nhất cho mọi dataset (không tinh chỉnh).

*Chỉ số:* phân loại – accuracy, F1 macro, AUC (OvR macro), log loss; hồi quy – RMSE, MAE, R²;
thời gian huấn luyện/dự đoán; bộ nhớ Python cao nhất (tracemalloc; không đếm bộ nhớ C++ của
XGBoost/LightGBM).

*Ablation* (5 dataset): bỏ copula (min‑max), chỉ stump, chỉ phần trơn (tuyến tính + bản lề ≈
SS‑ANOVA spline trong không gian copula), bậc ≤2, cộng tính (bậc 1), mật độ ngưỡng 4 bin, và
GP‑RBF trên copula.

*Độ bền:* trên friedman1 và mixed_smoothness, (a) biến đổi đơn điệu mạnh mọi đặc trưng
$x\mapsto e^{8(x-\min)/(\max-\min)}$; (b) 5% ô đặc trưng nhân với hệ số ngẫu nhiên $\pm10^{1..3}$.

*Khôi phục chỉ số Sobol:* so với chỉ số toàn phần thật (ước lượng pick‑freeze Jansen với $2\cdot10^6$
mẫu trên hàm không nhiễu).

## 11. Kết quả smoke test

Trung bình ± độ lệch chuẩn qua 5 seed; ô in đậm là tốt nhất. Đây là **smoke test** (6 dataset,
5 seed), không phải benchmark; các chênh lệch nhỏ hơn khoảng một độ lệch chuẩn không có ý nghĩa.

### 11.1 Phân loại

| dataset | chỉ số | CSAK | GP‑RBF | SVM | XGBoost | LightGBM | RF |
|---|---|---|---|---|---|---|---|
| breast_cancer | accuracy | 0.959 ± 0.012 | 0.957 ± 0.017 | **0.967 ± 0.003** | 0.960 ± 0.011 | 0.964 ± 0.010 | 0.959 ± 0.009 |
| breast_cancer | AUC | 0.981 ± 0.008 | 0.983 ± 0.011 | **0.993 ± 0.005** | 0.989 ± 0.004 | 0.992 ± 0.003 | 0.983 ± 0.005 |
| breast_cancer | log loss | 0.175 ± 0.052 | 0.165 ± 0.075 | **0.108 ± 0.040** | 0.130 ± 0.032 | 0.211 ± 0.055 | 0.269 ± 0.086 |
| wine | accuracy | 0.970 ± 0.010 | 0.956 ± 0.021 | 0.989 ± 0.010 | **0.996 ± 0.008** | 0.989 ± 0.017 | 0.993 ± 0.017 |
| wine | AUC | 0.997 ± 0.002 | 0.995 ± 0.007 | **1.000** | 1.000 | 1.000 | 1.000 |
| wine | log loss | 0.121 ± 0.030 | 0.131 ± 0.066 | 0.085 ± 0.028 | 0.053 ± 0.023 | **0.027 ± 0.039** | 0.139 ± 0.005 |

*digits* (10 lớp, $n_{train}=1257$, $d=64$): lần chạy CSAK bị dừng sau khoảng 70 phút đồng hồ mà chưa xong 5 seed, vì mỗi bước tối ưu tốn $O(n^3+n^2dP)$ với $d=64$ và 192 siêu tham số. Đây là một **kết quả âm về chi phí**: ở dạng hiện tại CSAK không thực tế cho $n\approx1000$, $d\approx60$. Baseline trên cùng phép chia (accuracy / log loss / giây fit): GP‑RBF 0.987 / 0.044 / 167; SVM 0.983 / 0.115 / 7.5; RF 0.972 / 0.315 / 57; LightGBM 0.971 / 0.099 / 15; XGBoost 0.971 / 0.106 / 15. Không có số của CSAK để so.

**Kết quả âm:** ở phân loại, CSAK (cấu hình mặc định) **kém** SVM và các phương pháp cây trên
cả hai dataset về accuracy, AUC và log loss (trừ việc tốt hơn RF và LightGBM về log loss trên
breast_cancer).

### 11.2 Hồi quy

| dataset | chỉ số | CSAK | GP‑RBF | SVM | XGBoost | LightGBM | RF |
|---|---|---|---|---|---|---|---|
| diabetes | RMSE | 55.57 ± 1.22 | **54.77 ± 1.01** | 54.78 ± 1.21 | 57.59 ± 1.54 | 60.23 ± 2.49 | 57.67 ± 1.36 |
| friedman1 (sàn nhiễu 1.0) | RMSE | 1.063 ± 0.051 | **1.013 ± 0.037** | 1.735 ± 0.139 | 1.547 ± 0.115 | 1.563 ± 0.119 | 2.220 ± 0.114 |
| mixed_smoothness (sàn nhiễu 0.5) | RMSE | **0.567 ± 0.036** | 0.803 ± 0.058 | 1.090 ± 0.122 | 0.616 ± 0.039 | 0.616 ± 0.035 | 0.713 ± 0.039 |
| diabetes | R² | 0.424 | 0.439 | **0.440** | 0.381 | 0.322 | 0.379 |
| friedman1 | R² | 0.954 | **0.958** | 0.877 | 0.902 | 0.900 | 0.799 |
| mixed_smoothness | R² | **0.912** | 0.823 | 0.672 | 0.896 | 0.897 | 0.861 |

### 11.3 Thời gian và bộ nhớ (giây, trung bình 5 seed, 1 luồng mỗi job, 4 job song song)

| dataset | CSAK | GP‑RBF | SVM* | XGBoost* | LightGBM* | RF* |
|---|---|---|---|---|---|---|
| breast_cancer (n=398, d=30) | 23.6 | 6.7 | 1.0 | 3.5 | 2.6 | 51.8 |
| wine (n=124, d=13) | 0.9 | 0.3 | 0.7 | 2.2 | 2.0 | 47.8 |
| diabetes (n=309, d=10) | 4.5 | 0.9 | 1.1 | 3.0 | 1.9 | 51.9 |
| friedman1 (n=350, d=10) | 6.5 | 0.7 | 1.2 | 5.6 | 2.4 | 44.5 |
| mixed_smoothness (n=420, d=8) | 7.1 | 1.2 | 1.1 | 4.5 | 1.8 | 40.5 |

\* thời gian của baseline **bao gồm** tìm kiếm lưới 3‑fold (12, 6, 6 và 3 cấu hình); CSAK và GP‑RBF
là một lần fit duy nhất, siêu tham số học bằng evidence. Dù vậy, CSAK chậm nhất trừ RF. Bộ nhớ
Python cao nhất của CSAK: 6–123 MB (ma trận nhân $n\times n\times dP$ được cache); của
XGBoost/LightGBM không đo được bằng tracemalloc (cấp phát trong C++). Thời gian dự đoán đều
< 0.1 s.

### 11.4 Ablation (RMSE với hồi quy, accuracy/log loss với phân loại)

| biến thể | breast_cancer acc / logloss | wine acc / logloss | diabetes | friedman1 | mixed |
|---|---|---|---|---|---|
| CSAK (mặc định: copula, 3 thành phần, tích đầy đủ) | 0.959 / 0.175 | 0.970 / 0.121 | 55.57 | 1.063 | **0.567** |
| bỏ copula (min‑max) | 0.958 / 0.148 | 0.967 / 0.103 | 54.81 | 1.036 | 0.598 |
| chỉ stump (bậc 0) | 0.956 / 0.143 | 0.974 / 0.077 | 55.80 | 1.145 | 0.610 |
| chỉ trơn (tuyến tính + bản lề) | 0.957 / 0.154 | 0.974 / 0.116 | 55.59 | 1.061 | 0.575 |
| tương tác bậc ≤2 | **0.960** / 0.146 | 0.967 / 0.114 | 55.49 | 1.062 | **0.567** |
| cộng tính (bậc 1) | 0.957 / **0.123** | **0.981** / **0.048** | 54.92 | 1.601 | 0.665 |
| mật độ ngưỡng 4 bin | 0.927 / 0.206 | 0.959 / 0.124 | 58.42 | 1.188 | 0.593 |
| GP‑RBF trên copula | 0.951 / 0.177 | 0.967 / 0.115 | 55.52 | 1.042 | 0.703 |
| GP‑RBF (z‑score) | 0.957 / 0.165 | 0.956 / 0.131 | **54.77** | **1.013** | 0.803 |
| *CSAK‑auto (chọn bậc bằng evidence)†* | 0.959 / 0.175 | 0.970 / 0.115 | 54.92 | 1.059 | **0.567** |

† Biến thể này được **thêm sau khi xem ablation** (không đăng ký trước), nên kết quả của nó cần
được coi là thăm dò.

### 11.5 Độ bền (RMSE)

| dataset | điều kiện | CSAK | GP‑RBF | SVM | XGBoost | LightGBM | RF |
|---|---|---|---|---|---|---|---|
| friedman1 | sạch | 1.063 | **1.013** | 1.735 | 1.547 | 1.563 | 2.220 |
| friedman1 | biến đổi đơn điệu | **1.063** | 3.435 | 3.766 | 1.547 | 1.563 | 2.225 |
| friedman1 | 5% ô outlier | 2.287 ± 0.240 | 4.074 | 4.970 | 2.282 ± 0.247 | **2.268 ± 0.229** | 2.783 |
| mixed | sạch | **0.567** | 0.803 | 1.090 | 0.616 | 0.616 | 0.713 |
| mixed | biến đổi đơn điệu | **0.567** | 1.204 | 1.427 | 0.616 | 0.615 | 0.716 |
| mixed | 5% ô outlier | **0.807 ± 0.099** | 1.478 | 1.943 | 0.823 ± 0.091 | 0.824 ± 0.084 | 0.931 |

Biến đổi đơn điệu gần như không đổi kết quả CSAK (chênh RMSE lớn nhất $7\cdot10^{-5}$, do nội suy ở chế độ `linear`; Mệnh đề 3), giống cây; GP‑RBF và SVM
mất 2–3 lần độ chính xác. Với outlier (giá trị bị nhân $\pm10^{1..3}$, tức thông tin của ô đó bị
phá huỷ), CSAK ngang XGBoost/LightGBM (chênh lệch nhỏ hơn nhiều so với độ lệch chuẩn), còn các
phương pháp nhân trên dữ liệu chuẩn hoá suy giảm mạnh (Mệnh đề 5).

### 11.6 Khôi phục chỉ số Sobol toàn phần

Chỉ số thật được ước lượng bằng pick‑freeze ($2\cdot10^6$ mẫu, hàm không nhiễu); CSAK ước lượng từ
một lần fit với $n=350$ (friedman1) và $n=420$ (mixed), nhiễu đầy đủ.

| dataset | nguồn | $T_1$ | $T_2$ | $T_3$ | $T_4$ | $T_5$ | đặc trưng nhiễu | sai số tuyệt đối lớn nhất |
|---|---|---|---|---|---|---|---|---|
| friedman1 | thật | 0.273 | 0.272 | 0.093 | 0.350 | 0.087 | 0 | – |
| friedman1 | CSAK, 5 seed | 0.248–0.302 | 0.267–0.293 | 0.087–0.094 | 0.329–0.356 | 0.080–0.106 | ≤ 0.002 | 0.008–0.029 |
| mixed | thật | 0.168 | 0.599 | 0.067 | 0.189 | 0.025 | 0 | – |
| mixed | CSAK, 5 seed | 0.133–0.169 | 0.576–0.634 | 0.052–0.076 | 0.167–0.206 | 0.015–0.030 | ≤ 0.001 | 0.022–0.035 |

Ở mixed, các đặc trưng có biên đuôi nặng (lognormal, $t_2$) và chỉ số được tính trong không gian
copula, đúng với định nghĩa theo tích biên. Chúng tôi **không** so với chỉ số của mô hình khác
(SHAP/permutation importance đo đại lượng khác), nên đây chỉ là bằng chứng Định lý 1 hoạt động
trên mô hình đã học, không phải bằng chứng "diễn giải tốt hơn".

## 12. Phân tích và đánh giá

**Điều mà kết quả ủng hộ.**

1. *Bất biến thứ hạng và độ bền outlier* là thật và có giá trị: CSAK là phương pháp nhân duy nhất
   trong thử nghiệm không suy giảm khi đặc trưng bị biến đổi đơn điệu hoặc có outlier, và trong
   hai trường hợp đó nó ngang GBDT. Điều này khớp với Mệnh đề 3–5.
2. *Cấu trúc ANOVA của nhân stump/bản lề quan trọng hơn bản thân copula.* Trên mixed: GP‑RBF
   0.803 → GP‑RBF‑copula 0.703 (copula giúp) → CSAK 0.567 (nhân ANOVA giúp nhiều hơn). Bỏ copula
   khỏi CSAK chỉ làm tệ đi 0.567 → 0.598.
3. *Trên hàm trơn* (friedman1), CSAK gần GP‑RBF (1.063 so với 1.013, chênh ≈1 sd) và tốt hơn rõ
   ràng các phương pháp cây (≈1.55). Thành phần bản lề (Bổ đề 2) là then chốt: chỉ dùng stump thì
   1.145.
4. *Phân rã Sobol chính xác* khôi phục đúng đặc trưng quan trọng và loại bỏ đặc trưng nhiễu
   (chỉ số ≤ 0.002), sai số ≤ 0.035.

**Điều mà kết quả không ủng hộ.**

1. *Phân loại.* CSAK mặc định thua SVM và GBDT. Ablation cho thấy nguyên nhân chính là **tích đầy
   đủ quá giàu với $n$ nhỏ**: biến thể cộng tính đạt log loss 0.048 trên wine (gần XGBoost 0.053) và
   0.123 trên breast_cancer (gần XGBoost 0.130), nhưng vẫn thua SVM ở breast_cancer và LightGBM ở
   wine. Quan trọng hơn: **chọn bậc bằng evidence không tìm ra điều đó** ở phân loại (kết quả của CSAK‑auto gần như
   trùng với tích đầy đủ), vì evidence của mô hình bình phương tối thiểu trên nhãn one‑hot không đo đúng
   log loss. Đây là giới hạn của lựa chọn thiết kế phân loại, không phải của nhân.
2. *Mật độ ngưỡng học được* (ý tưởng "mới" nhất về mặt hình thức) tệ hơn ở mọi dataset: evidence
   cao hơn nhưng sai số kiểm tra cao hơn, một ví dụ quá khớp evidence với $dB$ siêu tham số.
3. *Tốc độ.* Chậm hơn SVM/GBDT 2–20 lần ngay cả khi baseline chạy tìm kiếm lưới; độ phức tạp
   $O(n^3)$ khiến nó không dùng được cho $n$ lớn nếu không có xấp xỉ.
4. *mixed_smoothness* là dataset tổng hợp do chúng tôi thiết kế để có đúng cấu trúc mà CSAK mô
   hình hoá. Chiến thắng ở đó (0.567 so với 0.616 của GBDT, ≈1.3 sd) chỉ cho thấy cơ chế hoạt động
   như dự định, **không** phải bằng chứng vượt trội nói chung.

**Tóm lại:** trên 6 dataset × 5 seed, CSAK tốt nhất ở 1 dataset tổng hợp (thiết kế cho nó), gần
tốt nhất ở 1 dataset tổng hợp trơn, ngang nhóm đầu ở 1 dataset thật hồi quy, và kém hơn ở 2 dataset
thật phân loại. Không có cơ sở để nói CSAK ngang hoặc vượt XGBoost, LightGBM hay SVM.

## 13. Hạn chế, phản ví dụ và kết luận nghiên cứu

### 13.1 Phản ví dụ và trường hợp thất bại đã biết

* **Biên chéo (oblique).** $y=\mathbb 1[x_1+x_2>0]$ với $x_1,x_2$ tương quan: mọi nhân dựa trên từng
  toạ độ (kể cả cây) cần nhiều nhát cắt; CSAK không có lợi thế, SVM‑RBF tốt hơn.
* **Ngoại suy.** Copula kẹp mọi giá trị ngoài khoảng huấn luyện về $u\in[\tfrac1{2n},1-\tfrac1{2n}]$;
  mô hình hằng ở ngoài, như cây.
* **Đặc trưng phụ thuộc mạnh.** Chỉ số Sobol theo tích biên đánh giá hàm ở vùng không có dữ liệu
  (Định lý 1, phạm vi). Không phải lỗi tính toán nhưng có thể gây hiểu nhầm.
* **$d$ lớn với tích đầy đủ.** $\prod(1+a_j)$ cho phép tương tác mọi bậc; với $n$ nhỏ, như ở phân loại,
  điều đó gây hại. Hằng số $\kappa$, $\Lambda$ trong Định lý 2 tăng theo cấp số nhân với $d$.
* **$n$ lớn.** $O(n^3)$ thời gian, $O(n^2dP)$ bộ nhớ khi cache.
* **Nhiều giá trị trùng.** Đặc trưng nhị phân/rời rạc cho copula chỉ vài giá trị; stump vẫn đúng,
  nhưng $\hat u$ không còn là lưới đều nên Định lý 1 chỉ đúng theo độ đo đều liên tục, không theo biên
  thực nghiệm.

### 13.2 Kết luận nghiên cứu (trả lời thẳng)

1. **Thuật toán có thực sự mới không?** *Một phần.* Cơ chế (nhân Sobolev trung bình 0, tích ANOVA,
   GP, copula) là các mảnh đã biết. Cái chúng tôi chưa thấy trong tài liệu đã tra: đồng nhất thức
   tường minh "stump/bản lề đã trừ trung bình, ngưỡng đều theo phân vị = nhân Sobolev bậc 1/2 trung
   bình 0", dùng nó để tạo một ensemble cây vô hạn trong không gian copula với độ trơn học riêng cho
   từng đặc trưng, cùng cận ổn định outlier và cận tổng quát hoá có DKW. Mức độ mới phù hợp với một
   bài workshop hoặc một bài về mô hình thay thế/phân tích độ nhạy, **không** phải một mô hình học máy
   mới về nguyên lý. Chúng tôi chưa đọc được bài Sarazin et al. 2022, có thể đã chứa biểu diễn ánh
   xạ đặc trưng tương tự.
2. **Đóng góp toán học quan trọng nhất:** Bổ đề 1–2 kết hợp Định lý 1: một hàm học bằng ensemble
   vô hạn stump/bản lề có phân rã Hoeffding chính xác và mọi chỉ số Sobol toàn phần tính được trong
   $O(n^2d)$; và Mệnh đề 4 (độ nhạy $O(m/n)$ với outlier), điều mà nhân trên dữ liệu chuẩn hoá không có.
3. **Thực nghiệm có hứa hẹn không?** Có, cho một ngách hẹp: hồi quy trên dữ liệu bảng nhỏ có biên
   lệch/outlier và độ trơn hỗn hợp, khi cần diễn giải toàn cục chính xác. Không, cho phân loại tổng
   quát hoặc dữ liệu lớn ở dạng hiện tại.
4. **Đủ để viết paper chưa?** *Chưa.* Thiếu: (a) benchmark thật (OpenML‑CC18, bộ Grinsztajn et al.
   2022) với ≥20 dataset; (b) likelihood phân loại đúng (Laplace/EP hoặc logistic kernel); (c) xấp
   xỉ cho $n$ lớn; (d) so sánh với SS‑ANOVA GP (Durrande), EBM/GAM và CatBoost; (e) đối chiếu đầy đủ
   với tài liệu HSIC‑ANOVA.
5. **Bài toán tiếp theo:** xem mục 14.

## 14. Hướng phát triển

1. **Likelihood phân loại đúng.** Thay bình phương tối thiểu one‑hot bằng GP Laplace với softmax,
   và chọn bậc tương tác bằng evidence của chính likelihood đó; ablation gợi ý rằng điều này có thể
   khép lại khoảng cách ở phân loại.
2. **Mở rộng quy mô.** Ánh xạ đặc trưng của Bổ đề 1–2 là tường minh, nên có thể dùng **lưới ngưỡng
   phân vị hữu hạn** (ví dụ 64 ngưỡng mỗi đặc trưng) để có ánh xạ đặc trưng hữu hạn chính xác cho
   mô hình cộng tính/bậc 2, hoặc Nyström/inducing points cho tích đầy đủ: $O(nm^2)$.
3. **Chọn bậc và đặc trưng bằng ARD theo tập con** (trọng số cho từng bậc tương tác), thay vì chọn
   rời rạc.
4. **Lý thuyết:** chứng minh Giả thuyết H1 (thích nghi độ trơn theo từng đặc trưng nhờ evidence);
   cận Định lý 2 không phụ thuộc mũ vào $d$ cho bậc cắt cụt.
5. **Benchmark thật** khi có truy cập OpenML: CC18 và bộ dữ liệu bảng của Grinsztajn et al.,
   so với CatBoost, EBM, TabPFN trên cùng giao thức.

## Ghi chú về repository

Tin nhắn của người dùng gõ repo `lhaochen118-ship-it/New-Machine-Learning`, còn phần thân của
prompt nghiên cứu nhắc đến repo `QuantizeMath`. Cả hai đều trống (chỉ có README) khi bắt đầu.
Công trình được đặt vào **New-Machine-Learning** vì đó là repo người dùng gõ trực tiếp và phiên làm
việc có quyền ghi ở đó.

