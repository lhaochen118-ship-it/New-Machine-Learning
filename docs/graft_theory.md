# Vòng 9 — Cơ sở toán học của GRAFT, OQB và SCD

Quy ước nhãn: **[Đã chứng minh]** = có chứng minh đầy đủ ở đây (hoặc là kết quả chuẩn có dẫn nguồn);
**[Giả định]** = điều kiện ta đặt ra, không kiểm chứng được trên dữ liệu thật; **[Phỏng đoán]** = điều ta tin
nhưng chưa chứng minh; **[Giả thuyết thực nghiệm]** = điều chỉ thí nghiệm mới trả lời được.

Ký hiệu: tập huấn luyện $\{(x_i,y_i)\}_{i=1}^n$; $u=F(x)$ là ECDF mid-rank theo từng cột (không gian hạng);
$b(x)$ là đầu ra thô của CatBoost (log-odds khi phân loại, giá trị dự đoán khi hồi quy).

---

## 1. GRAFT

### 1.1 Mô hình

$$\hat f(x) \;=\; b(x) \;+\; \gamma\, k(u(x), U)^\top A^{-1} z,\qquad A = K + \lambda D,$$

với $K_{ij}=k(u_i,u_j)$ là nhân rừng xiên ngẫu nhiên vô hạn của vòng 8
($k(u,v)=\sum_{r=0}^{R} s^2_r\, e_r(\zeta)/\binom{d}{r}$, $\zeta_j=e^{-\alpha_j|u_j-v_j|}$, $e_r$ là đa thức
đối xứng sơ cấp bậc $r$), $z$ là phần dư làm việc (working response) lấy **chéo** (cross-fitted) từ CatBoost,
$D=\mathrm{diag}(d_i)$ là phương sai tương đối đã biết, $\lambda>0$ là tỉ số nhiễu/tín hiệu, $\gamma\in[0,1]$ là cổng.

* Hồi quy: $z_i = y_i - b^{(-k(i))}(x_i)$, $d_i=1$.
* Phân loại: $p_i=\sigma(b^{(-k(i))}(x_i))$, $w_i=p_i(1-p_i)$, $z_i=(y_i-p_i)/w_i$, $d_i=1/w_i$ (một bước IRLS /
  Newton của log-likelihood Bernoulli tại $b$).

$b^{(-k)}$ là CatBoost huấn luyện không có fold $k$ (5 fold).

**Mệnh đề 0 (tái tạo baseline) [Đã chứng minh].** Với $\gamma=0$, $\hat f \equiv b$, và $b$ được huấn luyện y hệt
baseline CatBoost (cùng cấu hình, cùng split early stopping, cùng seed). *Chứng minh:* hiển nhiên từ công thức và
từ việc mã gọi cùng hàm `fit_catboost`. Kiểm tra số: smoke test cho kết quả trùng đến mọi chữ số trên pol và
cpu_act khi cổng bằng 0. ∎

### 1.2 Diễn giải Bayes

**Mệnh đề 1 [Đã chứng minh — kết quả chuẩn, Rasmussen & Williams 2006, §2.2].** Nếu
$z_i = h(x_i)+\varepsilon_i$ với $h\sim\mathcal{GP}(0,k)$, $\varepsilon\sim N(0,\lambda D)$ độc lập với $h$, thì
$E[h(x)\mid z] = k(x,X)^\top A^{-1}z$. Do đó GRAFT với $\gamma=1$ là trung bình hậu nghiệm của
$f = b + h$ khi lấy $b$ làm offset cố định. Với phân loại, đây là một bước Laplace/IRLS quanh $b$, không phải
hậu nghiệm chính xác. ∎

### 1.3 Vì sao phải lấy phần dư chéo

**Mệnh đề 2 [Đã chứng minh].** Với hồi quy, đặt $y_i=f(x_i)+\epsilon_i$, $\epsilon_i$ độc lập, trung bình 0.
Vì $b^{(-k(i))}$ không dùng $(x_i,y_i)$,
$E[z_i \mid x_i, \mathcal D_{-k(i)}] = f(x_i)-b^{(-k(i))}(x_i)$ và nhiễu $\epsilon_i$ độc lập với $b^{(-k(i))}$.
Ngược lại, với phần dư trong mẫu $y_i-b(x_i)$, $b$ đã khớp một phần $\epsilon_i$ nên phần dư bị co về 0 và tương
quan với nhiễu. *Chứng minh:* tuyến tính của kỳ vọng và tính độc lập của $\epsilon_i$ với dữ liệu các fold khác. ∎

**Giả định A.** Mô hình đầy đủ $b$ (huấn luyện trên mọi hàng) và các mô hình fold $b^{(-k)}$ gần nhau, nên
$h:=f-b^{(-k)}$ xấp xỉ được $f-b$. Mã kiểm tra cơ chế này bằng ablation GRAFT_INSAMPLE.

### 1.4 Điều kiện để hiệu chỉnh có lợi

**Mệnh đề 3 (phân rã độ lệch–phương sai của bộ làm trơn tuyến tính) [Đã chứng minh].** Cho $z=h+\varepsilon$,
$E\varepsilon=0$, $\mathrm{Cov}(\varepsilon)=\sigma^2 I$, $S$ cố định. Khi đó
$E\|Sz-h\|^2 = \|(I-S)h\|^2+\sigma^2\,\mathrm{tr}(S^\top S)$, và $Sz$ tốt hơn $\hat h=0$ (rủi ro $\|h\|^2$)
khi và chỉ khi $\|h\|^2-\|(I-S)h\|^2 > \sigma^2\,\mathrm{tr}(S^\top S)$.
*Chứng minh:* $Sz-h=-(I-S)h+S\varepsilon$; khai triển, hạng chéo có kỳ vọng 0, $E\|S\varepsilon\|^2=\sigma^2\mathrm{tr}(S^\top S)$. ∎

Hệ quả: hiệu chỉnh chỉ có ích khi năng lượng của $h$ mà bộ làm trơn bắt được lớn hơn nhiễu nó đưa vào. Trên các
dataset mà CatBoost đã gần tối ưu (phần dư gần như là nhiễu), cách an toàn duy nhất là tắt hiệu chỉnh — đó là
việc của cổng $\gamma$.

### 1.5 Rủi ro LOO dạng đóng và cổng

**Mệnh đề 4 [Đã chứng minh — Rasmussen & Williams 2006, §5.4.2].** Với trung bình hậu nghiệm bỏ-một
$\mu_{-i}$ (tính với $K,\lambda D$ cố định),
$z_i-\mu_{-i}(x_i) = [A^{-1}z]_i / [A^{-1}]_{ii}$.
*Chứng minh:* chia khối $A$ theo chỉ số $i$; theo công thức Schur,
$[A^{-1}]_{ii}=1/(A_{ii}-a^\top A_{-i}^{-1}a)$ và $[A^{-1}z]_i=[A^{-1}]_{ii}(z_i-a^\top A_{-i}^{-1}z_{-i})$, với
$a=K_{-i,i}$ (vì $A_{-i,i}=K_{-i,i}$ do $D$ chéo). Mà $\mu_{-i}(x_i)=a^\top A_{-i}^{-1}z_{-i}$. ∎

**Mệnh đề 5 (cổng LOO) [Đã chứng minh].** Hàm $R(\gamma)=\sum_i (z_i-\gamma\mu_{-i})^2/d_i$ là bậc hai lồi theo
$\gamma$; trên $[0,1]$ cực tiểu tại
$\gamma^*=\mathrm{clip}\big(\sum_i z_i\mu_{-i}/d_i \,/\, \sum_i\mu_{-i}^2/d_i,\;0,\;1\big)$, và
$R(\gamma^*)\le R(0)=\sum_i z_i^2/d_i$. ∎

Như vậy, *trên ước lượng LOO của chính tập huấn luyện*, GRAFT không bao giờ tệ hơn CatBoost. Tỉ số $\lambda$
cũng chọn bằng cực tiểu LOO trên một lưới $2^{-6},\dots,2^{10}$ (tập con 1000 hàng).

**Phỏng đoán 1.** Dưới tính hoán đổi được (exchangeability) của các hàng và Giả định A, rủi ro kiểm tra của
GRAFT không vượt rủi ro của CatBoost quá $O(\sqrt{\log(1/\delta)/n})$ với xác suất $1-\delta$. Lý do: kỳ vọng
của LOO bằng rủi ro ở cỡ mẫu $n-1$; phần còn thiếu là một bất đẳng thức tập trung cho LOO của bộ làm trơn tuyến
tính với siêu tham số chọn từ dữ liệu, chúng tôi chưa chứng minh.

### 1.6 Vì sao ML-II thất bại cho phần dư (ghi lại từ quá trình phát triển)

**Nhận xét [Giả thuyết thực nghiệm, quan sát trên cpu_act/pol seed 0].** Khi tối ưu evidence trên phần dư, ML-II
đẩy $\alpha_j$ lên hàng trăm và dồn $s^2_r$ vào bậc 7–8; nhân khi đó gần như chéo, tức là giống nhiễu trắng, nên
không phân biệt được tín hiệu với nhiễu và $\hat\tau^2$ sập về cận dưới (nội suy, $\mathrm{tr}S\approx n$). Cách sửa
trong GRAFT: học *hình học* của nhân ($\alpha$, $s^2_r$) bằng ML-II trên chính biến mục tiêu (như ROF-GP vòng 8,
nơi tín hiệu mạnh nên ML-II ổn định), rồi chỉ học *tỉ lệ* nhiễu/tín hiệu của phần dư bằng LOO.

### 1.7 Độ phức tạp

Thiết lập mỗi (dataset, seed): 5 lần fit CatBoost (phần dư chéo) + ML-II $O(m^3)$ với $m=1000$ trên mỗi vòng lặp
L-BFGS (≤ 60) + Cholesky $O(n^3)$ với $n\le5000$ cho mỗi cấu hình. Dự đoán: $O(n\,d\,R)$ mỗi điểm.

---

## 2. OQB — ngưỡng chia theo lượng tử hoá tối ưu

**Mệnh đề Q [Đã chứng minh, dạng tiệm cận chuẩn của lý thuyết lượng tử hoá, Gersho 1979; Panter–Dite /
Bennett].** Cho $g\in C^1[0,1]$ và $u\sim U[0,1]$ (đúng với hạng). Xấp xỉ $g$ bằng hàm bậc thang trên $N$ ô có
mật độ điểm $\lambda$ ($\int\lambda=1$). Khi $N\to\infty$,
$E(g(u)-\hat g(u))^2 \approx \frac{1}{12N^2}\int_0^1 g'(u)^2\lambda(u)^{-2}du$, và vế phải nhỏ nhất khi
$\lambda\propto (g'^2)^{1/3}$, với giá trị $\frac{1}{12N^2}\big(\int (g'^2)^{1/3}\big)^3$.
*Chứng minh:* trong một ô độ rộng $\Delta\approx 1/(N\lambda)$, sai số bình phương trung bình của hằng số tốt nhất
là $g'^2\Delta^2/12+o(\Delta^2)$; lấy tổng theo các ô được tích phân trên. Với Hölder số mũ $(3,3/2)$:
$\int (g'^2)^{1/3}=\int (g'^2/\lambda^2)^{1/3}\lambda^{2/3}\le(\int g'^2/\lambda^2)^{1/3}(\int\lambda)^{2/3}$,
dấu bằng khi $g'^2/\lambda^2\propto\lambda$, tức $\lambda\propto(g'^2)^{1/3}$. ∎

**Phỏng đoán Q.** Với $f$ nhiều biến, thay $g'^2$ bằng $E[(\partial_{u_j}f)^2\mid u_j]$ là tối ưu khi $f$ cộng
tính; với tương tác, đây chỉ là heuristic. Trộn thêm 20% mật độ đều để tránh bỏ trống vùng mà mô hình mồi đánh giá
sai đạo hàm.

**Giả thuyết thực nghiệm Q.** CBX (vòng trước) cho thấy lợi thế của CatBoost đến phần lớn từ 254 ngưỡng; nếu đặt
ngưỡng ở nơi hàm biến thiên mạnh thì lỗi giảm, nhất là ở hồi quy.

---

## 3. SCD — hướng Stein trên copula Gauss

**Mệnh đề S [Đã chứng minh — bổ đề Stein; pHd của Li 1992].** Nếu $W\sim N(0,I_p)$, $t=m(W)+\eta$ với
$E[\eta\mid W]=0$ và $m$ đủ trơn, đủ khả tích, thì $E[tW]=E[\nabla m(W)]$ và $E[t(WW^\top-I)]=E[\nabla^2 m(W)]$.
*Chứng minh:* tích phân từng phần với mật độ Gauss chuẩn, $\int m(w)\,w\,\phi(w)dw=\int\nabla m\,\phi$, áp dụng hai
lần cho bậc hai. ∎

**Giả định S.** Sau khi đưa từng cột về điểm chuẩn $\Phi^{-1}(u)$ và làm trắng, véc-tơ $W$ là Gauss đồng thời
(copula Gauss). Giả định này sai trên phần lớn dữ liệu thật; khi đó các hướng chỉ là xấp xỉ.

**Hệ quả.** Nếu $m$ chỉ phụ thuộc $W$ qua vài hướng $B^\top W$ (single/multi-index), thì $E[\nabla m]$ và các
véc-tơ riêng ứng với trị riêng khác 0 của $E[\nabla^2 m]$ nằm trong $\mathrm{span}(B)$. Thêm các cột $W v$ giúp cây
chia theo hướng xiên mà không cần mô hình mồi.

---

## Tài liệu dẫn

* Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press. (§2.2, §5.4.2.)
* Sigrist, F. (2022). Gaussian Process Boosting. *JMLR* 23. arXiv:2004.02653.
* Li, K.-C. (1992). On principal Hessian directions for data visualization and dimension reduction. *JASA* 87(420).
* Gersho, A. (1979). Asymptotically optimal block quantization. *IEEE Trans. Inf. Theory* 25(4).
* Vòng 8 của repo: `docs/round8_plan.md` (nhân rừng xiên vô hạn, Mệnh đề 2–3).
