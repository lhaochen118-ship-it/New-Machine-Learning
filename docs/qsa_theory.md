# Tài liệu lý thuyết toán học — vòng 2 (họ QSA: quantile‑Sobolev ANOVA)

Mỗi mệnh đề được gắn nhãn:
**[Chứng minh]** có chứng minh đầy đủ ở đây; **[Đã biết]** là kết quả đã có trong tài liệu, chỉ
áp dụng lại; **[Giả thuyết]** chưa chứng minh; **[Thực nghiệm]** chỉ là quan sát số.

## 0. Ký hiệu

* $x\in\mathbb R^d$, $\hat F_j$ là hàm phân phối thực nghiệm (mid‑rank, nội suy tuyến tính) của
  cột $j$ trên tập huấn luyện; $u_j=\hat F_j(x_j)\in[0,1]$ (copula thực nghiệm, như CSAK).
* Ba hạt nhân thành phần trên $[0,1]$, mỗi cái có trung bình 0 theo từng đối số (vòng 1, Bổ đề 1–2):
  $k_{\rm st}(u,v)=6R(u,v)=6\int_0^1\phi_s(u)\phi_s(v)\,ds$, $\phi_s(u)=\mathbb 1[u>s]-(1-s)$;
  $k_{\rm hi}(u,v)=360\int_0^1\psi_s(u)\psi_s(v)\,ds$, $\psi_s(u)=(u-s)_+-(1-s)u+\tfrac{s(1-s)}2$;
  $k_{\rm li}(u,v)=12(u-\tfrac12)(v-\tfrac12)$.
* Nút trung điểm $s_m=(m-\tfrac12)/M$, $h=1/M$. Đặc trưng hữu hạn:
  $\Phi_{\rm st}(u)=\sqrt{6/M}\,(\phi_{s_m}(u))_{m}$, $\Phi_{\rm hi}(u)=\sqrt{360/M}\,(\psi_{s_m}(u))_m$,
  $\Phi_{\rm li}(u)=\sqrt{12}(u-\tfrac12)$.
* Nhóm $g=(j,c)$: các cột của thành phần $c$ trên biến $j$; $p_g$ là số cột.

## 1. Sai số cầu phương (Mệnh đề Q1)

**Mệnh đề Q1 [Chứng minh].** Với mọi $u,v\in[0,1]$:
(a) $|\Phi_{\rm st}(u)^\top\Phi_{\rm st}(v)-k_{\rm st}(u,v)|\le 12h+25h^2$;
(b) $|\Phi_{\rm hi}(u)^\top\Phi_{\rm hi}(v)-k_{\rm hi}(u,v)| \le C_{\rm hi}h^2$ với hằng số $C_{\rm hi}$ không
phụ thuộc $u,v,M$.

*Chứng minh.* Tích trong là quy tắc trung điểm áp lên $f(s)=c\,\phi_s(u)\phi_s(v)$ (hoặc với $\psi$).
(a) Trên một ô $[s_m-h/2,s_m+h/2]$ không chứa $u$ hay $v$, $\phi_s(u)=a+s$ và $\phi_s(v)=b+s$ với
hằng số $a,b$, nên $f$ là đa thức bậc 2 với $f''=12$ (vì $c=6$). Sai số trung điểm trên ô là
$|f''|h^3/24=h^3/2$; cộng $M$ ô được $\le h^2/2$. Có nhiều nhất 2 ô chứa điểm nhảy ($s=u$, $s=v$).
Trên ô như vậy, $|\int_{\rm ô}f-hf(s_m)|\le h\,\operatorname{osc}_{\rm ô}(f)$. Trong ô, mỗi thừa số $\phi_s(\cdot)$ có phần trơn biến thiên $\le h$ và nhiều nhất một bước nhảy độ lớn 1, còn $|\phi|\le1$; nên $\operatorname{osc}(\phi_s(u)\phi_s(v))\le 1+2h$ nếu ô chứa một điểm nhảy (và $\le2+2h$ nếu $u,v$ cùng ô, khi đó chỉ có một ô như vậy). Nhân với $c=6$: hai ô góp tổng $\le 12h+12h^2$. Cộng phần trơn $\le h^2/2$ cho $\le 12h+25h^2$ (thô). (b) $\psi_s(u)$ liên tục theo $s$, là đa thức bậc ≤2 theo $s$ trên mỗi phía của $s=u$ và chỉ có
bước nhảy của đạo hàm tại $s=u$. Trên ô trơn, sai số là $O(h^3)$ ⇒ tổng $O(h^2)$. Trên ô (≤2 ô)
chứa điểm gãy, $f$ Lipschitz với đạo hàm một phía bị chặn và sai số trung điểm của hàm liên tục
có gãy đơn là $O(h^2)$. Cộng lại $O(h^2)$. ∎

**[Thực nghiệm]** Sai số lớn nhất trên lưới 41×41 điểm: stump $0.1695, 0.0375, 0.0113$ với
$M=16,64,256$ (≈ $2.4$–$2.9/M$); hinge $0.0267, 0.0012, 0.00011$ (≈ $5$–$7/M^2$). Kiểm tra tự
động trong `tests/test_qsa.py` (ngưỡng $3/M$ và $8/M^2$). Hằng số chứng minh ở (a) lỏng hơn
quan sát khoảng 4 lần.

## 2. Bài toán lồi của D1/D4 (Mệnh đề Q2)

Với ma trận đặc trưng $\Phi\in\mathbb R^{n\times p}$, đầu ra $K$ chiều, tổn thất trung bình $\mathcal L$
(bình phương, logistic, multinomial):
$$
F(b,B)=\mathcal L(\mathbf 1b^\top+\Phi B)+\lambda\Big[\alpha\sum_g\sqrt{p_g}\,\|B_g\|_F+\tfrac{1-\alpha}2\|B\|_F^2\Big].
$$

**Mệnh đề Q2 [Chứng minh].** (i) $F$ lồi. (ii) Nếu $\alpha<1$ thì $F$ lồi mạnh theo $B$ với hằng số
$\lambda(1-\alpha)$; mọi nghiệm (nếu tồn tại) có cùng $B$ và cùng điểm số $\mathbf 1b^\top+\Phi B$.
(iii) Với tổn thất bình phương, nghiệm tồn tại và duy nhất. Với logistic, nghiệm tồn tại khi
cả hai lớp đều có mặt; với multinomial, $b$ duy nhất sai khác một hằng số chung giữa các lớp,
xác suất dự đoán là duy nhất.

*Chứng minh.* (i) Các tổn thất trên lồi theo điểm số; hợp với ánh xạ affine giữ tính lồi; chuẩn
nhóm và chuẩn Frobenius bình phương lồi. (ii) Tổng của hàm lồi với $\tfrac{\lambda(1-\alpha)}2\|B\|^2$
lồi mạnh theo $B$. Nếu $(b_1,B_1),(b_2,B_2)$ cùng là nghiệm thì trung điểm cũng là nghiệm, và lồi
mạnh cho $F(\text{trung điểm})\le F^*-\tfrac{\lambda(1-\alpha)}8\|B_1-B_2\|^2$, nên $B_1=B_2$.
Với $B$ cố định, $\mathcal L$ lồi chặt theo điểm số (bình phương; logistic có $\sigma'>0$;
multinomial lồi chặt trên phần bù của hướng $\mathbf 1$), nên điểm số trùng nhau. (iii) Bình phương:
$F$ bức (coercive) theo $(b,B)$ ⇒ tồn tại; lồi chặt theo $b$ ⇒ duy nhất. Logistic: khi có cả hai lớp,
$\mathcal L\to\infty$ khi $|b|\to\infty$ với $B$ bị chặn, nên $F$ bức ⇒ tồn tại. ∎

**Thuật toán [Đã biết].** FISTA (Beck & Teboulle 2009) với bước $1/L$,
$L=\kappa\,\sigma_{\max}([\mathbf 1\ \Phi])^2/n+\lambda(1-\alpha)$, $\kappa=1,\tfrac14,\tfrac12$ cho bình phương,
logistic, multinomial (cận Hessian), toán tử prox là co khối
$B_g\leftarrow(1-\tau_g/\|B_g\|)_+B_g$, $\tau_g=\lambda\alpha\sqrt{p_g}/L$. FISTA thuần có
$F(x_k)-F^*=O(L\|x_0-x^*\|^2/k^2)$. Mã dùng khởi động lại thích nghi theo giá trị hàm
(O'Donoghue & Candès 2015); mình **không** khẳng định thêm bảo đảm lý thuyết cho bản có restart.
Điều kiện KKT tại nghiệm được kiểm tra số trong `tests/test_qsa.py`.

## 3. Sàng lọc tương tác bằng KKT (Mệnh đề Q3, nền của D4)

Cho $(\hat b,\hat B)$ là nghiệm bài toán cộng tính (chỉ nhóm hiệu ứng chính) ở mức $\lambda$, và
$G=\nabla_Z\mathcal L(\mathbf 1\hat b^\top+\Phi\hat B)\in\mathbb R^{n\times K}$. Thêm một nhóm mới $g'$
với cột $\Phi_{g'}$.

**Mệnh đề Q3 [Chứng minh].** $(\hat b,\hat B,0)$ là nghiệm của bài toán mở rộng ở cùng $\lambda$ khi
và chỉ khi $\|\Phi_{g'}^\top G\|_F\le\lambda\alpha\sqrt{p_{g'}}$.

*Chứng minh.* Bài toán mở rộng lồi, nên một điểm là nghiệm khi và chỉ khi $0$ thuộc dưới vi phân.
Tại $B_{g'}=0$, điểm số không đổi nên điều kiện cho $b$ và các nhóm cũ giữ nguyên như ở bài toán
cộng tính (đã thoả). Với nhóm mới, số hạng ridge có gradient 0 tại 0, còn dưới vi phân của
$\lambda\alpha\sqrt{p_{g'}}\|\cdot\|_F$ tại 0 là quả cầu bán kính $\lambda\alpha\sqrt{p_{g'}}$. Do đó điều
kiện là $\Phi_{g'}^\top G$ nằm trong quả cầu đó. ∎

**Hệ quả.** Điểm sàng lọc $\text{score}_{jk}=\|\Phi_{jk}^\top G\|_F/\sqrt{p_{jk}}$ đo đúng mức vi phạm
KKT: cặp nào có điểm $\le\alpha\hat\lambda$ chắc chắn vẫn bằng 0 nếu được thêm (ở $\hat\lambda$ của
bước 1). Việc *giữ 20 cặp điểm cao nhất* và *chọn lại $\lambda$ bằng CV ở bước 3* là **heuristic**,
không phải hệ quả của Q3; nó cùng tinh thần với strong rules (Tibshirani et al., JRSS‑B 2012) và
bước sàng lọc của glinternet (Lim & Hastie, 2015). Mình không chứng minh rằng 20 cặp này chứa
mọi cặp khác 0 của bài toán đầy đủ.

## 4. Tương đương với mô hình nhân (Mệnh đề Q4)

**Mệnh đề Q4 [Chứng minh + Đã biết].** (a) Với $\alpha=0$, D1 là kernel ridge/kernel logistic
regression với nhân $k_M(x,x')=\sum_j\sum_c\Phi_c(u_j)^\top\Phi_c(u'_j)$ (định lý biểu diễn, vì phạt là
$\|B\|_F^2$). (b) Khi $M\to\infty$, $k_M\to\sum_j\big(k_{\rm st}+k_{\rm hi}+k_{\rm li}\big)(u_j,u'_j)$ đều
trên $[0,1]^2$ với tốc độ của Q1, tức nhân CSAK bậc 1 với mọi trọng số bằng 1. (c) Với $\alpha>0$,
phạt chuẩn nhóm tương đương học tổ hợp lồi của các nhân nhóm (multiple kernel learning) — đây là
kết quả đã biết (Bach, Lanckriet & Jordan, ICML 2004; mình nêu theo hiểu biết, chưa mở bản gốc
trong phiên này).

*Chứng minh (a), (b).* (a) Bài toán là hồi quy tuyến tính có phạt $\ell_2$ trên đặc trưng $\Phi$,
nghiệm nằm trong span của $\Phi(x_i)$, điểm số chỉ phụ thuộc $\Phi\Phi^\top=K_M$. (b) Cộng các cận
của Q1 trên từng biến. ∎

Ý nghĩa: D1 là "CSAK cộng tính, ở dạng primal, với tổn thất đúng và chọn độ trơn/biến bằng phạt
lồi" thay vì tối đa evidence 3d chiều không lồi (nguyên nhân R1, R2).

## 5. Đặc trưng tương tác ngẫu nhiên của D3 (Mệnh đề Q5)

Với $(j,k)$ chọn đều trong các cặp, $c_1,c_2$ đều trong 3 thành phần, $s,t\sim U(0,1)$:
$z(u)=3\,g_{c_1}(u_j;s)\,g_{c_2}(u_k;t)$.

**Mệnh đề Q5 [Chứng minh].** (a) $\mathbb E[z(u)z(v)]=\binom d2^{-1}\sum_{j<k}a(u_j,v_j)a(u_k,v_k)$ với
$a=k_{\rm st}+k_{\rm hi}+k_{\rm li}$. (b) $|z|\le 3\cdot\max_c\sup|g_c|^2=:Z_{\max}$ nên với $R$ đặc trưng,
$\big|\tfrac1R\sum_r z_r(u)z_r(v)-\mathbb E\big|\le Z_{\max}^2\sqrt{2\log(2/\delta)/R}$ với xác suất
$\ge1-\delta$ (Hoeffding).

*Chứng minh.* (a) Độc lập giữa hai thừa số và $\mathbb E_{c,s}[3\,g_c(u;s)g_c(v;s)]=\sum_c k_c(u,v)$ vì
$\mathbb E_s[g_c(u;s)g_c(v;s)]=k_c(u,v)$ (Bổ đề 1–2 vòng 1, và $k_{\rm li}$ không phụ thuộc $s$).
(b) Hoeffding cho biến bị chặn. ∎ ([Thực nghiệm] kiểm tra Monte‑Carlo $4\cdot10^5$ mẫu trong
`tests/test_qsa.py`.)

**Hệ quả cho thất bại của D3 [Thực nghiệm + lập luận].** $Z_{\max}$ lớn (riêng $\sqrt{360}\,\sup|\psi|$
đã cỡ 2.4), nên với $R=1000$ và hàng chục cặp, sai số xấp xỉ nhân không nhỏ hơn bản thân tín hiệu
tương tác. Dưới một phạt L2 chung, mô hình hoặc co mạnh cả hiệu ứng chính, hoặc khớp nhiễu. Wave 0
xác nhận: bỏ hết đặc trưng ngẫu nhiên lại tốt hơn.

## 6. Tính bất biến và độ bền

**Mệnh đề Q6 [Chứng minh, kế thừa Mệnh đề 3 vòng 1].** Mọi mô hình D1–D4 chỉ nhìn $x$ qua
$u=\hat F(x)$. Nếu thay mỗi cột bằng một hàm tăng chặt $T_j$ (áp cho cả train và test) thì $u$ không
đổi, nên dự đoán không đổi.

Mệnh đề 4 vòng 1 (ảnh hưởng của một outlier bị chặn) dựa vào tính Lipschitz của nhân theo $u$.
Đặc trưng stump **không** Lipschitz theo $u$ (có bước nhảy), nên mình **không** mở rộng mệnh đề đó
cho D1/D4. [Giả thuyết] Ảnh hưởng vẫn bị chặn theo nghĩa phân phối vì $u$ chỉ dịch tối đa $1/n$ và
mỗi đặc trưng bị chặn; chưa chứng minh.

## 7. Cận tổng quát hoá (Mệnh đề Q7)

**Mệnh đề Q7 [Chứng minh, với giả thiết nêu rõ].** Giả sử $\lambda,\alpha<1$ cố định trước (không
chọn bằng CV), tổn thất $\ell$ là $\rho$‑Lipschitz theo điểm số và bị chặn bởi $\ell_{\max}$ trên miền
đang xét, và ánh xạ copula được cố định (ví dụ học trên một nửa dữ liệu độc lập). Khi đó với xác
suất $\ge1-\delta$:
$$
\mathbb E\,\ell(f_{\hat B})\le\hat{\mathbb E}_n\ell(f_{\hat B})+\frac{2\rho\,r\sqrt{8d}}{\sqrt n}+3\ell_{\max}\sqrt{\frac{\log(2/\delta)}{2n}},
\qquad r=\sqrt{\frac{2\mathcal L(\hat b_0)}{\lambda(1-\alpha)}},
$$
với $\mathcal L(\hat b_0)$ là tổn thất của mô hình chỉ có hệ số chặn.

*Chứng minh.* So sánh $F(\hat b,\hat B)\le F(\hat b_0,0)=\mathcal L(\hat b_0)$ cho
$\tfrac{\lambda(1-\alpha)}2\|\hat B\|_F^2\le\mathcal L(\hat b_0)$, nên $\hat B$ nằm trong quả cầu bán kính $r$.
Mỗi biến góp $\|\Phi(u_j)\|^2\le 8$ (tính số học trên lưới 2001 điểm với $M=16$: max $7.998$), nên
$\|\Phi(x)\|\le\sqrt{8d}$. Độ phức tạp Rademacher của lớp tuyến tính trong quả cầu $\ell_2$ bán kính $r$
là $\le r\sqrt{8d}/\sqrt n$; bất đẳng thức co (Ledoux–Talagrand) và cận Rademacher chuẩn cho kết quả
(với $K>1$ đầu ra, nhân thêm hệ số $\sqrt K$). ∎

Giới hạn: cận này lỏng (tuyến tính theo $\sqrt d$, phụ thuộc $1/\sqrt\lambda$), không bao phủ việc chọn
$\lambda$ bằng CV, và không bao phủ copula học trên cùng dữ liệu (vòng 1 xử lý phần này bằng số hạng
DKW; mình không lặp lại).

## 8. Độ phức tạp

* D1: $p=d(2M+1)$ cột. Mỗi bước FISTA $O(npK)$; tổng $O\big(n_\lambda(\text{cv}+1)\,T\,npK\big)$ với $T$
  số bước (≤500). Bộ nhớ $O(np)$. Dự đoán $O(pK)$ mỗi điểm. Không có $O(n^3)$ như CSAK (R4).
* D4: sàng lọc $O(d^2 n q^2K)$ với $q=7$ (tính từng cặp, không lưu); bài toán cuối có
  $p+P q^2$ cột ($P\le20$, $q^2=49$). Với $d=64$ có 2016 cặp, phần sàng lọc trở thành chi phí chính.
* D2: như CSAK, $O(n^3)$ mỗi lần đánh giá evidence, nhân với số vòng one‑vs‑rest.

## 9. Điều gì là mới, điều gì không

* Không mới: GAM với phạt nhóm (COSSO 2006, SpAM 2009), group lasso ⇔ MKL, GA2M/EBM, glinternet,
  strong rules, random features cho nhân ANOVA (Atarashi et al., AAAI 2019).
* Có thể mới (chưa tìm thấy trong tìm kiếm của mình, **không** phải bằng chứng là chưa ai làm):
  đặc trưng hữu hạn *chính xác theo cầu phương* của các nhân Sobolev zero‑mean trên thang copula
  (Q1, Q4b), dùng làm từ điển nhóm có ba mức độ trơn để phạt lồi tự chọn độ trơn theo từng biến.
  Đây là một biến thể kỹ thuật, không phải một nguyên lý học mới.
