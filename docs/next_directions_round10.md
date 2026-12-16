# Vòng 10: hướng phát triển sau GRAFT

*2026-12-16. Viết sau khi GRAFT được xếp **Promising** ở vòng 9 (`docs/graft_results.md`). Chưa có hướng nào
dưới đây được benchmark. Các con số trong mục "Bằng chứng" là phân tích lại số liệu đã có hoặc kiểm tra nhanh cơ
chế trên 1 seed, không phải kết quả kiểm định.*

Ký hiệu: **[Đã chứng minh]** (kết quả chuẩn hoặc chứng minh ngắn trong tài liệu này), **[Thực nghiệm nhỏ]**
(1 seed, không có ý nghĩa thống kê), **[Phân tích lại]** (trên 175 lần chạy đã có của vòng 9, là thăm dò, không
phải kiểm định), **[Giả thuyết]**.

## 0. Tóm tắt

| Hạng | Hướng | Nhắm vào điểm yếu nào | Khả thi | Rủi ro chính |
|---|---|---|---|---|
| 0 | **Kiểm chứng trước khi phát triển** (cùng ngân sách tính toán, so trực tiếp với GPBoost, cắt bỏ nhân, CatBoost nhiều ngưỡng hơn trên nyc-taxi) | Lợi thế có thể là do so không công bằng | Rất cao | Có thể xoá mất lợi thế; nhưng đó là điều cần biết trước khi viết bài |
| 1 | **GRAFT-Fast**: chỉ cross-fit cấu hình đã chọn + xấp xỉ nhân lai Nyström / rừng ngẫu nhiên hữu hạn | Chi phí ≈ 13 lần CatBoost; không chạy được với n lớn | Cao | Xấp xỉ sai ở đúng nơi GRAFT có lợi |
| 2 | **Hình học nhân học cho phần dư** bằng LOO-CV thay vì ML-II trên biến mục tiêu | Biên nhỏ so với CatBoost; 6/35 dataset cổng tắt hẳn | Trung bình–cao | Quá khớp siêu tham số |
| 3 | **GRAFT-BF**: khớp đồng thời phần cây và phần trơn (backfitting trung thực) | Cây đã "tiêu" năng lực vào phần trơn trước khi GP được dùng | Trung bình | Trùng nhiều với GPBoost; chi phí ×2–3 |
| 4 | **GRAFT cho mọi mô hình nền** (LightGBM, XGBoost, MLP) | Tính tổng quát cho bài báo | Rất cao | Chỉ lặp lại điều đã biết: mô hình nền yếu thì hiệu chỉnh giúp nhiều |
| 5 | **Phân loại: Laplace đầy đủ** thay cho một bước IRLS | Phân loại lợi ít hơn hồi quy | Cao | Lợi ích nhỏ |

Thứ tự đề xuất: **0 → 1 → 2 → 3**, chạy 4 song song với 2 vì rẻ, 5 để sau. Lý do ở mục 9.

## 1. Điểm yếu của GRAFT, kèm nguyên nhân đã kiểm tra

**(a) Biên so với CatBoost nhỏ và phụ thuộc vài dataset.** Trên 21 dataset chưa dùng: trung vị −0.08%, trung
bình −1.04%, bỏ nyc-taxi thì p = 0.052 (`docs/graft_results.md`, mục 4).

**(b) Lợi ích trên nyc-taxi có nguồn gốc đặc biệt.** [Thực nghiệm nhỏ, seed 0] ML-II đặt
$\alpha_{\text{total\_amount}} = 1096.6$, đúng bằng trần $e^7$ trong code; mọi đặc trưng khác có $\alpha \le 3.8$.
Biến mục tiêu là `tipamount`, và theo mô tả công khai của dữ liệu taxi NYC, `total_amount` đã gồm cả tiền tip. GP
vì thế học một hàm một chiều rất mịn của `total_amount` — mịn hơn 254 ngưỡng chia mà CatBoost dùng cho cột có 5377
giá trị khác nhau. Không có dòng nào của tập kiểm tra trùng hệt tập huấn luyện, nên đây không phải rò rỉ kiểu
eye_movements. Nhưng đây là lợi thế về *độ phân giải*, và một CatBoost với nhiều ngưỡng hơn có thể lấy lại phần lớn.
Phải kiểm tra trước khi báo cáo (Hướng 0).

**(c) Chi phí.** [Phân tích lại] Tổng thời gian tinh chỉnh của GRAFT bằng khoảng **13 lần** CatBoost (trung vị
trên 175 lần chạy; khoảng tứ phân vị 9–24 lần). Thời gian thiết lập trung vị 80 s, chủ yếu là ML-II, cộng 8 cấu
hình × 5 fold = 40 lần fit CatBoost cho phần dư chéo. Với 419 đặc trưng (Bioresponse), khoảng 30 phút mỗi seed.
Dựng nhân và phân tích Cholesky n×n chỉ mất 9–17 s ở n = 5000, nhưng tăng theo $n^3$ nếu bỏ giới hạn 5000.

**(d) cpu_act.** [Phân tích lại] Thua +0.29% trên 14 dataset (Wave 0 seed 0–2: +2.09%). Chọn giữa GRAFT và CatBoost
bằng tập validation *không* sửa được: validation cũng chọn GRAFT. Đây là mức nhiễu, không phải lỗi hệ thống. Nhìn
rộng hơn, cổng validation chỉ đổi 7/21 dataset, sửa được jannis (+0.31% → −0.02%) nhưng làm mất một phần lợi ích
trên MiniBooNE (−4.00% → −3.27%); trung bình gần như không đổi (−1.04% → −1.00%). **Không đáng đầu tư thêm vào
cổng.**

**(e) Cổng LOO là tín hiệu tốt.** [Phân tích lại] Tương quan hạng Spearman giữa lợi ích LOO trên tập huấn luyện và
lợi ích thật trên tập kiểm tra: 0.72 (14 dataset), 0.40 (21 dataset); giữa $\gamma$ và lợi ích thật: 0.61 và 0.51.
Nghĩa là **rủi ro LOO đo đúng thứ cần đo**, nên tối ưu trực tiếp nó (Hướng 2) là hợp lý.

**(f) Trùng ý tưởng.** "Boosting + GP" đã có (Sigrist 2022, GPBoost). Phần mới của GRAFT là nhân rừng xiên vô hạn
trong không gian hạng, phần dư chéo và cổng LOO dạng đóng. Một bài báo cần chứng minh từng phần mới này có đóng góp
(Hướng 0, cắt bỏ nhân).

## 2. Hướng 0 — kiểm chứng trước khi phát triển

**Vì sao đứng đầu.** Mọi hướng sau đều xây trên giả định rằng lợi thế của GRAFT là thật và đến từ đúng cơ chế đã
nêu. Nếu lợi thế biến mất khi CatBoost được cùng ngân sách, thì cải tiến GRAFT là đầu tư sai chỗ.

**Các kiểm tra (cổng viết trước, như vòng 9):**

1. **Cùng ngân sách.** CatBoost với tìm kiếm ngẫu nhiên ~100 cấu hình (≈ 13 lần ngân sách hiện tại) trên 21 dataset
   của Bổ sung 2. GRAFT giữ 8 cấu hình. Cổng: GRAFT vẫn tốt hơn với Wilcoxon một phía p < 0.05.
2. **CatBoost nhiều ngưỡng.** `border_count` ∈ {254, 1024, 4096} trên nyc-taxi, MiniBooNE, elevators, house_sales.
   Nếu nyc-taxi hết lợi thế ở 1024–4096 ngưỡng, ghi rõ lợi ích ở đó là độ phân giải, không phải cấu trúc trơn.
3. **GPBoost** (gói `gpboost` của Sigrist), tinh chỉnh với cùng 8 cấu hình cây và nhân exponential hoặc Matérn có sẵn trong gói. Đây là
   đối thủ gần nhất về ý tưởng; bài báo không thể thiếu.
4. **Cắt bỏ nhân.** GRAFT giữ nguyên mọi thứ, chỉ thay nhân rừng bằng Laplace-ARD và Gauss-ARD trên cùng không gian
   hạng. Nếu ngang nhau, nhân rừng không phải đóng góp.
5. **Xếp chồng đơn giản.** Trộn CatBoost và ROF-GP (vòng 8) với trọng số chọn bằng cross-validation (Breiman 1996).
   Nếu ngang GRAFT, phần dư chéo + cổng không phải đóng góp.
6. **Benchmark v1.1** (đã sửa rò rỉ eye_movements) và 10 seed thay vì 5 trên cả 35 dataset.

**Khả thi:** rất cao, toàn bộ là chạy lại với code có sẵn cộng một plug-in GPBoost. **Rủi ro:** không có rủi ro kỹ
thuật; rủi ro duy nhất là kết quả xấu, và biết sớm thì tốt hơn biết muộn.

## 3. Hướng 1 — GRAFT-Fast

### 3.1 Chỉ cross-fit cấu hình CatBoost đã chọn (40 → 5 lần fit)

**Đề xuất.** Chọn cấu hình CatBoost bằng validation như CatBoost thường, rồi chỉ tính phần dư chéo và hiệu chỉnh
cho cấu hình đó.

**Lập luận.** Cổng $\gamma$ và $\lambda$ được chọn sau khi đã cố định $b$, nên việc chọn cấu hình chỉ ảnh hưởng qua
thứ hạng validation. **[Phân tích lại]** Trên 175 lần chạy, GRAFT và CatBoost chọn **cùng cấu hình 136 lần
(78%)**; khi khác, độ chênh điểm validation của GRAFT giữa hai lựa chọn có trung vị 0 và phân vị 90% là 0.002.
Bỏ được khoảng 35 lần fit CatBoost mỗi seed.

### 3.2 Xấp xỉ nhân: Nyström hay rừng ngẫu nhiên hữu hạn — tùy độ trơn

**Cơ sở [Đã chứng minh].** Nhân của GRAFT là
$k(u,v)=\sum_{r=0}^{R} s^2_r\, e_r(z)/\binom{d}{r}$ với $z_j=e^{-\alpha_j|u_j-v_j|}$. Gọi một "cây ngẫu nhiên bậc
$r$" là: chọn tập con $S$ gồm $r$ đặc trưng đều ngẫu nhiên không lặp, với mỗi $j\in S$ đặt các điểm cắt theo quá
trình Poisson cường độ $\alpha_j$ trên $[0,1]$. Hai điểm cùng ô khi không có điểm cắt nào nằm giữa chúng trên mọi
$j\in S$, nên
$$P(u,v\ \text{cùng ô}) = \mathbb E_S \prod_{j\in S} e^{-\alpha_j|u_j-v_j|} = e_r(z)/\tbinom{d}{r}.$$
Vậy với $T$ cây mỗi bậc và đặc trưng $\phi(u)=\big(\sqrt{s^2_r/T}\,\mathbf 1[u\in\text{ô}]\big)$, ta có
$K_T=\Phi\Phi^\top$ **không chệch**, và giải $(K_T+\lambda D)a=z$ bằng gradient liên hợp có chi phí $O(nRT)$ mỗi bước
thay vì $O(n^3)$. Đây là cùng họ với Mondrian kernel (Balog và cộng sự 2016) và random features (Rahimi & Recht
2007). Kiểm tra số: trung bình phần tử của $K_T$ khớp nhân đúng đến 3 chữ số ở cả 8 bậc (elevators, 300 điểm,
4000 cây mỗi bậc).

**Nhưng phương sai mới là vấn đề [Đã chứng minh].** Mỗi phần tử là trung bình của $T$ biến Bernoulli với xác suất
$p=K_r(u,v)$, nên phương sai bằng $p(1-p)/T$. Khi nhân trơn ($\alpha$ nhỏ), $p=1-\varepsilon$ với $\varepsilon$
nhỏ: độ lệch chuẩn là $\sqrt{\varepsilon/T}$ trong khi thông tin hữu ích nằm ở độ lệch cỡ $\varepsilon$ quanh 1, nên
sai số tương đối $\approx 1/\sqrt{\varepsilon T}$ — rất lớn. Ngược lại, Nyström (Williams & Seeger 2001) có sai số
bị chặn bởi đuôi phổ của $K$. Phổ suy giảm nhanh khi nhân trơn, nên Nyström tốt ở đây, và kém khi nhân gồ ghề.
Với hồi quy hạt nhân, $m \gtrsim d_{\text{eff}}(\lambda)\log n$ điểm mốc là đủ để không mất tốc độ học (Rudi,
Camoriano & Rosasco 2015), và có kết quả tương tự cho random features (Rudi & Rosasco 2017).

**Bằng chứng [Thực nghiệm nhỏ, seed 0, n = 5000]** — sai số tương đối của *phần hiệu chỉnh* trên tập kiểm tra so với
GRAFT chính xác (`experiments/round10_rf_check.py`):

| | elevators ($\alpha_{\max}=0.53$, $\bar K=0.86$) | nyc-taxi ($\alpha_{\max}=1097$, $\bar K=0.25$) |
|---|---|---|
| Chính xác (Cholesky) | 0 — 17 s | 0 — 9 s |
| Rừng ngẫu nhiên, 64 cây/bậc | 0.60 — 1 s | **0.05** — 1 s |
| Rừng ngẫu nhiên, 1024 cây/bậc | 0.32 — 19 s | **0.013** — 26 s |
| Nyström, m = 500 | **0.09** — 1 s | 0.51 — 1 s |
| Nyström, m = 2000 | **0.014** — 6 s | 0.19 — 3 s |

($\bar K$ là trung bình phần tử ngoài đường chéo của nhân đã chuẩn hoá.) Hai cách **bù nhau đúng như lý thuyết dự
đoán**.

**Đề xuất cụ thể.** Ước lượng $\bar K$ (hoặc $d_{\text{eff}}$) trên một mẫu con 500 điểm, rồi chọn Nyström khi nhân
trơn và rừng ngẫu nhiên khi nhân gồ ghề. Tốt hơn nữa: Nyström cho phần trơn cộng rừng ngẫu nhiên cho phần dư
$K-K_{\text{Nys}}$, nhưng điều này cần thêm lý thuyết. LOO cho cổng tính bằng ước lượng đường chéo ngẫu nhiên
(Bekas, Kokiopoulou & Saad 2007) hoặc thay bằng 5-fold cho $\lambda$ và $\gamma$.

### 3.3 ML-II nhẹ hơn

Gradient của ML-II hiện giữ mảng $d\times m\times m$ (≈ 7 GB với 419 đặc trưng). Tính gradient theo từng đặc trưng
một lần lượt đưa bộ nhớ về $O(m^2)$, không đổi kết quả. Ngoài ra nên nâng trần $\alpha$ (đang chặn ở $e^7$ trên
nyc-taxi) hoặc ghi rõ nó là một siêu tham số.

**Kiểm chứng.** (i) Trên 35 dataset × 5 seed, GRAFT-Fast so với GRAFT: chênh trung vị |rel| < 0.2% và không tệ
hơn có ý nghĩa (kiểm định không thua, biên 0.5%). (ii) Thời gian ≤ 3 lần CatBoost. (iii) Chạy với n = 50 000 trên các
dataset đủ lớn (Higgs, covertype, MiniBooNE, nyc-taxi) và xem lợi ích có tăng theo n không — GP thường hưởng lợi
từ n lớn hơn cây.

**Khả thi:** cao. **Rủi ro:** quy tắc chọn sai cách xấp xỉ trên các dataset trung gian; đo được ngay ở (i).

## 4. Hướng 2 — hình học nhân học cho phần dư bằng LOO-CV

**Vấn đề.** Hình học nhân ($\alpha_j$, $s^2_r$) hiện được học bằng ML-II trên *biến mục tiêu*, vì ML-II trên *phần
dư* sụp về nhân nhiễu trắng (`docs/graft_theory.md` mục 1.6). Hệ quả: nhân mô tả cấu trúc mà CatBoost **đã học
được**, không phải cấu trúc CatBoost **bỏ sót**. Trên 6/35 dataset cổng tắt ở mọi seed.

**Đề xuất.** Giữ ML-II trên $y$ làm điểm khởi đầu, rồi tối ưu tiếp một số ít tham số theo rủi ro LOO của chính phần
dư:
$$\mathcal L(\theta)=\sum_i \frac{\big(z_i-\mu_{-i}(\theta)\big)^2}{d_i},\qquad
z_i-\mu_{-i}=\frac{[A^{-1}z]_i}{[A^{-1}]_{ii}},\quad A=K_\theta+\lambda D .$$

**Cơ sở.**
* **[Đã chứng minh — Sundararajan & Keerthi 2001]** $\mathcal L$ và gradient của nó theo mọi siêu tham số có dạng
  đóng, $O(n^3)$ một lần cộng $O(n^2)$ mỗi tham số.
* **[Đã chứng minh — Bachoc 2013]** Khi mô hình hiệp phương sai sai (ở đây gần như chắc chắn: phần dư của CatBoost
  không phải một GP dừng), ước lượng theo CV bền hơn ML về rủi ro dự báo. ML tối ưu độ khớp với một mô hình sai; CV
  tối ưu trực tiếp sai số dự báo.
* **[Đã chứng minh — Mệnh đề 5 vòng 9]** Cổng $\gamma$ vẫn đảm bảo rủi ro LOO không tệ hơn CatBoost. Hướng này chỉ
  đổi *nhân* được đưa vào cổng.
* **[Phân tích lại]** Rủi ro LOO dự báo đúng thứ hạng lợi ích thật (Spearman 0.72 và 0.40, mục 1e), nên tối ưu nó là
  tối ưu đúng mục tiêu.

**Tránh quá khớp.** Tối ưu $d+R+2$ tham số trên phần dư gần nhiễu sẽ quá khớp. Đề xuất chỉ tối ưu một hệ số co giãn
chung cho $\alpha$ (giữ tỉ lệ giữa các đặc trưng từ ML-II), các trọng số bậc $s^2_r$ và $\lambda$: tổng cộng
$R+3 = 11$ tham số. Đánh giá $\mathcal L$ trên một nửa dữ liệu và kiểm lại trên nửa kia trước khi chấp nhận.

**Giả thuyết kiểm chứng [Giả thuyết].** Số dataset có $\gamma>0$ tăng, và lợi ích trung vị so với CatBoost tăng từ
−0.08% lên khoảng −0.3%. Cổng Wave 0: trên 6 dataset × 3 seed của vòng 9, trung vị tốt hơn GRAFT và không dataset nào
tệ hơn GRAFT quá 1%.

**Khả thi:** trung bình–cao, chừng 150 dòng code, thời gian ×1.5. **Rủi ro:** quá khớp; mặt cong của $\mathcal L$
nhiều cực trị địa phương.

## 5. Hướng 3 — GRAFT-BF: khớp đồng thời phần cây và phần trơn

**Vấn đề.** GRAFT là hậu xử lý: CatBoost học trước và dùng hàng trăm ngưỡng chia để xấp xỉ bậc thang cho phần trơn
(ví dụ xu hướng theo `total_amount`), rồi GP chỉ sửa phần còn lại. Năng lực của cây bị tiêu vào việc GP làm tốt hơn.

**Mô hình.** $y=t(x)+g(x)+\varepsilon$, $t$ là cây, $g\in\mathcal H_k$. Bài toán phạt
$\min_{t,g}\ \|y-t-g\|^2_{D^{-1}}+\lambda\|g\|^2_{\mathcal H_k}+\text{pen}(t)$.

**Thuật toán (backfitting trung thực).**
1. $g^{(0)}=0$.
2. Fit CatBoost với `baseline` $=\gamma\,\mu_{-i}(g^{(k)})$ — **giá trị dự báo bỏ-một của GP**, lấy dạng đóng theo
   Mệnh đề 4 vòng 9. Dùng dự báo trong mẫu thay cho bỏ-một sẽ làm phần dư bị thu nhỏ giả tạo (cùng lý do với Mệnh đề 2
   vòng 9).
3. Lấy phần dư chéo của CatBoost mới, fit lại GP và cổng như GRAFT, được $g^{(k+1)}$.
4. Lặp 2–3 vòng; GRAFT hiện tại chính là vòng đầu tiên.

**Cơ sở.**
* **[Đã chứng minh — Buja, Hastie & Tibshirani 1989]** Với hai bộ làm trơn tuyến tính $S_t$, $S_g$, backfitting hội
  tụ khi $\|S_tS_g\|<1$, và giới hạn là nghiệm của bài toán cộng tính chung. Boosting không tuyến tính, nên đây chỉ
  là lập luận dẫn đường, không phải chứng minh cho CatBoost.
* **[Đã chứng minh]** Vì GRAFT = vòng 1 và mỗi vòng có cổng LOO, rủi ro LOO trên tập huấn luyện không tăng qua các
  vòng nếu ta chỉ chấp nhận vòng mới khi nó giảm $\mathcal L$.

**Khác GPBoost ở đâu.** GPBoost (Sigrist 2022) xen kẽ ở mức *từng cây* và học tham số hiệp phương sai trong cùng hàm
mất mát, với nhân Matérn/hiệu ứng ngẫu nhiên và xấp xỉ Vecchia. GRAFT-BF xen kẽ ở mức *mô hình*, dùng phần dư chéo
và giá trị bỏ-một để tránh khớp quá, và giữ cổng đảm bảo về CatBoost. Đóng góp mới thật sự là hai điểm sau; phải
nói thẳng điều đó trong bài.

**Giả thuyết.** Lợi ích tăng trên các dataset có phần trơn mạnh (nyc-taxi, elevators, MiniBooNE, house_sales); gần
như không đổi ở nơi $\gamma=0$.

**Khả thi:** trung bình (CatBoost có sẵn `baseline` trong `Pool`). **Rủi ro:** trùng GPBoost; chi phí ×2–3 (nên làm
sau Hướng 1).

## 6. Hướng 4 — GRAFT cho mọi mô hình nền

**Lập luận [Đã chứng minh].** Mệnh đề 0, 2, 3, 4, 5 của vòng 9 không dùng tính chất riêng nào của CatBoost: chỉ cần
một mô hình nền $b$ có thể huấn luyện lại trên từng fold. Vậy GRAFT là một phép hiệu chỉnh **không phụ thuộc mô
hình nền**, có đảm bảo LOO không tệ hơn chính mô hình nền.

**Kiểm chứng.** GRAFT-LightGBM và GRAFT-XGBoost so với LightGBM, XGBoost trên 35 dataset; thêm GRAFT-MLP trên 14
dataset. **[Giả thuyết]** Mô hình nền càng yếu thì lợi ích càng lớn, vì phần dư còn nhiều cấu trúc hơn.

**Giá trị.** Biến kết quả từ "một biến thể CatBoost" thành "một phương pháp", điều mà hội nghị lớn thường đòi hỏi.
**Khả thi:** rất cao (thay `fit_catboost`). **Rủi ro:** điều này đã được biết rộng rãi cho stacking nói chung.

## 7. Hướng 5 — phân loại: Laplace đầy đủ

**Hiện tại.** Phân loại dùng một bước IRLS từ biên của CatBoost.

**Đề xuất.** Lặp Newton đến mode của hậu nghiệm Laplace với $b$ làm offset (Williams & Barber 1998).

**Cơ sở [Đã chứng minh].** Log-likelihood logistic lõm, prior Gauss lõm, nên hậu nghiệm log-lõm và có mode duy nhất;
Newton với tìm bước hội tụ toàn cục. Một bước IRLS hiện tại chính là bước Newton đầu tiên. Khi hiệu chỉnh lớn
(MiniBooNE −4.0%, $\gamma=0.84$), các bước sau có thể đổi kết quả đáng kể.

**Khả thi:** cao, mỗi bước thêm một lần phân tích $n\times n$ (rẻ nếu có Hướng 1). **Rủi ro:** lợi ích nhỏ; chỉ 9/21
dataset xác nhận là phân loại.

## 8. Đã cân nhắc và loại

* **Cổng cục bộ $\gamma(x)$.** Không có bằng chứng lợi ích tập trung theo vùng; nhiều tham số hơn trên phần dư gần
  nhiễu sẽ quá khớp. Cổng validation toàn cục còn không giúp (mục 1d).
* **Hiệu chỉnh bằng nhân lá của chính CatBoost.** Đã loại ở `docs/next_directions.md` (H3): phần hiệu chỉnh nằm
  trong không gian các lá mà boosting đã khớp.
* **Chưng cất GRAFT về một CatBoost** để dự báo nhanh: mất đúng tính trơn tạo ra lợi ích.

## 9. Thứ tự đề xuất và lý do

1. **Hướng 0** trước tiên, vì nó quyết định các hướng sau có đáng làm không; đặc biệt kiểm tra 2 (CatBoost nhiều
   ngưỡng trên nyc-taxi) chỉ mất vài phút.
2. **Hướng 1**, vì rẻ, rủi ro thấp, đã có bằng chứng cơ chế, và làm các hướng 2, 3, 5 rẻ đi nhiều lần.
3. **Hướng 2** cùng lúc với **Hướng 4** (rẻ).
4. **Hướng 3** chỉ khi Hướng 0 cho thấy GRAFT vẫn hơn GPBoost; nếu không, phần khác biệt của GRAFT-BF quá mỏng.
5. **Hướng 5** cuối cùng.

Mỗi hướng làm theo đúng quy trình vòng 9: kế hoạch và cổng commit trước, Wave 0 trên 6 dataset × 3 seed, rồi kiểm
định xác nhận trên dữ liệu chưa dùng.

## 10. Tái lập

```bash
export BENCH_DATA=/path/to/data
python experiments/round10_rf_check.py elevators 0
python experiments/round10_rf_check.py nyc-taxi-green-dec-2016 0
```

## Tài liệu dẫn

* Bachoc, F. (2013). Cross validation and maximum likelihood estimations of hyper-parameters of Gaussian processes
  with model misspecification. *Computational Statistics & Data Analysis* 66.
* Balog, M., Lakshminarayanan, B., Ghahramani, Z., Roy, D. M., Teh, Y. W. (2016). The Mondrian kernel. *UAI*.
* Bekas, C., Kokiopoulou, E., Saad, Y. (2007). An estimator for the diagonal of a matrix. *Applied Numerical
  Mathematics* 57.
* Breiman, L. (1996). Stacked regressions. *Machine Learning* 24.
* Buja, A., Hastie, T., Tibshirani, R. (1989). Linear smoothers and additive models. *Annals of Statistics* 17(2).
* Rahimi, A., Recht, B. (2007). Random features for large-scale kernel machines. *NeurIPS*.
* Rasmussen, C. E., Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
* Rudi, A., Camoriano, R., Rosasco, L. (2015). Less is more: Nyström computational regularization. *NeurIPS*.
* Rudi, A., Rosasco, L. (2017). Generalization properties of learning with random features. *NeurIPS*.
* Sigrist, F. (2022). Gaussian process boosting. *JMLR* 23 (arXiv:2004.02653).
* Sundararajan, S., Keerthi, S. S. (2001). Predictive approaches for choosing hyperparameters in Gaussian processes.
  *Neural Computation* 13(5).
* Williams, C. K. I., Barber, D. (1998). Bayesian classification with Gaussian processes. *IEEE TPAMI* 20(12).
* Williams, C. K. I., Seeger, M. (2001). Using the Nyström method to speed up kernel machines. *NeurIPS*.
