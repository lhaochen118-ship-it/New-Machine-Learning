# Vòng 7: RFA (thêm cột "phần dư có điều kiện" cho cây). Lý thuyết và kế hoạch Wave 0, đăng ký trước

*Viết và đẩy lên **trước** mọi lần chạy RFA (cả dữ liệu tổng hợp lẫn benchmark). Loại trừ: CSAK, QSA,
Evidence Trees, SEB, PST, EGA và mọi mở rộng của EGA, MCX, WOS, SMO, BLD, WPL.*

## 1. Cách tìm hướng (học từ EGA)

EGA thành công vì: (i) chỉ ra một giới hạn **biểu diễn** của cây theo trục (biên xiên), có chứng minh
chi phí; (ii) có một đối tượng toán đo được trên dữ liệu (EGOP) chỉ ra hướng sửa; (iii) sửa bằng cách
thêm cột, nên lớp hàm cũ vẫn nằm trong lớp mới. Vòng 6 cho thêm một bài học: học phần dư của CatBoost
không thấy được dư địa này; phải *fit lại với biểu diễn mới*.

EGA dùng thông tin từ **hàm mục tiêu** (gradient của mô hình mồi) và chỉ cho hướng **tuyến tính**.
Có một nguồn hình học khác mà EGA không dùng: **quan hệ giữa các đặc trưng với nhau**. Dữ liệu bảng
thường có đặc trưng phụ thuộc phi tuyến vào nhau (tín hiệu điều khiển máy bay trong elevators,
Ailerons; tổng và trung bình theo hộ trong houses; các bộ đếm hệ thống trong cpu_act). Khi đầu ra phụ
thuộc vào **độ lệch** của một đặc trưng so với mức "bình thường" theo các đặc trưng còn lại (ví dụ: tải
CPU *cao hơn mức dự kiến* với số tiến trình hiện có), biên quyết định là một **đường cong** w = m(z) +
c. Cây theo trục phải xếp bậc thang dọc đường cong đó, và EGA (chỉ có hướng thẳng) không sửa được.

## 2. Thuật toán RFA

Với mỗi đặc trưng j có ≥ 10 giá trị khác nhau:
1. Ước lượng m_j(x_{−j}) ≈ E[x_j | x_{−j}] bằng một CatBoost nhỏ (200 vòng, depth 4), **không dùng y**.
2. Thêm cột r_j = x_j − m_j(x_{−j}), "phần mới" (innovation) của x_j so với các đặc trưng khác.
   Hàng train nhận phần dư out-of-fold (cross-fit 5 fold); hàng mới dùng trung bình 5 mô hình fold.
3. Fit mô hình cây (CatBoost) trên [x, r].

Đặc điểm: không dùng nhãn (có thể dùng cả dữ liệu không nhãn), không phụ thuộc mô hình mồi, chi phí
p mô hình nhỏ.

## 3. Lý thuyết

**Mệnh đề 1 (chi phí của biên cong với cây theo trục).** Cho (z, w) có mật độ ≥ ρ₀ > 0 trên [0,1]²,
f(z, w) = 1{w > m(z)}, với m tăng và m′ ≥ a > 0 trên một đoạn z ∈ I dài ℓ, đồ thị nằm trong hình
vuông. Mọi hàm hằng từng mảnh trên phân hoạch thành N hình chữ nhật song song trục có
‖f̂ − f‖²_{L²(ρ)} ≥ ρ₀ a ℓ² / (4N). Với cột r = w − m(z), một lần chia (2 lá) cho sai số 0.

*Chứng minh.* Xét hình chữ nhật R mà đồ thị đi qua, gọi ℓ_R là độ dài hình chiếu lên trục z của phần đồ
thị trong R, trên [z₀, z₀ + ℓ_R]. R lồi, song song trục và chứa đoạn đồ thị đó nên chứa hộp bao của đoạn.
Trong hộp bao, diện tích phía dưới đồ thị là ∫(m(z) − m(z₀))dz ≥ ∫ a(z − z₀)dz = aℓ_R²/2, phía trên là
∫(m(z₀+ℓ_R) − m(z))dz ≥ aℓ_R²/2. Với mọi hằng c trên R, sai số ≥ ρ₀(aℓ_R²/2)(c² + (1−c)²) ≥ ρ₀aℓ_R²/4.
Các hình chiếu phủ I nên Σℓ_R ≥ ℓ, có ≤ N hạng tử, Cauchy–Schwarz cho Σℓ_R² ≥ ℓ²/N. ∎
(Mệnh đề 1 của EGA là trường hợp m tuyến tính. Ở đây m cong nên không hướng tuyến tính nào, kể cả
hướng EGA, làm biên thành theo trục.)

**Mệnh đề 2 (sai số khi m phải ước lượng).** Nếu sup|m̂ − m| ≤ δ và mật độ có điều kiện của w theo z
bị chặn bởi p̄, thì quy tắc 1{r̂ > 0} sai trên một tập xác suất ≤ 2p̄δ. Vậy với 2 lá, RFA đạt sai số
O(δ), trong khi cây theo trục cần N ≳ ρ₀aℓ²/(4ε) lá để đạt sai số ε.

**Mệnh đề 3 (phần dư là innovation).** Nếu w = m(z) + ε với E[ε | z] = 0 thì E[w | z] = m(z), nên phần dư
quần thể đúng bằng ε. Khi đặc trưng sinh theo mô hình nhiễu cộng (additive noise model), r_j khôi phục
đúng nhiễu cấu trúc.

**Mệnh đề 4 (không làm hẹp lớp hàm; không rò rỉ).** Lớp cây trên [x, r] chứa lớp cây trên x. Vì r trên
hàng train là out-of-fold, phân phối của r trên train và trên test như nhau (sai khác chỉ do trung bình
5 mô hình fold), nên mô hình không học được "phần dư nhỏ giả tạo" trên train. Cái giá là thêm p cột ứng
viên, tức độ lạc quan khi chọn split tăng từ cỡ log p lên log 2p.

**Dự đoán kiểm được.** (a) Trên dữ liệu tổng hợp có tín hiệu nằm ở innovation, RFA giảm sai số mạnh;
trên dữ liệu tổng hợp mà y chỉ phụ thuộc x gốc, RFA gần như không hại. (b) Trên dữ liệu thật, RFA có ích
khi các cột r được mô hình dùng nhiều. (c) RFA phải tốt hơn đối chứng PRED (thêm chính m_j thay vì r_j:
cùng thông tin phi tuyến nhưng sai hình học), nếu không thì lợi ích không đến từ cơ chế đã nêu.

## 4. Prior art đã kiểm

Không tìm thấy công trình dùng phần dư có điều kiện phi tuyến của từng đặc trưng (theo các đặc trưng
khác) làm cột thêm cho cây để dự đoán. Gần nhất: Rotation Forest và phép quay (tuyến tính, không có
điều kiện), EGA (dùng y, tuyến tính), "feature importance by decorrelation" (Gerstorfer và cộng sự,
Data Science Journal 2023: khử tương quan để đo tầm quan trọng, không để dự đoán), các tác vụ tự giám
sát dạng đoán đặc trưng bị che (VIME, NeurIPS 2020: dùng để học biểu diễn mạng nơ-ron, không đưa phần
dư vào cây), knockoffs / conditional permutation (để kiểm định). Tìm kiếm còn hạn chế (vài truy vấn),
nên cần kiểm kỹ hơn nếu đi tiếp.

## 5. Wave 0 (cố định trước khi chạy)

`experiments/round7_rfa.py`. Mọi nhánh dùng chung một cấu hình CatBoost (lr 0.1, depth 6, l2 3, 1000
vòng, early stopping trên 15% train bên trong, patience 30).
Nhánh: **CB** (gốc), **RFA** (phần dư phi tuyến), **LIN** (phần dư hồi quy ridge tuyến tính: đối chứng
"chỉ là cột xiên tuyến tính"), **PRED** (thêm m_j thay vì r_j: đối chứng cơ chế).

- Tổng hợp: z ~ U[−1,1]⁴, w = sin(2.5 z₁) + z₂² + 0.3ε, ε ~ N(0,1); S1: y = tanh(4·0.3ε) + 0.5z₃ +
  nhiễu 0.2 (tín hiệu nằm ở innovation); S0: y = tanh(2w) + 0.5z₃ + nhiễu (không có). n = 3000, 3 seed,
  sai số = MSE test so với hàm thật, chia cho phương sai.
- Benchmark: 14 bộ × seed 0–2, split v1.0, fit trên train, đánh giá trên test. Sai số chính:
  1 − accuracy / 1 − R²; phụ: log loss / RMSE. r_d = trung bình theo seed của sai số nhánh / sai số CB − 1.

**Cổng.**
- **G3 (tổng hợp, chạy trước):** S1: RFA giảm sai số ≥ 30% so với CB; S0: RFA không tăng quá +2%.
  Trượt ⇒ dừng, không chạy benchmark.
- **G1 (hiệu ứng):** RFA so với CB: r trung bình ≤ −1%, tốt hơn ≥ 9/14 bộ, Wilcoxon một phía p < 0.05.
- **G2 (cơ chế):** RFA so với PRED: r trung bình ≤ −0.5% và tốt hơn ≥ 8/14 bộ.
- Chỉ báo cáo: LIN so với CB, RFA so với LIN, tương quan giữa tỉ lệ importance của cột r và lợi ích,
  so sánh mô tả với EGA đã lưu.

**Quyết định.** G1 trượt ⇒ dừng RFA, ghi kết quả âm. G1 đạt, G2 trượt ⇒ lợi ích có thật nhưng không
phải do cơ chế đã nêu; ghi rõ, không gọi là RFA. G1 và G2 đạt ⇒ Wave 1: chạy đúng giao thức benchmark
(8 cấu hình, 5 seed, `python -m benchmark.evaluate`), so với EGA, và thử RFA + EGA.

**Kỳ vọng nói trước.** Lợi ích lớn nếu có sẽ ở elevators, Ailerons, cpu_act, houses (đặc trưng phụ
thuộc chặt vào nhau); gần 0 ở credit, eye_movements. Tôi đánh giá khả năng G1 đạt khoảng 30%.

## Phụ lục 1 (viết sau khi thấy kết quả tổng hợp, trước khi chạy S0b và benchmark)

**G3 như đã viết: TRƯỢT.** S1: RFA −63% (đạt). S0: RFA +39.9% (trượt; LIN +30.1%, PRED +44.4%).

Nhìn số tuyệt đối: ở S0, CB gần như hoàn hảo (sai số 0.0018–0.0027 phương sai), RFA tăng thêm khoảng
0.0005 phương sai (R² từ 0.9977 xuống 0.9969). Cổng tương đối được đặt trên một mẫu số gần 0 nên quá
nhạy; đó là lỗi thiết kế cổng của tôi. Tuy vậy, hiện tượng là thật và cả ba nhánh thêm cột đều bị: cây
tham lam đôi khi chọn cột thay thế tương quan (r_w thay vì w), nên mệnh đề 4 ("không làm hẹp lớp hàm")
**không** có nghĩa là "không hại" với cây tham lam.

Thay đổi (ghi rõ là sửa sau khi thấy kết quả): thêm **S0b** = S0 nhưng nhiễu sd 1.0 thay 0.2 (nên CB có
sai số đáng kể), 3 seed, chạy mới. **G3b:** RFA trên S0b không tăng sai số quá +2% so với CB. Nếu G3b
trượt ⇒ dừng như kế hoạch gốc. Nếu đạt ⇒ chạy benchmark như §5, với nhãn "sau phụ lục 1"; kết luận
G3 gốc vẫn ghi là trượt. G1, G2 giữ nguyên.
