# Vòng 8 — ROF-GP: quá trình Gauss chính xác của một rừng cây ngẫu nhiên vô hạn trong không gian hạng

Viết và đẩy lên repo **trước khi chạy** bất kỳ thí nghiệm benchmark nào của vòng này. Mã: `rofgp/core.py`,
`experiments/round8_rof.py`, `experiments/round8_rof_stats.py`. Trước khi đẩy chỉ chạy một kiểm tra gradient
(sai khác số học/giải tích ≤ 2e-9) và một bài toy tổng hợp để đo thời gian; không chạy gì trên 14 bộ.

## 1. Vì sao đổi hướng

Long yêu cầu một hướng **khác hẳn**, không liên quan EGA. Các vòng 4–7 đều là chỉnh quanh cây tăng cường
(thêm cột, chỉnh lá, chỉnh ngưỡng). Vòng này đổi họ phương pháp: **suy luận Bayes chính xác bằng nhân
(kernel / quá trình Gauss)**, không có cây tham lam, không tăng cường, không dừng sớm.

Câu hỏi: tại sao nhân và mạng nơ-ron thua cây trên dữ liệu bảng? Grinsztajn và cộng sự (2022) chỉ ra ba
lý do: (i) hàm mục tiêu không trơn (có bậc, có ngưỡng), (ii) nhiều đặc trưng vô ích, (iii) phương pháp
"bất biến với phép quay" bị hại, còn cây thì gắn với trục và **bất biến với phép biến đổi đơn điệu từng
cột**. Nhân RBF trơn, quay được, nhạy với thang đo, nên vi phạm cả ba. Ý tưởng: xây một nhân thỏa đúng ba
tính chất của cây nhưng được suy luận Bayes chính xác thay vì tham lam.

## 2. Thuật toán

1. Ánh xạ hạng: u_j(x) = (#{X_ij < x_j} + #{X_ij ≤ x_j}) / (2n), tính trên tập train.
2. Nhân: z_j = exp(−α_j |u_j − v_j|),  k(u, v) = Σ_{r=0..R} s²_r · e_r(z_1, …, z_d) / C(d, r),
   với e_r là đa thức đối xứng sơ cấp bậc r (tính bằng đệ quy, O(n² d R)).
3. Siêu tham số (α_1..α_d, s²_0..s²_R, nhiễu) bằng cực đại hợp lý biên (type-II ML), gradient giải tích,
   L-BFGS-B, trên 1000 dòng train ngẫu nhiên. Sau đó trung bình hậu nghiệm dùng toàn bộ dòng train.
4. Phân loại: hồi quy trên nhãn ±1 (least-squares classification), dự đoán theo dấu.

Không có lưới chọn trên validation: validation không được dùng.

## 3. Cơ sở toán học

**Mệnh đề 1 (bất biến, chứng minh).** Gọi G là nhóm các ánh xạ x ↦ (g_1(x_1), …, g_d(x_d)) với mọi g_j
tăng ngặt. Nếu áp g ∈ G cho cả train và test thì mọi u_j không đổi, nên dự đoán của ROF-GP không đổi.
Ngược lại, ma trận hạng là bất biến cực đại: hai mẫu (không trùng giá trị) có cùng ma trận hạng khi và chỉ
khi tồn tại g ∈ G biến mẫu này thành mẫu kia (dựng g_j tuyến tính từng khúc nối các giá trị đã sắp xếp).
Vậy mọi thuật toán bất biến dưới G là hàm của hạng. Cây có tính chất này (gần đúng), RBF/SVM/MLP thì không.

*Chứng minh.* #{X_ij < x_j} và #{X_ij ≤ x_j} giữ nguyên khi áp cùng một hàm tăng ngặt g_j cho X_ij và x_j.
Phần ngược lại: nếu hai mẫu có cùng thứ tự trên cột j, nội suy tuyến tính từng khúc giữa các giá trị đã sắp
xếp cho một hàm tăng ngặt ánh xạ mẫu này sang mẫu kia. ∎

**Mệnh đề 2 (nhân = xác suất cùng lá của một cây bất biến ngẫu nhiên, chứng minh).** Xét cây "oblivious"
ngẫu nhiên trong không gian hạng: chọn bậc r, chọn ngẫu nhiên đều một tập S gồm r đặc trưng; với mỗi j ∈ S,
đặt N_j ~ Poisson(α_j) ngưỡng đều trên [0, 1]. Khi đó
P(u, v cùng lá | r) = e_r(z)/C(d, r), với z_j = exp(−α_j|u_j − v_j|).

*Chứng minh.* Với S cố định, các cột độc lập; trên cột j, u và v cùng ô khi không ngưỡng nào rơi giữa chúng,
xác suất E[(1 − |u_j − v_j|)^{N_j}] = exp(−α_j|u_j − v_j|) (hàm sinh của Poisson). Lấy trung bình đều trên các
tập S cỡ r cho e_r(z)/C(d, r). ∎

Hệ quả: k là hỗn hợp có trọng số dương của các nhân "cùng lá", mỗi nhân là ma trận Gram của các chỉ báo lá,
nên k nửa xác định dương với mọi α_j > 0. α_j → 0 nghĩa là cột j gần như không bao giờ bị chia, tức cột vô ích
bị tắt tự động (ARD).

**Mệnh đề 3 (giới hạn Bayes chính xác của rừng vô hạn, chứng minh).** Cho mỗi bậc r một rừng T cây độc lập như
trên, giá trị lá i.i.d. N(0, s²_r), và f_T(x) = T^{−1/2} Σ_t β_t(lá_t(x)). Hiệp phương sai của f_T đúng bằng k
với mọi T, và theo định lý giới hạn trung tâm đa chiều f_T hội tụ (theo phân phối hữu hạn chiều) tới GP(0, k).
Với nhiễu Gauss, hậu nghiệm của GP này có dạng đóng (hồi quy nhân). Vậy ROF-GP là phép trung bình Bayes chính
xác trên vô hạn cây oblivious ngẫu nhiên và giá trị lá của chúng; không có bước tham lam nào. ∎

**Mệnh đề 4 (tốc độ, trích dẫn, không mới).** Với R = 1, không gian RKHS của exp(−α|Δ|) trên [0, 1] tương đương
Sobolev H¹, nên với hàm cộng tính theo hạng, hồi quy nhân đạt tốc độ n^{−2/3} không phụ thuộc d (Stone 1985;
Raskutti–Wainwright–Yu 2012). Với R = d, RKHS là tích tensor H¹ (Sobolev hỗn hợp); tốc độ cỡ n^{−2/3} nhân với
lũy thừa log n (xem HAR 2024 cho lớp tương tự). Đây là kết quả đã biết, chỉ dùng để định vị.

**Điều chưa chứng minh (giả thuyết):** ROF-GP sẽ cạnh tranh được với CatBoost trên 14 bộ. Không có định lý nào
khẳng định điều này; cổng G3 kiểm tra nó.

## 4. Công trình trước (tìm kiếm có giới hạn, 15/12)

- Mondrian kernel (Balog và cộng sự, 2016): exp(−λ‖x − x'‖₁) là xác suất cùng ô của quá trình Mondrian, dùng
  xấp xỉ đặc trưng ngẫu nhiên, trên không gian gốc, một bậc duy nhất. ROF-GP bậc R = d, α đều, không gian gốc
  gần trùng với nó. **Đây là công trình gần nhất.**
- Random partition / Random Forest kernel (Davies & Ghahramani 2014); RKHS của rừng (arXiv 2512.00397).
- NTK của tập cây mềm, kể cả oblivious và gắn trục (Kanoh & Sugiyama, ICLR 2022, ICML 2024).
- HAR — Highly Adaptive Ridge (arXiv 2410.02680) và HA-PCR (2602.10613): nhân chỉ báo góc một phía trên các
  nút dữ liệu, mọi bậc trọng số bằng nhau; thua boosting trên UCI ở bài sau.
- Additive GP (Duvenaud 2011; Lu và cộng sự 2022): trọng số theo bậc tương tác bằng Newton–Girard.

Phần mới có thể có: (i) đặt nhân trong không gian hạng với Mệnh đề 1, (ii) trọng số theo bậc tương tác học bằng
ML-II, (iii) α_j theo từng cột với diễn giải "số lần chia Poisson", (iv) đánh giá với GBDT trên benchmark
Grinsztajn. Tính mới ở mức **vừa đến thấp**; giá trị nằm ở kết quả thực nghiệm nếu có.

## 5. Wave 0 và cổng (đặt trước khi chạy)

14 bộ × seed 0–2, chia v1.0, fit trên train, đo test. Bốn nhánh cùng bộ máy GP: ROF (hạng, R = 8), RAW (không
gian gốc min-max, R = 8), ADD (hạng, R = 1), RBF (ARD bình phương mũ trên đặc trưng chuẩn hóa). Đối chiếu
với các baseline chính thức của benchmark (CatBoost, XGBoost, RF, SVM, MLP; cùng seed 0–2).
Đơn vị kiểm định: r_d = trung bình theo seed của (sai số ROF / sai số đối chứng − 1) trên mỗi bộ.

- **G1 (cơ chế: nhân kiểu cây tốt hơn nhân trơn):** ROF tốt hơn RBF trên ≥ 10/14 bộ, trung bình r ≤ −5%,
  Wilcoxon một phía p < 0.05.
- **G2 (không gian hạng có ích):** ROF tốt hơn RAW trên ≥ 9/14 bộ, trung bình r ≤ −2%.
- **G3 ("chạy tốt"):** ROF so với CatBoost chính thức: trung bình r ≤ +3% và tốt hơn trên ≥ 5/14 bộ.

Luật dừng: nếu G3 trượt, báo cáo âm tính về khả năng cạnh tranh; không mở thêm đợt tinh chỉnh khi Long
chưa đồng ý. Nếu G1 trượt, bỏ khẳng định về cơ chế.

Kỳ vọng trước (ước lượng của tôi): G1 đạt ~65%, G2 ~55%, G3 ~10%. Nhân thường thua GBDT trên các bộ có biên
sắc (electricity, house_16H, Bike); tôi kỳ vọng ROF thu hẹp khoảng cách so với SVM/RBF hơn là vượt CatBoost.
