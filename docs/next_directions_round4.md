# Vòng 4, nhánh song song: thêm hướng phát triển (ngoài SEB và PST)

*2026-12-14. Tài liệu chọn hướng, viết trong lúc SEB (`docs/seb_wave0_plan.md`) và PST
(`docs/pst_plan.md`) đang chạy Wave 0. Không đụng vào mã hay kết quả của hai nhánh đó. Mọi số liệu
dưới đây là **kiểm tra nhanh cơ chế**, không phải benchmark, và chưa so với CatBoost.*

Ký hiệu: **[Đã chứng minh]**, **[Thực nghiệm nhỏ]** (kiểm tra nhanh, không có ý nghĩa thống kê),
**[Giả thuyết]**.

## 0. Tóm tắt

| hạng | hướng | cơ sở | prior art | kiểm tra nhanh | khuyến nghị |
|---|---|---|---|---|---|
| **1** | **EGA**: thêm k đặc trưng chiếu theo hướng riêng của EGOP vào GBDT | không gian con hoạt động; chặn dưới số lá cho hàm ridge xiên | **gần JARF (ICLR 2026)**, khác ở chỗ *thêm* thay vì *thay*, và dùng chính GBDT làm mô hình mồi | qua cả 3 cổng đặt trước: 7/7 bộ thật tốt hơn, trung bình −4%, pol −15%, elevators −7.6%; thắng đối chứng hướng ngẫu nhiên 6/7 | **làm Wave 0 trên CatBoost** |
| 2 | MCX: tự chọn ràng buộc đơn điệu bằng cross-fitting | bổ đề co của phép chiếu lên nón lồi | ràng buộc đơn điệu đã có trong mọi GBDT; chọn tự động thì chưa thấy nghiên cứu riêng, nhưng tính mới thấp | chưa chạy | để sau |
| 3 | WOS: co hệ số Walsh của bảng lá cây đối xứng theo bậc tương tác | tổng quát hoá chính xác L2 của CatBoost; rủi ro Bayes của co đồng nhất | chưa thấy công bố dạng này | **trượt 2/3 cổng**: cơ chế đúng ở độ sâu cố định, nhưng tune độ sâu đã hấp thụ gần hết lợi ích | gác lại |
| — | 5 hướng khác | | đã công bố, hoặc trần lợi ích đã đo ở vòng 3 | | loại |

Và một phát hiện về **vệ sinh benchmark** (§1), nên xử lý trước mọi so sánh tiếp theo.

## 1. Chẩn đoán: chỗ rừng ngẫu nhiên thắng CatBoost phần lớn là do dữ liệu

`next_directions.md` §1 coi eye_movements, wine_quality và cpu_act là "chỗ duy nhất có bằng chứng
rằng GBDT mạnh nhất bỏ sót cấu trúc". SEB và PST đều chọn trước 3 bộ này cho Wave 0. Kiểm tra dữ
liệu gốc (cùng quy tắc chia 5000/2500/5000, seed 0):

| bộ | hàng test có X **trùng hệt** một hàng train | hàng trùng trong toàn bộ |
|---|---|---|
| **wine_quality** | **23.6%** | 18.1% |
| Bike_Sharing_Demand | 1.3% | 2.3% |
| diamonds | 1.1% | 6.0% |
| MagicTelescope | 0.8% | 0.9% |
| 10 bộ còn lại | ≤ 0.2% | ≤ 0.3% |

- **wine_quality:** gần một phần tư điểm test có bản sao chính xác trong train. RandomForest và
  ExtraTrees với min_samples_leaf = 1 (cấu hình được chọn) nhớ đúng nhãn của bản sao, còn GBDT với
  min leaf 20 và learning rate nhỏ thì không. **[Thực nghiệm nhỏ]**
- **eye_movements:** cột đầu `lineNo` là chỉ số thứ tự. Đoán nhãn test bằng nhãn của hàng train có
  `lineNo` gần nhất cho **độ chính xác 74%**, so với 51% của lớp đa số (1521 hàng test). Nhãn tự tương quan theo một
  cột định danh, và cây sâu với lá 1 mẫu khai thác được điều đó. **[Thực nghiệm nhỏ]**
- Chỉ còn cpu_act (ExtraTrees hơn CatBoost 1.9%) là chưa có giải thích kiểu này.

**Hệ quả.** Lợi thế của rừng trên 2/3 bộ này là ghi nhớ, không phải cấu trúc mà GBDT bỏ sót.
Không nên thiết kế thuật toán để "đuổi" chỗ đó. Với các vòng sau, đề xuất báo cáo thêm một phân
tích độ nhạy: wine_quality đã khử trùng lặp, và eye_movements bỏ `lineNo` (hoặc chia theo nhóm).
Tài liệu này không đổi gì trong kế hoạch của SEB và PST.

Mã: `experiments/round4_data_checks.py`, kết quả ở `results/round4_directions/data_checks.txt`.

## 2. Hạng 1. EGA: GBDT với đặc trưng tăng cường theo EGOP

### Điểm yếu nhắm tới

Cây chỉ cắt song song trục. Khi hàm mục tiêu thay đổi trơn theo một hướng **xiên**, cây phải xếp
bậc thang theo nhiều trục cùng lúc. Grinsztajn et al. (2022) cho thấy cây *được lợi* từ việc không
bất biến với phép xoay, vì phần lớn đặc trưng bảng có nghĩa riêng. Vì vậy cách an toàn là **thêm**
vài hướng xiên tốt, không xoay toàn bộ dữ liệu.

### Cơ chế

1. Fit mô hình mồi (chính GBDT đã tune) trên train.
2. Tính ma trận tích ngoài gradient kỳ vọng (EGOP) trên ≤ 2000 điểm train, trong toạ độ đã chuẩn
   hoá: M = E[∇f(x) ∇f(x)ᵀ]. Cây phẳng hầu khắp nơi, nên dùng sai phân trung tâm với bước
   h = 0.25 độ lệch chuẩn. Đó chính là độ dốc của mô hình đã làm trơn ở thang lấy mẫu, nối với vòng 3c.
3. Lấy k = 3 vector riêng lớn nhất V_k, thêm cột X V_k, rồi fit lại GBDT với cùng lưới tune.

Chi phí: khoảng 2× thời gian tune, cộng 2p lần dự đoán trên 2000 điểm.

### Toán học

- **[Đã chứng minh] Mệnh đề A, khôi phục không gian con.** Nếu f(x) = g(Aᵀx) với A ∈ R^{p×k} thì
  ∇f = A ∇g(Aᵀx), nên M = A E[∇g∇gᵀ] Aᵀ. Ảnh của M nằm trong span(A), và bằng span(A) khi
  E[∇g∇gᵀ] khả nghịch. Đây là kết quả về không gian con hoạt động (active subspace) và EGOP của
  Trivedi et al. (2014), ở đây áp dụng cho mô hình mồi.
- **[Đã chứng minh, cho sai số sup] Mệnh đề B, cây trục tốn số lá theo hàm mũ.** Cho
  f(x) = g(aᵀx), g có đạo hàm |g'| ≥ c > 0 trên một vùng R thể tích V > 0, và a có s toạ độ khác
  không, mỗi |a_j| ≥ α. Trên một hộp song song trục có cạnh h_j, aᵀx biến thiên Σ|a_j| h_j, nên
  sai số sup của một hằng số trên hộp ≥ (c/2) Σ_j |a_j| h_j. Muốn sai số sup ≤ ε trên R thì mỗi
  h_j ≤ 2ε/(cα) theo s toạ độ đó, nên số hộp ≥ V'·(cα/2ε)^s, với V' là thể tích hình chiếu của R
  lên s toạ độ. Với đặc trưng tăng cường z = aᵀx, một cây trên z cần O(1/ε) lá. Khoảng cách là
  hàm mũ theo s, số toạ độ mà hướng xiên đi qua.
- **[Đã chứng minh] Mệnh đề C, không hẹp lớp hàm.** Lớp cây trên [X, X V_k] chứa lớp cây trên X.
  Với lựa chọn trên validation, rủi ro tệ nhất là sai số của chính việc chọn. Đây là khác biệt lý
  thuyết so với JARF, vốn *thay* X bằng X Ĥ: thay có thể làm mất các đặc trưng có nghĩa riêng mà
  Grinsztajn chỉ ra là quan trọng.

### Prior art (nói thẳng)

| công trình | làm gì | khác EGA ở đâu |
|---|---|---|
| **JARF**, Jacobian Aligned Random Forests (arXiv 2512.08306, ICLR 2026) | EJOP/EGOP từ mô hình mồi (RF 50 cây), sai phân trung tâm, rồi *thay* X bằng X Ĥ; thử với RF và **XGBoost**, báo cáo lợi ích so với XGB | gần nhất. EGA *thêm* k hướng thay vì xoay toàn bộ, dùng chính GBDT làm mồi, thử trên CatBoost và benchmark Grinsztajn, và có đối chứng hướng ngẫu nhiên |
| xRFM (Beaglehole et al., ICLR 2026) | AGOP để chọn hướng chia cây và để học metric cho kernel ở lá | không đưa đặc trưng AGOP vào GBDT |
| Recursive Feature Machines (Radhakrishnan et al., Science 2024) | lặp kernel + AGOP | kernel, không phải cây |
| Rotation Forest, SPORF, Canonical Correlation Forests, cây xiên cho boosting (Gabidolla, CVPR 2022) | hướng xiên không giám sát, ngẫu nhiên, hoặc tối ưu trong từng nút | không dùng EGOP của một mô hình đã fit |
| SIR, SAVE, active subspaces | ước lượng không gian con giám sát | không gắn với GBDT |

**Kết luận về tính mới:** ý tưởng lõi (EGOP từ mô hình mồi để tiền điều kiện cây) đã được JARF công
bố. EGA là một biến thể gia tăng: thêm thay vì thay, mồi là chính GBDT, kiểm tra trên CatBoost. Nếu
thành công, đóng góp là đo lường cẩn thận và chẩn đoán "khi nào giúp", không phải phát minh.

### Kiểm tra nhanh **[Thực nghiệm nhỏ]**

`experiments/round4_egop_sanity.py` và `round4_egop_placebo.py`; kết quả ở
`results/round4_directions/`. Động cơ là một booster cây đối xứng viết bằng numpy (64 bin, Newton,
lr 0.1, tune độ sâu 4 hoặc 6, λ = 3, early stopping trên validation), vì môi trường này không có
LightGBM hay CatBoost. **Booster này yếu hơn CatBoost**, nên số liệu chỉ cho biết cơ chế có tác dụng
trên cây đối xứng, chưa cho biết có vượt CatBoost không. Bảy bộ hồi quy Grinsztajn (bản `reg_num`),
y chuẩn hoá, seed 0 và 1. Cổng ghi trước khi chạy:

- **E1** (tổng hợp): hàm ridge xiên, AUG/PLAIN ≤ 0.90. **Kết quả 0.72, ĐẠT.**
- **E2** (7 bộ thật): AUG tốt hơn trên ≥ 5/7 và tỉ lệ trung bình ≤ 0.99. **Kết quả 7/7, 0.960, ĐẠT.**
- **Đối chứng** (đặt trước khi chạy đối chứng): thay V_k bằng 3 hướng trực chuẩn ngẫu nhiên; EGOP
  phải tốt hơn ngẫu nhiên trên ≥ 5/7. **Kết quả 6/7, ĐẠT.**

| bộ | PLAIN | ngẫu nhiên (tỉ lệ) | **EGA (tỉ lệ)** |
|---|---|---|---|
| pol | 0.1394 | 1.002 | **0.848** |
| elevators | 0.3456 | 0.998 | **0.924** |
| house_16H | 0.7691 | 0.987 | **0.975** |
| cpu_act | 0.1261 | 1.003 | **0.981** |
| houses | 0.4163 | 1.007 | **0.994** |
| wine_quality | 0.7230 | 0.988 | 0.996 |
| Ailerons | 0.3939 | 1.002 | **0.998** |

(RMSE trên y chuẩn hoá, trung bình 2 seed.)

Ba quan sát:

1. Lợi ích lớn nhất rơi đúng vào các bộ mà làm trơn điểm cắt giúp nhiều nhất ở vòng 3c–3e (pol,
   elevators, house_16H). **[Giả thuyết]** Một phần cái mà làm trơn "sửa" là cấu trúc xiên bị cây
   trục biến thành bậc thang. Dự đoán kiểm chứng được: sau khi thêm EGA, lợi ích của làm trơn trên
   các bộ đó phải giảm.
2. Trên pol, vector riêng đầu gần như song song trục, nên lợi ích đến từ hướng thứ 2 và 3.
   "Độ xiên của v₁" không đủ để dự đoán lợi ích; cần nhìn cả không gian con top-k.
3. Hướng ngẫu nhiên gần như không làm gì (0.987–1.007), nên thêm cột tự nó không hại đáng kể. Điều
   này khớp mệnh đề C.

### Wave 0 đề xuất (chưa chạy; cần LightGBM và CatBoost trong môi trường)

- **Phương pháp.** EGA-CatBoost: mồi là CatBoost đã tune với 8 cấu hình của vòng 3b; EGOP từ sai
  phân của đầu ra thô (log-odds với phân loại); k = 3; fit lại với cùng 8 cấu hình.
  - Đối chứng: RAND-CatBoost, 3 hướng ngẫu nhiên.
  - Tham khảo: EGA-LightGBM, và JARF-CatBoost (thay X bằng X Ĥ) để tách hiệu ứng "thêm" và "thay".
- **Dữ liệu.** Đủ 14 bộ của vòng 3b, cùng split, seed 0–2, vì phương pháp rẻ. Báo cáo thêm phân
  tích độ nhạy ở §1 (wine_quality khử trùng lặp, eye_movements bỏ `lineNo`).
- **Cổng.** r = điểm EGA-CatBoost / điểm CatBoost − 1, theo bộ.
  - **G1, vượt CatBoost:** r < 0 trên ≥ 9/14 bộ, và Wilcoxon một phía p < 0.05.
  - **G2, đúng cơ chế:** EGA tốt hơn RAND trên ≥ 9/14 bộ.
  - **G3, chi phí:** thời gian tune trung vị ≤ 3× CatBoost.
  - **G4, đúng đắn:** với k = 0, mã tái tạo đúng CatBoost của vòng 3b (sai khác trong mức nhiễu luồng
    0.03% đã đo ở vòng 3d).
- **Quyết định.** Đạt cả bốn: so với 5 baseline mạnh và S-CatBoost theo quy tắc vòng 3b, rồi thử
  kết hợp EGA + làm trơn (kiểm tra dự đoán ở quan sát 1). G1 trượt nhưng G2 đạt: EGA chỉ là cải
  tiến cho booster yếu; báo cáo như vậy và dừng. G2 trượt: dừng.
- **Kỳ vọng thành thật.** CatBoost mạnh hơn nhiều so với booster numpy, nên lợi ích sẽ nhỏ hơn
  −4%. Nếu nó chỉ còn ở pol và elevators thì G1 (9/14) sẽ trượt.

## 3. Hạng 2. MCX: tự chọn ràng buộc đơn điệu bằng cross-fitting

**Điểm yếu nhắm tới.** Nhiều đặc trưng bảng có quan hệ đơn điệu với mục tiêu (carat trong diamonds,
thu nhập trong houses). GBDT hỗ trợ ràng buộc đơn điệu, nhưng chỉ khi người dùng khai báo.

**Cơ chế.** Với mỗi đặc trưng j, trên các fold cross-fitting, ước lượng dấu của phụ thuộc riêng
phần (partial dependence) và kiểm định tính đơn điệu. Ràng buộc chỉ những đặc trưng mà (a) dấu nhất
quán trên mọi fold và (b) fit có ràng buộc không làm tăng loss validation quá một ngưỡng đặt trước.

**Toán học.** **[Đã chứng minh] Bổ đề co.** Cho L là không gian con (hàm hằng từng mảnh trên một
phân hoạch cố định), K ⊂ L là nón lồi đóng (các hàm đơn điệu theo x_j trên phân hoạch đó) và f ∈ K.
Khi đó với *mọi* y, ‖Π_K(y) − f‖ ≤ ‖Π_L(y) − f‖. Chứng minh: Π_K(y) = Π_K(Π_L y) vì K ⊂ L, và
phép chiếu lên tập lồi không giãn, với f = Π_K(f). Vậy ràng buộc *đúng* không bao giờ làm tăng sai
số ước lượng trên một phân hoạch cố định; rủi ro chỉ đến từ ràng buộc *sai*, và cross-fitting nhắm
vào đúng rủi ro đó. Giới hạn: boosting không phải một phép chiếu, nên đây là lập luận cho từng cây.

**Prior art.** Ràng buộc đơn điệu có sẵn trong XGBoost, LightGBM, CatBoost. Kiểm định đơn điệu
(Ghosal, Sen & van der Vaart 2000; Chetverikov 2019). Phạt tách đơn điệu theo độ sâu (bài
arXiv 2011.00986), nơi người phân tích vẫn tự chọn đặc trưng. Chưa thấy nghiên cứu riêng về chọn
tự động, nhưng đây gần với thực hành thông thường. **Tính mới thấp.**

**Chi phí.** Khoảng (p + 2) lần fit nếu chọn tham lam, hoặc 3 lần nếu ràng buộc cùng lúc mọi đặc
trưng qua (a).

**Kiểm tra rẻ (chưa chạy).** Trên houses, diamonds, california, Bike_Sharing_Demand và
wine_quality, cổng: MCX-CatBoost tốt hơn CatBoost trên ≥ 4/5, và không tệ hơn quá 0.2% trên bộ nào.
**[Giả thuyết]** Lợi ích lớn nhất ở n nhỏ; với n = 5000 có thể gần 0.

## 4. Hạng 3. WOS: co hệ số Walsh theo bậc tương tác (gác lại)

### Cơ chế

Một cây đối xứng độ sâu d là một bảng 2^d ô, tức một thiết kế giai thừa đầy đủ trên d phép tách nhị
phân. Viết bảng lá trong cơ sở Walsh: w(c) = Σ_S β_S χ_S(c), với χ_S(c) = ∏_{j∈S} c_j. Gọi k(S) là
số **đặc trưng khác nhau** trong các phép tách thuộc S. Hai phép tách trên cùng một đặc trưng tạo
một hiệu ứng chính, không phải tương tác. WOS đặt tiên nghiệm β_S ~ N(0, ρ^{k(S)}/(λ 2^d)), nên lá
MAP là β = −(ΦᵀHΦ + Λ)⁻¹ΦᵀG với Λ_S = λ 2^d ρ^{−k(S)}.

### Toán học

- **[Đã chứng minh] Tổng quát hoá chính xác.** Theo Parseval, Σ_c w_c² = 2^d Σ_S β_S², nên phạt L2
  trên lá của CatBoost và XGBoost chính là tiên nghiệm đẳng hướng trên mọi hệ số Walsh, bất kể bậc.
  ρ = 1 cho lại đúng w = −G/(H+λ) (kiểm tra số: sai khác 1e-16).
- **[Đã chứng minh] Chi phí.** (ΦᵀHΦ)_{S,T} = ĥ(S ⊕ T), với ĥ = ΦᵀH là một phép biến đổi Walsh.
  Ma trận dựng trong O(4^d), giải trong O(8^d); với d = 8 mất vài mili giây mỗi cây.
- **[Đã chứng minh] Rủi ro của co đồng nhất.** Trong mô hình chuỗi Gauss β̂_S = β_S + ξ_S,
  Var ξ = v, Var β_S = a_{k(S)}, hệ số co tối ưu theo bậc là f_k = a_k/(a_k+v). Hệ số đồng nhất tốt
  nhất f̄ chịu thêm rủi ro Σ_k N_k (a_k+v)(f̄ − f_k)², với N_k = số hệ số bậc k. Rủi ro thêm này
  bằng 0 khi và chỉ khi a_k không đổi theo k. Ví dụ d = 6, v = 1, a_k = 4·0.25^k: rủi ro của co
  đồng nhất tốt nhất bằng 1.50× co theo bậc.

### Kiểm tra nhanh **[Thực nghiệm nhỏ]**: trượt

`experiments/round4_wos_sanity.py`, `round4_wos_stats.py`. Cùng booster numpy. Ngân sách tune bằng
nhau, 12 cấu hình mỗi bên: ISO chọn độ sâu {4, 6, 8} × λ {1, 3, 10, 30}; WOS chọn độ sâu {4, 6, 8}
× ρ {1, 0.5, 0.25, 0.1} với λ = 3. Cổng ghi trước khi chạy:

| cổng | yêu cầu | kết quả |
|---|---|---|
| S1 friedman1 (3 seed) | WOS/ISO ≤ 0.99 | 0.993, **TRƯỢT** |
| S2 tương tác bậc 4 thuần (không nên co) | ≤ 1.005 | 1.000, ĐẠT |
| S3 7 bộ thật (2 seed) | WOS tốt hơn trên ≥ 5/7 | 4/7, **TRƯỢT** |

Khi **cố định độ sâu**, WOS giúp rõ hơn (friedman1: 0.976), nhưng cả hai bên đều chọn độ sâu 4, và
khi được tune độ sâu thì ISO lấy lại gần hết lợi ích. Các bộ thật dao động trong ±1.2%. Kết luận:
cơ chế đúng như lý thuyết, nhưng tune độ sâu là một xấp xỉ rời rạc đủ tốt của "co bậc cao".
**Gác lại.** Hai lý do có thể mở lại: (a) bản empirical Bayes không cần tune, nếu mục tiêu là giảm
chi phí tune chứ không phải độ chính xác; (b) dùng tiêu chí WOS ngay trong bước chọn phép tách.

**Prior art gần nhất** (để ghi lại): additive GPs với phương sai theo bậc (Duvenaud, Nickisch &
Rasmussen, NeurIPS 2011); tiên nghiệm di truyền hiệu ứng trong thiết kế giai thừa (Chipman, Hamada &
Wu 1997); hierarchical shrinkage (Agarwal et al., ICML 2022), co theo đường đi gốc–lá chứ không theo
bậc; phổ Fourier của cây (Kargupta & Park, TKDE 2004), dùng để nén; bộ điều chuẩn Walsh–Hadamard cho
mạng nơ-ron (Gorji et al. 2023), đẩy theo chiều ngược lại.

## 5. Các hướng đã xét và loại

| hướng | lý do loại |
|---|---|
| Đuổi theo chỗ rừng thắng CatBoost | §1: 2/3 bộ là ghi nhớ bản sao hoặc rò theo ID |
| Đặt biên bin tối ưu theo Bennett, mật độ ∝ (p·f'²)^{1/3} | với 254 biên của CatBoost, rời rạc hoá không phải nút thắt; số mẫu trong lá mới là nút thắt |
| Làm trơn ngay khi huấn luyện (fit cây vào gradient của ensemble đã làm trơn) | PR-trees (Alkhoury 2020), soft GBM (Feng 2020), NODE; vòng 3c–3e đã đo trần lợi ích của làm trơn ≤ 2% với GBDT mạnh |
| Fit lại toàn cục giá trị lá bằng ridge hoặc lasso | ISLE và RuleFit (Friedman & Popescu 2003), global refinement (Ren et al. 2015) |
| Chọn điểm cắt bằng gain đã làm trơn (smoothed maximum score, Horowitz 1992) | gần H5 đã loại trong `next_directions.md`; vòng 3 cho thấy lợi ích vị trí cắt rất nhỏ |

## 6. Khuyến nghị

1. **Làm EGA Wave 0 trên CatBoost** (§2). Đây là hướng duy nhất trong tài liệu này vừa có lập luận
   toán học rõ (mệnh đề A–C), vừa qua cả ba cổng đặt trước trong kiểm tra nhanh, kể cả đối chứng
   ngẫu nhiên. Nó cũng rẻ: khoảng 2× thời gian tune. Rủi ro chính là tính mới: lõi ý tưởng thuộc
   JARF. Cần môi trường có LightGBM và CatBoost.
2. **Thêm phân tích độ nhạy cho wine_quality và eye_movements** (§1) vào báo cáo của SEB và PST khi
   hai nhánh đó xong. Không cần sửa kế hoạch đã đăng ký trước.
3. MCX chỉ nên làm nếu EGA trượt, và WOS giữ ở trạng thái gác lại.

Không có hướng nào ở đây có cơ sở định lượng cho "xác suất thành công 90%".

## 7. Tái tạo

Dữ liệu: các file zip ở `data/` của repo QuantizeMath, nhánh `claude/elegant-sagan-r990hq`, giải nén
vào một thư mục DATA có `reg_num/` và `clf_num/`. Chỉ cần numpy.

```bash
cd experiments
python round4_wos_sanity.py DATA ../results/round4_directions/wos_sanity.jsonl
python round4_wos_stats.py ../results/round4_directions/wos_sanity.jsonl
python round4_egop_sanity.py DATA ../results/round4_directions/egop_sanity.jsonl
python round4_egop_placebo.py DATA ../results/round4_directions/egop_placebo.jsonl
```

Thời gian trên 4 CPU: WOS khoảng 8 phút, EGA và đối chứng mỗi cái khoảng 3 phút.

Kiểm tra §1: `python -I round4_data_checks.py DATA`.

## 8. Nguồn

- JARF: https://arxiv.org/abs/2512.08306
- xRFM: https://arxiv.org/abs/2508.10053
- Grinsztajn, Oyallon & Varoquaux, *Why do tree-based models still outperform deep learning on
  tabular data?* (NeurIPS 2022): https://arxiv.org/abs/2207.08815
- Gabidolla & Carreira-Perpiñán, cây xiên cho boosting (CVPR 2022):
  https://openaccess.thecvf.com/content/CVPR2022/papers/Gabidolla_Pushing_the_Envelope_of_Gradient_Boosting_Forests_via_Globally-Optimized_Oblique_CVPR_2022_paper.pdf
- SPORF: https://arxiv.org/abs/1506.03410
- Additive Gaussian processes: https://arxiv.org/abs/1112.4394
- Walsh–Hadamard regularizer: https://proceedings.mlr.press/v216/gorji23a/gorji23a.pdf
- Fourier spectrum of decision trees (Kargupta & Park): https://userpages.cs.umbc.edu/hillol/PUBS/Papers/Tkde-0522-1204-2.pdf
- Ràng buộc đơn điệu có phạt theo độ sâu: https://arxiv.org/abs/2011.00986
- Hierarchical shrinkage: https://proceedings.mlr.press/v162/agarwal22b.html
