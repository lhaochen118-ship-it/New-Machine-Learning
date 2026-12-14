# Vòng 5: thêm hướng phát triển (ngoài EGA, MCX, WOS, PST, SEB)

*2026-12-14. Viết sau khi SEB và PST trượt Wave 0, và sau khi luồng benchmark chạy EGA, MCX, WOS
trên 14 bộ. Không đụng vào mã hay kết quả của các nhánh đó. Mọi số liệu dưới đây là **kiểm tra
nhanh cơ chế** bằng numpy thuần, không phải benchmark, và chưa so với CatBoost.*

Ký hiệu: **[Đã chứng minh]**, **[Thực nghiệm nhỏ]** (kiểm tra nhanh, không có ý nghĩa thống kê),
**[Giả thuyết]**.

## 0. Tóm tắt (đã đính chính)

**Đính chính sau khi viết bản đầu.** SMO gần như trùng với thí nghiệm đã chạy trong chính repo này ở
vòng 3d: làm trơn cây CatBoost sau huấn luyện (`docs/evt_smooth_catboost_plan.md`,
`docs/evt_smooth_catboost_results.md`, `results/round3d/`), và vòng 3e cho RF, XGBoost, ExtraTrees,
HistGB, cây đơn (`docs/evt_smooth_general_results.md`). Vòng 3d đã dùng đúng công thức kỳ vọng
đóng dạng như Mệnh đề 1 (`evtrees/smooth.py: soft_raw_catboost`), trên 14 bộ: 9 thắng, 4 thua so
với CatBoost, p = 0.040, lợi ích lớn nhất khoảng 1.8% (pol, elevators), validation chọn không làm
trơn ở 7 bộ. Tôi đã bỏ sót điều này khi viết bản đầu.

Khác biệt thật của SMO so với vòng 3d chỉ là chi tiết:

| | vòng 3d (S-CatBoost) | SMO (vòng này) |
|---|---|---|
| công thức | kỳ vọng đóng dạng, tích xác suất theo mức | giống hệt |
| nhân | Gauss | logistic |
| toạ độ | x thô, độ rộng τ·IQR/1.349 của từng đặc trưng | hạng thực nghiệm u ∈ [0,1], cùng độ rộng s cho mọi đặc trưng |
| đặc trưng rời rạc | không làm trơn (< 11 giá trị) | làm trơn, cắt ở giữa hai hạng kề |
| chọn trên validation | τ trong 8 giá trị | s trong 6 giá trị |

Các khác biệt này không đủ để kỳ vọng kết quả khác vòng 3d một cách đáng kể, nên **SMO bị rút khỏi
vị trí khuyến nghị và không nên chạy Wave 0**. Điều duy nhất vòng này thêm vào là một quan sát nhỏ
(§2.4): làm trơn cũng giúp khi hàm đích là bậc thang (−2.1% trên "steps"), nên cơ chế chính có thể
là trung bình theo độ không chắc chắn của vị trí ngưỡng, không chỉ là "hàm đích trơn" như vòng 3d
diễn giải. Điều này khớp với vòng 3e: cây đơn được lợi nhiều, rừng (vốn đã trung bình nhiều vị trí
cắt) gần như không.

| hạng | hướng | cơ sở | prior art | kiểm tra nhanh (cổng đặt trước) | khuyến nghị |
|---|---|---|---|---|---|
| **1** | **CBX**: tách từng thành phần lợi thế của CatBoost | thiết kế tắt từng thành phần, kiểm định ghép cặp, Holm | các bài ablation của chính CatBoost (2018) dùng benchmark khác; trong repo này chưa có | không chạy được ở đây (cần catboost) | **làm tiếp theo**: trả lời câu hỏi mà PST, SEB và WOS để lại |
| 2 | BLD: trộn lồi CatBoost với MLP, trọng số chọn trên validation | công thức rủi ro của tổ hợp hai bộ dự báo | rất phổ biến (stacking, AutoGluon, Shwartz-Ziv & Armon 2022) | **trượt B1**: tốt hơn cả hai 7/7 nhưng trung bình chỉ −1.6% (cần −3%); riêng elevators −6.8% | dự phòng; chỉ đáng làm như một baseline |
| — | SMO: làm trơn cây sau huấn luyện | §2 | **đã làm ở vòng 3d và 3e của repo này**; RF: arXiv 2505.06852 | 7/7 bộ, −1.8% trên booster numpy; trượt S1 | rút; không chạy lại |
| — | LEAK: sửa cách đo (bỏ hàng test trùng, chia theo nhóm / thời gian) | phân rã sai số theo phần trùng | thực hành chuẩn | đã đo ở vòng 4 | đề xuất cho luồng benchmark, không phải thuật toán |
| — | LIN: lá tuyến tính | Taylor bậc 1 trong mỗi ô | **đã có** (LightGBM `linear_tree`, M5, ParamBoost 2026) | không chạy | loại khỏi danh sách hướng mới; có thể thêm làm một cấu hình baseline |

**Khuyến nghị:** chạy CBX (§3). Nó không phải thuật toán mới, nhưng là bước rẻ nhất để biết engine tự
viết còn thiếu gì so với CatBoost, và chưa có trong repo. Các phần §2 dưới đây giữ nguyên như bản
đầu để lưu lại phép tính và kết quả kiểm tra nhanh.

## 1. Bối cảnh mới và điểm yếu chọn để nhắm

- **SEB** trượt Wave 0 (−0.6% trên LightGBM, cần −1%; kém CatBoost khoảng 4% trên 6/6 bộ). Phần lớn
  lợi ích đến từ co lá, không từ gradient "honest".
- **PST** trượt Wave 0. Ngay cả booster cây đối xứng thuần trong mã PST cũng thua CatBoost 1–12%, nên
  lợi thế của CatBoost **không chỉ** là cây đối xứng (có thể là ordered boosting, cách chọn ngưỡng,
  random strength, bagging Bayes, cách ước lượng lá).
- **Benchmark cố định** (`benchmark/`, 10 baseline, 14 bộ, 5 seed): CatBoost tốt nhất; ExtraTrees
  thắng eye_movements và wine_quality (hai bộ có rò rỉ, xem vòng 4 §1); **MLP thắng elevators và
  MagicTelescope**; EGA trên CatBoost hạng 1, tốt hơn CatBoost 9/14, Wilcoxon p = 0.052.

Điểm yếu chọn để nhắm: **dự đoán của cây là hàm bậc thang theo từng trục**. Hai dấu hiệu: MLP (hàm
trơn) thắng hai bộ, và EGA (thêm hướng xiên) giúp nhiều nhất ở pol, elevators, cpu_act. EGA đã khai
thác phần "xiên"; vòng này nhắm phần "bậc thang" và phần "vị trí ngưỡng không chắc chắn".

## 2. SMO: làm trơn mô hình cây đã huấn luyện

### 2.1 Định nghĩa

Cho một mô hình cộng các cây đối xứng F(x) = Σ_t w_t[ℓ_t(x)], trong đó cây t có d phép tách
x_{f_j} ≥ e_j và ℓ_t(x) là chỉ số lá. Đổi mỗi đặc trưng sang hạng thực nghiệm liên tục
u_f(x) ∈ [0, 1] (nội suy tuyến tính giữa hạng giữa của các giá trị train khác nhau), và ngưỡng e_j
sang c_j = u_{f_j}(e_j). Định nghĩa

  F_s(x) = E_δ[ F theo u + δ ],  δ_f độc lập, phân phối logistic tỉ lệ s,

tức mỗi phép tách cứng 1[u ≥ c] được thay bằng p_j(x) = σ((u_{f_j}(x) − c_j)/s).

**Mệnh đề 1 [Đã chứng minh].**
(a) Với cây đối xứng độ sâu d: F_s(x) = Σ_t Σ_{ℓ ∈ {0,1}^d} w_t[ℓ] Π_j p_j(x)^{ℓ_j} (1 − p_j(x))^{1−ℓ_j}.
Đây là kỳ vọng chính xác, không phải xấp xỉ, vì các δ_f độc lập và mỗi phép tách chỉ phụ thuộc một
đặc trưng; nếu hai mức cùng dùng một đặc trưng thì đây là kỳ vọng dưới nhiễu độc lập cho từng mức,
vẫn là một hàm trơn hợp lệ (chỉ không còn là tích chập đúng nghĩa).
(b) Tính bằng cách co bảng lá từ mức cuối lên: W ← W[:, 0::2](1 − p) + W[:, 1::2] p, tổng chi phí
O(n·2^d) mỗi cây, so với O(n·d) của dự đoán cứng.
(c) Khi s → 0, F_s → F tại mọi x không nằm đúng trên ngưỡng; với giá trị rời rạc trùng ngưỡng, đặt
c_j ở giữa hạng của giá trị train lớn nhất dưới ngưỡng và hạng của ngưỡng thì giới hạn vẫn là F.
Vì s = 0 nằm trong lưới, chọn s trên validation **không thể kém mô hình gốc trên validation**.

### 2.2 Vì sao có thể giúp

**Mệnh đề 2 (một chiều, lưới đều) [Đã chứng minh].** Cho f ∈ C² trên [0,1], hàm bậc thang g_h lấy
giá trị f tại tâm các ô rộng h. Sai số e = g_h − f = −f′·saw_h + O(h²‖f″‖), với saw_h(x) = x − tâm ô,
tuần hoàn chu kỳ h, trung bình 0. Chuỗi Fourier: saw_h = (h/π) Σ_{k≥1} (−1)^{k+1} sin(2πkx/h)/k.
Tích chập với nhân K_s nhân hài thứ k với |K̂_s(k/h)|, nên

  ‖K_s * g_h − f‖_∞ ≤ (h‖f′‖/π) Σ_k |K̂_s(k/h)|/k + s²κ₂‖f″‖/2 + O(h²‖f″‖),

với κ₂ là phương sai của nhân chuẩn hoá. Với nhân Gauss và s = h/2, hài đầu bị nhân e^{−π²/2} ≈ 0.007:
sai số đi từ **O(h)** xuống **O(h²)**. Với nhân logistic, K̂(ν) = 2π²sν / sinh(2π²sν), cũng giảm
theo hàm mũ. Vậy theo lý thuyết, lợi ích lớn nhất khi hàm đích trơn và ô thô.

**Cơ chế thứ hai [Giả thuyết, có bằng chứng ở §2.4].** Ngưỡng của cây là ước lượng (từ dữ liệu có
nhiễu, và bị lượng tử hoá theo 64 hoặc 254 khoảng). Khi ngưỡng ước lượng lệch ngưỡng thật một
lượng ngẫu nhiên, trung bình theo phân phối của độ lệch đó chính là một phép làm trơn; bài làm trơn
rừng ngẫu nhiên (arXiv 2505.06852, Định lý 1) chỉ ra điều này cho một gốc cây (stump), với độ lệch
ngưỡng hội tụ về phân phối Laplace ở tốc độ 1/n. Cơ chế này giúp **cả khi hàm đích là bậc thang**.

### 2.3 Prior art

| công trình | giống | khác |
|---|---|---|
| Improving Random Forests by Smoothing (arXiv 2505.06852, 2025) | làm trơn sau huấn luyện bằng nhân, tổng có trọng số theo xác suất lá, hiệu chỉnh tuyến tính | chỉ rừng ngẫu nhiên; không boosting, không cây đối xứng, không chọn s trên validation theo kiểu lồng nhau |
| Soft BART / SBART (Linero & Yang, JRSS-B 2018) | cây mềm thích nghi với độ trơn, có tốc độ hội tụ | huấn luyện cây mềm bằng MCMC, không làm trơn mô hình đã có |
| NODE (2019), GRANDE (arXiv 2309.17130), cây mềm học bằng gradient | phép tách mềm, cây đối xứng mềm (NODE) | học lại toàn bộ bằng gradient; SMO không đụng vào huấn luyện |
| ParamBoost (arXiv 2604.18864, 2026), LightGBM `linear_tree` | sửa bậc thang bằng lá đa thức / tuyến tính | thay đổi mô hình lúc huấn luyện |

Kết luận: ý tưởng làm trơn sau huấn luyện **đã có cho RF**. Phần có thể mới: áp vào boosting cây
đối xứng (CatBoost) với công thức co bảng lá O(n·2^d) và chọn s lồng nhau. Tính mới ở mức vừa phải;
giá trị chính là rẻ và an toàn.

### 2.4 Kiểm tra nhanh [Thực nghiệm nhỏ]

Booster cây đối xứng numpy (squared loss, 64 khoảng theo phân vị, λ = 3, lr 0.1, độ sâu 4/6/8 chọn
trên validation, dừng sớm trên validation), 7 bộ hồi quy thật × 3 seed, cùng quy tắc chia như
benchmark, cộng 2 bộ tổng hợp. s chọn trên validation từ {0, .002, .004, .008, .016, .032}.
Cổng đặt **trước khi chạy** (ghi trong working notes và đầu script):

- S1 (cơ chế hàm trơn): friedman1, RMSE SMO/gốc ≤ 0.95.
- S2 (đối chứng): hàm bậc thang "steps", tỉ lệ ≤ 1.01 (không được làm hại).
- S3: bộ thật, tốt hơn ≥ 5/7 và trung bình ≤ 0.99.

| bộ | SMO/gốc (RMSE test) | s được chọn |
|---|---|---|
| friedman1 (trơn) | 0.962 | .016 ×3 |
| steps (bậc thang) | 0.979 | .002 ×3 |
| pol | **0.948** | .004, .002, .004 |
| cpu_act | 0.968 | .002 ×3 |
| elevators | 0.984 | .004 ×3 |
| house_16H | 0.988 | .016, .016, .002 |
| houses | 0.991 | .002 ×3 |
| Ailerons | 0.993 | .008 ×3 |
| wine_quality | 1.000 | 0, .004, .002 |

- S1 **trượt** (0.962 > 0.95). S2 qua. S3 **qua**: 7/7 tốt hơn, trung bình 0.982.
- Đọc kết quả trung thực: lợi ích có thật nhưng nhỏ, và nó **xuất hiện cả trên hàm bậc thang**
  (−2.1%), nơi Mệnh đề 2 không dự đoán lợi ích nào. s được chọn nhỏ (0.002–0.016, tức nhỏ hơn hoặc
  cỡ một khoảng phân vị 1/64). Vậy phần lớn lợi ích nhiều khả năng đến từ cơ chế thứ hai (trung bình
  theo độ không chắc chắn của vị trí ngưỡng), không phải từ việc hàm đích trơn.
- Hệ quả cho CatBoost: CatBoost đã có random strength và bagging, vốn cũng làm vị trí ngưỡng "mờ"
  qua nhiều cây, nên lợi ích trên CatBoost có thể nhỏ hơn 1.8%. Đó chính là điều Wave 0 phải đo.
- Chi phí suy luận: s ≠ 0 đắt hơn khoảng 2^d/d lần (độ sâu 6: khoảng 10 lần); với 5000 hàng ×
  1000 cây vẫn dưới vài giây.

### 2.5 Wave 0 đề xuất (cổng cố định trước)

Lấy đúng các mô hình CatBoost của benchmark (cấu hình đã chọn trên validation), xuất cây
(`save_model(format="json")`: ngưỡng float, giá trị lá, scale và bias), tính F_s, chọn s trên
validation từ lưới trên (với phân loại: làm trơn tổng logit). 14 bộ × 5 seed.

- G1: tốt hơn CatBoost trên ≥ 9/14 bộ **và** Wilcoxon một phía p < 0.05 **và** trung bình sai số
  giảm ≥ 0.5%.
- G2: s = 0 tái tạo dự đoán CatBoost (sai lệch tối đa < 1e-6).
- G3: lợi ích không chỉ nằm ở eye_movements và wine_quality (bỏ hai bộ này, G1 vẫn phải giữ
  hướng: tốt hơn ≥ 7/12).
- G4: thời gian dự đoán ≤ 20 lần CatBoost.

Trượt G1 thì dừng, ghi lại kết quả âm. Qua thì bước tiếp là chồng SMO lên EGA (hai thứ trực giao:
EGA đổi trục tách, SMO đổi độ cứng của tách).

## 3. CBX: tách lợi thế của CatBoost

**Vấn đề.** Ba hướng liên tiếp (PST, SEB, WOS) thua CatBoost, và PST cho thấy cây đối xứng thuần
còn thua 1–12%. Chừng nào chưa biết thành phần nào tạo ra khoảng cách đó, mọi engine tự viết đều
xuất phát thấp hơn CatBoost một khoảng không rõ nguyên nhân.

**Thiết kế.** Từ cấu hình CatBoost đã chọn cho mỗi bộ, tắt từng thành phần một (giữ nguyên các thứ
khác), và kiểm tra giá trị thật bằng `get_all_params()` trước khi tắt:

| biến thể | đổi |
|---|---|
| A0 | cấu hình gốc |
| A1 | `boosting_type`: Ordered ↔ Plain (theo giá trị thực tế đang dùng) |
| A2 | `random_strength` = 0 |
| A3 | `bootstrap_type` = "No" (tắt bagging Bayes) |
| A4 | `border_count` 254 → 64 (bằng engine numpy) |
| A5 | `leaf_estimation_iterations` = 1 |
| A6 | tắt tất cả A2–A5 cùng lúc (gần với engine PST) |

**Cơ sở.** Đây là thí nghiệm một nhân tố mỗi lần với ghép cặp theo (bộ, seed); kiểm định Wilcoxon
trên 14 trung bình theo bộ, hiệu chỉnh Holm cho 6 so sánh.

**Cổng.** Một thành phần "đáng kể" nếu tắt nó làm sai số tăng trung bình ≥ 1% với p Holm < 0.05.
Kết quả mong đợi: một danh sách có thứ tự những gì một engine tự viết phải có. Nếu A6 tái tạo được
khoảng cách 1–12% của PST thì giải thích xong; nếu không, phần còn lại nằm ở chỗ khác (ví dụ cách
chọn ngưỡng GreedyLogSum).

**Chi phí.** 7 biến thể × 70 lần chạy, không tune lại: khoảng gấp 7 lần một lần chạy CatBoost của
benchmark. Không chạy được trong máy của luồng này vì chưa có catboost.

## 4. BLD: trộn CatBoost với MLP

**Cơ sở [Đã chứng minh].** Với hai bộ dự báo có sai số e₁, e₂ (độ lệch chuẩn σ₁ ≤ σ₂, tương quan ρ),
MSE của a·f₁ + (1−a)·f₂ là a²σ₁² + (1−a)²σ₂² + 2a(1−a)ρσ₁σ₂, cực tiểu bằng
σ₁²σ₂²(1−ρ²)/(σ₁² + σ₂² − 2ρσ₁σ₂), nhỏ hơn hẳn σ₁² khi và chỉ khi ρ < σ₁/σ₂. Chọn một tham số a trên
validation chỉ thêm rủi ro bậc O(1/n_val).

**Kiểm tra nhanh [Thực nghiệm nhỏ].** Cùng booster numpy, MLP numpy (2×256, ReLU, Adam, đặc trưng
quantile-normal như benchmark), a chọn trên validation từ {0, .05, …, 1}. Cổng B1 (đặt trước): so với
cái tốt hơn trong hai mô hình (chọn trên validation), tốt hơn ≥ 5/7 và trung bình ≤ 0.97.
Kết quả: tốt hơn 7/7 nhưng trung bình 0.984, **trượt**. Lợi ích tập trung ở elevators (0.932) và
house_16H (0.980); ở pol MLP kém xa nên a ≈ 1.

**Kết luận.** Đúng như lý thuyết: chỉ đáng khi MLP gần ngang cây và sai số ít tương quan. Prior art
rất dày, nên không phải hướng nghiên cứu; có thể thêm vào benchmark như một baseline
"CatBoost + MLP" để biết trần của việc kết hợp.

## 5. LEAK: sửa cách đo (đề xuất cho luồng benchmark)

Gọi q là tỉ lệ hàng test có bản sao chính xác trong train. Sai số test = (1 − q)·sai số trên hàng
mới + q·sai số trên hàng trùng. Một mô hình nhớ (lá 1 mẫu) có sai số trên hàng trùng gần bằng độ
nhiễu nhãn giữa các bản sao, nên nó "thắng" mà không học được gì tổng quát hơn. Với wine_quality
q = 23.6%. Đề xuất báo thêm ba con số cạnh bảng chính: (i) chỉ số trên các hàng test không trùng
train; (ii) eye_movements chia theo khối `lineNo`; (iii) electricity chia theo thời gian. Việc này
không đổi bảng chính, chỉ cho biết thắng/thua nào là thật. Đây là mã của luồng benchmark, nên luồng
này không tự sửa.

## 6. Đã cân nhắc và loại

- **LIN, lá tuyến tính:** cùng sửa "bậc thang" như SMO (sai số trong ô từ O(h) xuống O(h²) theo
  Taylor), nhưng đã có sẵn trong LightGBM (`linear_tree`), M5 (1992), Shi và cộng sự (2019),
  ParamBoost (2026). Không phải hướng mới; nếu muốn biết, chỉ cần thêm một cấu hình LightGBM.
- **EGOP cục bộ hoặc lặp (kiểu RFM):** là mở rộng của EGA, nằm ngoài phạm vi vòng này.
- **Co lá theo empirical Bayes:** SEB cho thấy lợi ích đến từ co lá, nhưng ý này trùng với SEB và
  với L2 của CatBoost; loại.
- **Khai thác hàng trùng (tra bảng trước, mô hình sau):** chỉ khai thác rò rỉ, không phải tiến bộ.

## 7. Tái lập

```
python experiments/round5_smooth_blend.py DATA_DIR results/round5_directions/smooth_blend.jsonl
python experiments/round5_stats.py results/round5_directions/smooth_blend.jsonl
```

DATA_DIR chứa `reg_num/*.csv` của benchmark Grinsztajn (cùng nguồn với vòng 4). Chỉ cần numpy; 27
job, khoảng 28 giây mỗi job trên 1 lõi. Kết quả: `results/round5_directions/`.

## 8. Nguồn

- Improving Random Forests by Smoothing: https://arxiv.org/abs/2505.06852
- Linero & Yang, Bayesian regression tree ensembles that adapt to smoothness and sparsity: https://arxiv.org/abs/1707.09461
- GRANDE: https://arxiv.org/abs/2309.17130
- ParamBoost: https://arxiv.org/abs/2604.18864
- Shwartz-Ziv & Armon, Tabular data: deep learning is not all you need: https://arxiv.org/abs/2106.03253
- T-MLP (GBDT + MLP lai): https://arxiv.org/abs/2407.09790
- TabArena: https://arxiv.org/abs/2506.16791
