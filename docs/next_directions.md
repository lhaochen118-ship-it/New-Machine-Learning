# Vòng 4: các hướng thuật toán mới tiếp theo (xếp hạng, prior art, đề xuất)

*2026-12-14. Tài liệu chọn hướng, viết **trước** mọi benchmark của vòng 4. Chưa có kết quả nào ở
đây được dùng để khẳng định thuật toán tốt hơn baseline.*

Ký hiệu: **[Đã chứng minh]**, **[Thực nghiệm nhỏ]** (kiểm tra nhanh, không có ý nghĩa thống kê),
**[Giả thuyết]**.

## 1. Bài học từ ba vòng trước

| vòng | ý tưởng | kết quả | bài học |
|---|---|---|---|
| 1 | CSAK: nhân Sobolev từ stump trên không gian copula | ổn ở hồi quy trơn, thua ở phân loại, chậm | phương pháp nhân trơn không thay được cây khi biên quyết định sắc |
| 2 | GAM nhóm lồi, GP Laplace, cặp tương tác ngẫu nhiên | trượt Wave 0 | mô hình lồi/cộng tính thiếu tính thích nghi kiểu cây |
| 3, 3b | Evidence Trees: tách mềm theo posterior của điểm cắt | hạng 8/9 trên 14 bộ Grinsztajn | posterior sai mô hình, co về một bin khi n lớn; lõi boosting tự viết yếu hơn GBDT trưởng thành |
| 3c, 3d | làm mềm điểm cắt của LightGBM/CatBoost đã tune | lợi ích nhỏ, gần PR-trees | thay đổi đặt trên engine mạnh thì đo được, nhưng hiệu ứng nhỏ |

Ba quy tắc rút ra cho vòng 4:

1. **Không viết lại lõi boosting.** Mọi thay đổi phải gắn được vào LightGBM hoặc CatBoost, để
   phần so sánh chỉ đo đúng cơ chế mới (nguyên nhân B của `evt_root_cause.md`).
2. **Không dùng một posterior hay mô hình xác suất giả định cấu trúc hàm đúng.** Ước lượng phải
   đúng dưới sai mô hình (nguyên nhân A).
3. **Nhắm vào một điểm yếu đo được của GBDT mạnh**, và kiểm tra trước rằng điểm yếu đó là thứ
   thực sự tách CatBoost khỏi phần còn lại.

Một quan sát mới từ kiểm tra nhanh ở §4: trên friedman1, diabetes và breast_cancer, CatBoost
*Plain* và *Ordered* cho kết quả gần như nhau, trong khi cả hai bỏ xa LightGBM trên friedman1
(1.08 so với 1.22 RMSE ở n = 5000). **[Thực nghiệm nhỏ]** Vậy lợi thế của CatBoost ở đây đến chủ
yếu từ cây đối xứng (oblivious) và mặc định của nó, không phải từ ordered boosting.

Trên 14 bộ của vòng 3b, CatBoost thua ExtraTrees/RandomForest trên eye_movements, wine_quality và
cpu_act. Đó là chỗ duy nhất có bằng chứng rằng GBDT mạnh nhất bỏ sót cấu trúc.

## 2. Sáu hướng đã xét

### H1. SEB: Self-Excluded Boosting (boosting tự loại trừ)

**Điểm yếu nhắm tới.** Trong GBDT, mỗi mẫu được dùng ba lần trên chính nó: để chọn điểm cắt, để
tính giá trị lá, và để tính gradient cho cây sau từ dự đoán đã "nhìn thấy" nhiễu của nó. Cả ba
gây lạc quan (optimism) mà hiện chỉ được chặn bằng các núm vặn toàn cục (λ, γ, min_child,
learning rate) chọn bằng grid search.

**Cơ chế.** Một nguyên lý duy nhất: bỏ số hạng chéo i = j ở mọi ước lượng dùng lại mẫu i.

- *Gradient trung thực.* Giữ một dự đoán huấn luyện tự loại trừ
  F̃ᵢ ← F̃ᵢ − η (G_L − gᵢ)/(H_L − hᵢ + λ) cho mỗi cây, và tính gradient của cây sau tại F̃ thay
  vì tại F. Chi phí O(1) mỗi mẫu mỗi cây.
- *Độ lợi U-thống kê.* Điểm của nút S_U(L) = (G_L² − Σ_{i∈L} gᵢ²)/(H_L + λ), độ lợi
  Gain_U = S_U(L) + S_U(R) − S_U(P).
- *Lá co kiểu James–Stein.* w_L = −G_L/(H_L+λ) · max(0, 1 − ŝ²_L/(n_L ḡ_L²)), với ŝ² là phương
  sai trong lá của gradient.

**Toán học.**

- **[Đã chứng minh, mệnh đề 1]** Với cấu trúc cây cố định, mất mát bình phương và nhiễu độc lập,
  dự đoán huấn luyện thường có Cov(F(xᵢ), εᵢ) = σ² Σₜ η/(n_{L_t(i)} + λ) > 0. Tổng theo i chính
  là bậc tự do hiệu dụng, tức phần lạc quan. Với F̃, hiệp phương sai này bằng 0 ở bậc một theo η.
  Phần còn lại đi qua gradient của các mẫu khác và có bậc O(η²/n_L).
  Chứng minh: lá của cây t là tổng tuyến tính các gⱼ trong lá, và F̃ bỏ đúng số hạng j = i.
- **[Đã chứng minh, mệnh đề 2]** Với một điểm cắt cố định chọn độc lập với dữ liệu và trung bình
  gradient không đổi trong mỗi nút, E[G² − Σgᵢ²] = (Σμᵢ)² − Σμᵢ², nên Gain_U bằng mức giảm rủi ro
  thật trừ một số hạng O(1/n). Gain thường có thêm kỳ vọng ≈ σ² mỗi lá con: đây là phạt Mallows
  Cp với σ̂² *cục bộ*, tự thích nghi khi nhiễu không đồng nhất, khác γ toàn cục của XGBoost.
- **Giới hạn thành thật.** Gain_U không bỏ được lạc quan do lấy max trên K điểm cắt ứng viên
  (cỡ σ²·2 log K). Mệnh đề 1 chỉ đúng ở bậc một khi cấu trúc cây phụ thuộc vào dữ liệu.
- Điều kiện ngưỡng của lá James–Stein (hệ số co > 0) gần trùng với S_U > 0, nên ba thành phần
  là một nguyên lý, không phải ba mẹo ghép lại.

**Prior art.**

| công trình | làm gì | khác SEB ở đâu |
|---|---|---|
| CatBoost ordered boosting (Prokhorenkova et al., NeurIPS 2018) | gradient không lệch bằng mô hình chỉ thấy tiền tố của một hoán vị | dùng trung bình n/2 mẫu, cần nhiều mô hình phụ; bài báo bác LOO cho *target statistics*, không xét LOO cho giá trị lá hay phần dư |
| UnbiasedGBM (Zhang et al., IJCAI 2023) | độ lợi không lệch bằng cách chia dữ liệu thành 3 phần bằng nhau | dùng 1/3 dữ liệu mỗi phần; chỉ nêu số hạng i ≠ j trong chứng minh, không dùng làm ước lượng dạng đóng |
| JSRT (Xiang et al., arXiv 2010.09022) | co James–Stein giá trị lá của một cây hồi quy | một cây đơn, không ở boosting, không gắn với gradient |
| Hierarchical shrinkage (Agarwal et al., ICML 2022) | co lá về nút tổ tiên sau khi huấn luyện | mức co toàn cục, không dựa trên nhiễu cục bộ |
| Boulevard (Zhou & Hooker, JMLR 2022) | boosting "trung thực" có subsample | chia mẫu, không loại trừ dạng đóng |

Trong các tìm kiếm đã chạy, không thấy công trình nào dùng ước lượng tự loại trừ dạng đóng,
trên toàn bộ dữ liệu, cho cả gradient, độ lợi và lá trong boosting. Điều đó chỉ cho thấy chưa tìm
ra, không chứng minh là mới. Từng thành phần đều đã có tiền lệ.

**Kiểm tra nhanh.** Xem §4: chỉ thử gradient trung thực, gắn vào LightGBM. **Kết luận: giữ.**

### H2. PST: Partially Shared Trees (cây chia sẻ điểm cắt một phần)

**Điểm yếu nhắm tới.** §1 cho thấy lợi thế lớn nhất của CatBoost là cây đối xứng. Cây đối xứng
chọn mỗi điểm cắt bằng độ lợi gộp trên mọi nút cùng tầng, nên phương sai chọn cắt thấp, nhưng
không thể dùng điểm cắt riêng ở nhánh cần nó. LightGBM thì ngược lại. CatBoost chỉ cho chọn rời
rạc (SymmetricTree, Depthwise, Lossguide).

**Cơ chế.** Mỗi tầng chọn một điểm cắt chung theo độ lợi gộp. Một nút chỉ được tách khác đi nếu
độ lợi riêng vượt độ lợi của điểm cắt chung một khoản phạt bằng lạc quan của việc lấy max
(≈ σ̂²_node · 2 log K), ước lượng cục bộ. Đây là một họ liên tục giữa cây đối xứng và cây tự do,
với tham số được suy ra thay vì tune.

**Prior art.** Không tìm thấy dạng liên tục này. Gần nhất là các grow policy rời rạc của
CatBoost và NODE (cây đối xứng khả vi, Popov et al., ICLR 2020).

**Rủi ro lớn nhất.** Cần tự viết bộ dựng cây, đúng điều quy tắc 1 cấm. Có thể làm bằng cách dùng
CatBoost lấy cấu trúc từng tầng rồi tự quyết nhánh lệch, nhưng chậm. **Kết luận: giữ, hạng 2.**

### H3. Sửa phần dư cục bộ bằng truy hồi trong nhân lá của GBDT — **loại**

Nhắm vào các bộ mà ExtraTrees/RF thắng CatBoost. Đã có: RAGBoost (NeurIPS 2026, prior gradient
truy hồi cho lá thưa), TabR (ICLR 2024), ModernNCA (ICLR 2025), và nhân cảm sinh bởi cây đối xứng
của CatBoost (Ustimenko et al., ICLR 2023). Ý tưởng lõi đã công bố.

### H4. Boosting với base learner là rừng (giảm bias của rừng) — **loại**

Đã có: Ghosal & Hooker, *Boosting random forests to reduce bias* (arXiv 1803.08000, JCGS 2021),
*Generalised boosted forests* (arXiv 2102.12561), Boulevard (JMLR 2022).

### H5. Ổn định vị trí điểm cắt (argmax làm trơn / bootstrap) — **loại**

Đã có: Minimax decision trees (arXiv 2502.16758), bumping (Tibshirani & Knight 1999), phân tích
bagging của Bühlmann & Yu (2002). Vòng 3c và 3d cũng cho thấy làm mềm điểm cắt chỉ đem lại lợi
ích rất nhỏ.

### H6. Trọng số Newton theo phương sai nhiễu không đồng nhất (FGLS trong boosting) — **loại**

Đã có: NGBoost, XGBoostLSS, gamboostLSS, Gradient Boosted Mixed Models (arXiv 2511.00217). Trọng
số 1/σ²(x) cho ước lượng trung bình là bình phương tối thiểu tổng quát khả thi cổ điển.

## 3. Xếp hạng

| hạng | hướng | cơ chế | gắn vào engine mạnh? | tính mới (sau tìm kiếm) | lợi ích kỳ vọng | rủi ro chính |
|---|---|---|---|---|---|---|
| **1** | **SEB** | bỏ số hạng tự dùng lại ở gradient, độ lợi, lá | có (LightGBM qua callback; CatBoost qua vòng một cây) | chưa thấy dạng đóng toàn dữ liệu | nhỏ đến vừa (1–3%) | không nhắm vào lợi thế chính của CatBoost |
| 2 | PST | chia sẻ điểm cắt một phần, phạt suy ra từ lạc quan của max | khó | chưa thấy dạng liên tục | chưa biết | phải tự viết bộ dựng cây |
| — | H3–H6 | | | đã công bố | | |

**Về mục tiêu "xác suất thành công 90%".** Không có cơ sở định lượng nào cho con số đó ở bất kỳ
hướng nào. Mệnh đề 1–2 chứng minh SEB bỏ đúng một nguồn lạc quan, nhưng không chứng minh rằng bỏ
nó làm giảm lỗi kiểm tra sau khi đã tune λ, γ và min_child. Đó là giả thuyết cần kiểm chứng.

## 4. Kiểm tra nhanh cơ chế (không phải benchmark)

`experiments/seb_sanity.py`, kết quả ở `results/next_ideas/seb_sanity.txt`.

- LightGBM với gradient tính tại F̃ (chỉ thành phần thứ nhất của SEB), so với chính LightGBM
  cùng cấu hình, cùng early stopping.
- Tái dựng giá trị lá của LightGBM từ (G, H) khớp tới 1e-9, nên F̃ được tính đúng.
- 4 bộ dữ liệu (friedman1 n = 1000 và 5000, diabetes, breast_cancer), 5 seed, min_data_in_leaf
  5 và 20.

| bộ | min_leaf | tỉ lệ trung bình honest/plain | số seed thắng |
|---|---|---|---|
| friedman1 n=1000 | 5 / 20 | 1.011 / **0.979** | 3 / 4 |
| friedman1 n=5000 | 5 / 20 | 0.998 / **0.994** | 4 / 5 |
| diabetes | 5 / 20 | **0.979** / 1.004 | 5 / 2 |
| breast_cancer | 5 / 20 | **0.972** / **0.949** | 3 / 3 |

**[Thực nghiệm nhỏ]** Gradient trung thực tốt hơn ở 6 trên 8 ô và 29 trên 40 lần chạy, với hiệu
ứng khoảng 1–3%. Không có kiểm định thống kê, và LightGBM ở đây không được tune. CatBoost vẫn tốt
hơn cả hai trên friedman1 và diabetes.

## 5. Đề xuất: SEB, với Wave 0 đăng ký trước

**Vì sao SEB:** đây là hướng duy nhất vừa qua kiểm tra prior art, vừa tuân thủ quy tắc 1 (không
viết lại lõi boosting), vừa có định lý đúng dưới sai mô hình (quy tắc 2), và đã có tín hiệu đúng
chiều trong kiểm tra nhanh.

**Wave 0 (chưa chạy).** Kế hoạch này phải được commit trước khi chạy.

- **Phương pháp.**
  - HG-LGBM: LightGBM với gradient trung thực.
  - SEB-LGBM: HG-LGBM cộng lá James–Stein, áp dụng qua `Booster.set_leaf_output` trong callback.
  - HG-CatBoost: CatBoost dựng cấu trúc cây đối xứng từng cây một, lá và F̃ tự tính theo Newton
    với cùng λ.
  - Gain_U chưa có trong Wave 0, vì cần sửa mã C++ của engine. Chỉ làm nếu Wave 0 đạt.
- **Dữ liệu.** 6 trong 14 bộ Grinsztajn của vòng 3b, cùng split và seed 0–2:
  - phân loại: MagicTelescope, pol, eye_movements;
  - hồi quy: cpu_act, elevators, wine_quality.
  - Bộ dữ liệu được chọn trước, gồm 3 bộ mà ExtraTrees/RF thắng CatBoost.
- **Ngân sách tune.** Mỗi biến thể dùng đúng 8 cấu hình của engine gốc trong vòng 3b, chọn trên
  validation.
- **Cổng (gate).** r = điểm biến thể / điểm engine gốc − 1, theo từng bộ.
  - G1, cơ chế trên LightGBM: HG-LGBM hoặc SEB-LGBM có r < 0 trên ≥ 4/6 bộ và trung bình r ≤ −1%.
  - G2, cơ chế trên CatBoost: HG-CatBoost có r < 0 trên ≥ 4/6 bộ và trung bình r ≤ −0.5%.
  - G3, chi phí: thời gian fit trung vị ≤ 5× engine gốc.
  - G4, đúng đắn: với gradient tại F thay vì F̃, mã phải tái tạo đúng kết quả của engine gốc.
- **Quyết định.**
  - G1–G4 đạt: Wave 1 trên đủ 14 bộ, kiểm định Wilcoxon với Holm so với 5 baseline mạnh và
    S-CatBoost của vòng 3d.
  - G2 trượt nhưng G1 đạt: SEB chỉ là cải tiến cho LightGBM, không phải thuật toán vượt CatBoost.
    Báo cáo như vậy và dừng.
  - G1 và G2 cùng trượt: dừng SEB, chuyển sang PST.

## 6. Nguồn

- CatBoost: https://arxiv.org/abs/1706.09516
- UnbiasedGBM: https://arxiv.org/abs/2305.10696
- JSRT: https://arxiv.org/abs/2010.09022
- Hierarchical shrinkage: https://proceedings.mlr.press/v162/agarwal22b.html
- Boulevard: https://jmlr.org/papers/volume23/21-0078/21-0078.pdf
- Ustimenko et al., gradient boosting và GP: https://arxiv.org/abs/2206.05608
- TabR: https://arxiv.org/abs/2307.14338
- RAGBoost: https://paperswithcode.co/paper/125336
- Boosting random forests to reduce bias: https://arxiv.org/abs/1803.08000
- Generalised boosted forests: https://arxiv.org/abs/2102.12561
- Minimax decision trees: https://arxiv.org/abs/2502.16758
- Gradient Boosted Mixed Models: https://arxiv.org/abs/2511.00217
