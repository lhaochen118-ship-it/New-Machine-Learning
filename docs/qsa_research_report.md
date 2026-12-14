# Báo cáo nghiên cứu vòng 2: phát triển CSAK thành thuật toán mới

*2026‑12‑14. Mã: `qsa/` (module riêng, `csak/` giữ nguyên). Tài liệu đi kèm:
`qsa_theory.md` (toán), `qsa_algorithm_spec.md` (đặc tả), `qsa_experiment_plan.md` (kế hoạch đăng
ký trước + kết quả + thay đổi), bảng số trong `results/round2/`.*

## Tóm tắt

Mình kiểm toán CSAK, tìm 5 nguyên nhân gốc, thiết kế 3 hướng độc lập (D1 GAM nhóm lồi trên đặc
trưng quantile‑Sobolev, D2 CSAK với likelihood Bernoulli/Laplace, D3 đặc trưng tương tác ngẫu
nhiên), rồi thêm một hướng thứ 4 (D4, sàng lọc cặp theo KKT) sau khi chẩn đoán Wave 0, với thay
đổi được ghi vào kế hoạch trước khi chạy. **Cả bốn hướng đều FAIL ít nhất một gate Wave 0 đã đăng
ký trước.** Theo luật, Wave 1 (14 dataset, 8 baseline, kiểm định thống kê, ablation) và Wave 2
(độ bền, quy mô) **không được chạy**. Đánh giá cuối: **Failed**. Không có bằng chứng nào cho thấy
một trong các hướng vượt XGBoost, LightGBM, SVM hay CatBoost.

Điều có giá trị rút ra: (1) lỗi R1 của CSAK (dùng likelihood Gaussian cho phân loại) là có thật và
sửa được: D1 và D4 giảm log loss trung bình còn khoảng 0.51–0.53 lần của CSAK trên 2 dataset
phân loại; (2) phần tương tác là chỗ CSAK còn mạnh hơn mọi biến thể rẻ hơn mình thử; (3) xấp xỉ nhân
bằng đặc trưng ngẫu nhiên (D3) làm hỏng mô hình ở cỡ mẫu nhỏ.

## 1. Kiểm toán CSAK (Phase 1)

CSAK (vòng 1): copula thực nghiệm → nhân Sobolev zero‑mean theo từng biến (stump, hinge, tuyến
tính, trọng số học được) → nhân ANOVA tích → hồi quy GP, chọn 3d siêu tham số bằng evidence;
phân loại bằng hồi quy GP trên nhãn one‑hot.

| # | Nguyên nhân gốc | Loại | Bằng chứng |
|---|---|---|---|
| R1 | Phân loại dùng likelihood Gaussian trên nhãn one‑hot: xác suất không hiệu chỉnh, evidence không khớp log loss | Thiết kế | log loss CSAK 0.175 (breast) so với 0.123 của chính bản cộng tính có loss đúng (ablation vòng 1); wine 0.121 vs LightGBM 0.027 |
| R2 | 3d siêu tham số liên tục chọn bằng evidence: bài toán không lồi, dễ overfit evidence | Phương pháp | CSAK‑auto chọn bậc bằng evidence giúp hồi quy nhưng không giúp phân loại |
| R3 | Nhân tích đầy đủ quá giàu ở n nhỏ, không biểu diễn được "cộng tính + vài cặp" | Thiết kế | ablation vòng 1: bản cộng tính tốt hơn bản đầy đủ ở phân loại |
| R4 | Chi phí $O(n^3)$ và $O(n^2dP)$ mỗi gradient | Cài đặt/phương pháp | digits (n=1797, d=64) không chạy xong |
| R5 | Copula chỉ dùng biên duyên; bỏ qua cấu trúc phụ thuộc và hướng xiên | Lý thuyết | lý luận; chưa đo riêng |

Phân biệt: R4 là giới hạn cài đặt + phương pháp (GP chính xác); R1, R3 là thiết kế; R2 là phương
pháp chọn mô hình; R5 là giới hạn của chính ý tưởng copula theo biên.

## 2. Các hướng (Phase 2–3)

| Hướng | Vấn đề nhắm tới | Giả thuyết | Cơ chế | Rủi ro biết trước |
|---|---|---|---|---|
| D1 QSGroupAdditive | R1, R2, R4 | Loss đúng + phạt nhóm lồi thay evidence → log loss tốt hơn, nhanh hơn | Đặc trưng cầu phương chính xác của nhân CSAK (Q1), elastic net nhóm, FISTA, CV | Mất tương tác (R3 đi quá xa) |
| D2 LaplaceCSAK | R1 | Giữ nhân CSAK, chỉ đổi likelihood → sửa R1 mà giữ tương tác | GP Laplace, evidence Laplace, chọn bậc | Vẫn $O(n^3)$, vẫn evidence không lồi; đa lớp one‑vs‑rest |
| D3 QSRandomPairs | R1, R3, R4 | Đặc trưng ngẫu nhiên không chệch của nhân bậc 2 + loss đúng | Q5, ridge/logistic CV | Phương sai xấp xỉ |
| D4 QSPairScreen (thêm sau Wave 0) | R1–R4 | Cộng tính + vài cặp xác định, chọn cặp bằng vi phạm KKT | Q3, một bài toán lồi trên hiệu ứng chính + 20 cặp | Sàng lọc là heuristic; có thể bỏ sót cặp |

Xếp hạng theo kỳ vọng/rủi ro (viết lại khi soạn báo cáo; thứ tự lúc thiết kế không được ghi ra tệp
trước Wave 0, nên mình không coi nó là "dự đoán đã đăng ký"): D1 > D3 > D2 cho ba hướng ban đầu;
D4 ra đời từ chẩn đoán D1/D3.

Hướng không theo đuổi: copula Gaussian/vine để xử lý R5 (tốn kém, khó giữ tính lồi).

## 3. Prior art (Phase 5)

| Công trình | Liên quan | Khác biệt với QSA | Nguồn |
|---|---|---|---|
| COSSO (Lin & Zhang, Ann. Statist. 2006) | ANOVA smoothing spline với phạt chuẩn thành phần (kiểu group lasso), có cả hai bậc | Rất gần D1/D4. QSA khác ở thang copula, đặc trưng hữu hạn bằng cầu phương, ba độ trơn/biến | arxiv.org/abs/math/0702659 |
| SpAM (Ravikumar et al., 2009) | GAM thưa bằng backfitting với phạt nhóm | Gần D1 | arxiv.org/pdf/0711.4555 |
| Group sparse additive models (Yin et al., ICML 2012) | GAM thưa theo nhóm biến | Gần D1 | arxiv.org/pdf/1206.4673 |
| GA2M (Lou, Caruana, Gehrke, Hooker, KDD 2013) | Cộng tính + cặp, chọn cặp bằng heuristic FAST | Cùng ý tưởng "cộng tính + vài cặp" như D4; GA2M dùng cây/boosting | microsoft.com/en-us/research/publication/accurate-intelligible-models-pairwise-interactions/ |
| glinternet (Lim & Hastie, JCGS 2015) | Group lasso có thứ bậc cho tương tác, có bước sàng lọc | Rất gần D4; D4 không áp thứ bậc, dùng cơ sở Sobolev trên copula | arxiv.org/abs/1308.2719 |
| Strong rules (Tibshirani et al., JRSS‑B 2012) | Loại biến bằng điều kiện KKT | Q3 là cùng loại lập luận, áp cho nhóm cặp | arxiv.org/abs/1011.2234 |
| Random features (Rahimi & Recht, NeurIPS 2007) | Đặc trưng ngẫu nhiên cho nhân, gồm random binning | Nền của D3 | proceedings.neurips.cc/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf |
| Random features cho itemset/ANOVA kernel (Atarashi, Maji, Oyama, AAAI 2019) | Đặc trưng ngẫu nhiên không chệch cho nhân ANOVA | Nền của D3; họ dùng vector dấu ngẫu nhiên | eprints.lib.hokudai.ac.jp/…/aaai19_3875_camera_ready.pdf |
| Gaussian quadrature features (Dao, De Sa, Ré, NeurIPS 2017) | Thay đặc trưng ngẫu nhiên bằng cầu phương xác định | Cùng ý tưởng cầu phương như Q1, cho nhân khác | arxiv.org/pdf/1709.02605 |
| GP classification Laplace (Rasmussen & Williams 2006) | Nền của D2 | D2 chỉ đổi nhân | sách |
| MKL ⇔ group lasso (Bach, Lanckriet, Jordan, ICML 2004) | Q4c | — | theo hiểu biết, chưa mở bản gốc trong phiên |

Kết luận prior art: không hướng nào là một nguyên lý mới. Phần có thể chưa được công bố (trong
phạm vi tìm kiếm của mình) chỉ là tổ hợp cụ thể: đặc trưng cầu phương chính xác của nhân Sobolev
zero‑mean trên thang copula làm từ điển nhóm ba độ trơn. Mình không tuyên bố tính mới.

## 4. Thực nghiệm

### 4.1 Điều kiện
* OpenML, UCI, PMLB, Hugging Face không truy cập được từ môi trường chạy (HTTP 403). Dataset dùng:
  sklearn có sẵn (breast_cancer, wine, digits, diabetes), seaborn‑data qua raw.githubusercontent.com
  (titanic, penguins, mpg, diamonds, tips, healthexp, taxis) và 3 bộ tổng hợp. Danh sách 14 dataset
  này chỉ được dùng nếu có hướng qua Wave 0.
* Primary metric khoá trước: log loss (phân loại), RMSE (hồi quy). Chia 70/30, phân tầng, seed 0–2
  cho Wave 0.

### 4.2 Wave 0: kết quả theo gate (không sửa ngưỡng)

| Hướng | G0.2 log loss/CSAK (≤0.80) | G0.3 RMSE/CSAK (≤1.05 mỗi bộ) diabetes · friedman1 · mixed | G0.4 thời gian fit (trung vị) | Kết luận |
|---|---|---|---|---|
| D1 | **0.53** ✓ | 0.98 ✓ · 1.49 ✗ · 1.21 ✗ | 1.4 s ≤ 6.3 s ✓ | FAIL |
| D2 | 1.64 ✗ | — | 20.7 s ≤ 3×11.9 s ✓ | FAIL |
| D3 | 0.71 ✓ | 1.10 ✗ · 2.74 ✗ · 2.06 ✗ | 0.10 s ✓ | FAIL |
| D4 | **0.51** ✓ | 0.99 ✓ · 1.01 ✓ · **1.18 ✗** | 5.0 s ≤ 6.3 s ✓ | FAIL |

G0.1: 40/40 unit test đạt (gồm hội tụ cầu phương, gradient Laplace khớp sai phân hữu hạn, điều kiện
KKT của FISTA, tính không chệch của D3, sàng lọc tìm đúng cặp thật). Lưu ý thời gian CSAK lấy từ
lần chạy vòng 1 dưới tải máy khác; điều này không đổi kết luận vì không hướng nào FAIL do thời gian.

### 4.3 Bảng mô tả (không phải kiểm định, không dùng cho kết luận)

Trung bình 3 seed, cùng phép chia. Baseline lấy từ lần chạy vòng 1 (`results/main.csv`), khi đó
chúng được tinh chỉnh theo accuracy/R² chứ không theo log loss, nên log loss của chúng có thể bị
bất lợi. Không có kiểm định thống kê nào ở bảng này.

| Phương pháp | breast (log loss) | wine (log loss) | diabetes (RMSE) | friedman1 (RMSE) | mixed (RMSE) |
|---|---|---|---|---|---|
| CSAK | 0.199 | 0.140 | 56.34 | 1.033 | **0.563** |
| D1 | 0.112 | 0.067 | 55.18 | 1.541 | 0.682 |
| D2 | 0.128 | 0.430 | — | — | — |
| D3 | 0.163 | 0.076 | 62.02 | 2.829 | 1.159 |
| D4 | 0.115 | 0.059 | 55.68 | 1.048 | 0.667 |
| GP‑RBF | 0.195 | 0.121 | 55.10 | **1.006** | 0.840 |
| SVM | **0.101** | 0.078 | **54.22** | 1.692 | 1.175 |
| XGBoost | 0.132 | 0.047 | 58.12 | 1.493 | 0.619 |
| LightGBM | 0.213 | **0.013** | 60.70 | 1.512 | 0.625 |
| RandomForest | 0.245 | 0.138 | 58.28 | 2.182 | 0.711 |

Đọc bảng: D4 không thắng ở dataset nào; nó ở nhóm giữa‑trên trên 4/5 dataset và thua XGBoost,
LightGBM, CSAK trên mixed_smoothness. Với 5 dataset nhỏ và 3 seed, bảng này không cho phép kết
luận gì về ưu thế.

### 4.4 Chẩn đoán thất bại
* D1: chỉ cộng tính, nên thua ở bộ có tương tác (friedman1 có $\sin(\pi x_1x_2)$; mixed_smoothness có
  tương tác bước nhảy × độ dốc).
* D2: one‑vs‑rest Laplace với điều chỉnh phương sai cho xác suất quá thận trọng ở wine (log loss
  0.34–0.51 dù accuracy 0.94–1.0). Breast tốt hơn CSAK (0.128 vs 0.199) nhưng trung bình vẫn tệ hơn.
* D3: bỏ đặc trưng ngẫu nhiên đi lại tốt hơn (friedman1 seed 0: RMSE 1.65 khi R=0, 3.09 khi R=1000).
  Phương sai Monte‑Carlo (Mệnh đề Q5b) dưới một phạt L2 chung là nguyên nhân.
* D4: sửa được friedman1 (1.49 → 1.01 lần CSAK) nhờ tìm đúng cặp, nhưng mixed_smoothness vẫn 1.18
  lần. Giả thuyết (chưa kiểm): tương tác bước nhảy × độ dốc cần cơ sở mịn hơn M=3 trong tích tensor;
  mình không thử vì cấu hình đã khoá và kế hoạch cấm thêm vòng điều chỉnh.

### 4.5 Những gì không chạy và lý do
* Wave 1 (14 dataset, 5 seed, 8 baseline gồm 6 baseline mạnh, Wilcoxon + Holm + bootstrap + effect
  size, ablation): không chạy vì không hướng nào qua Wave 0. Mã chạy, lưới baseline và script đã sẵn
  sàng trong `experiments/qsa_*.py`.
* Wave 2 (độ bền, quy mô, dịch chuyển phân phối): không chạy vì Wave 1 không chạy.
* Ablation đã đăng ký thuộc Wave 1 nên cũng không chạy. So sánh D1 với D4 đóng vai một ablation
  không chính thức của phần tương tác.

## 5. Đánh giá cuối

**Xếp loại: Failed.**

Lý do: theo tiêu chí đặt trước, không hướng nào qua Wave 0, nên không có bằng chứng thực nghiệm
nào về ưu thế so với baseline mạnh. Mình không nâng lên "Inconclusive" hay "Promising", vì làm vậy
là đổi tiêu chuẩn sau khi thấy kết quả.

Điều đã được chứng minh hoặc kiểm chứng:
* Q1–Q3, Q5–Q7 trong `qsa_theory.md` (có chứng minh); Q4c dựa vào kết quả đã biết.
* Sửa R1 (loss đúng) giảm log loss khoảng một nửa so với CSAK trên 2 dataset phân loại, đồng thời
  thời gian fit trung vị nhanh hơn khoảng 4.6 lần (D1; riêng wine thì chậm hơn: 7.5 s so với 0.8 s). Đây là cải tiến *so với CSAK*, không phải so với baseline mạnh.

Điều chưa biết:
* D4 có cạnh tranh với SVM/XGBoost/LightGBM/CatBoost trên dữ liệu chưa nhìn hay không. Cách đúng để
  biết là một nghiên cứu mới, đăng ký trước, với cấu hình D4 cố định và tập dataset khác hẳn.
* Giới hạn môi trường: không có OpenML/UCI nên tập dataset nhỏ và lệch về bài toán nhỏ.

Gợi ý nếu tiếp tục (chưa làm, không phải kết quả): (1) thứ bậc kiểu glinternet cho D4;
(2) cơ sở tích tensor thích nghi thay M=3 cố định; (3) thay copula biên bằng biến đổi có phụ thuộc
để xử lý R5.
