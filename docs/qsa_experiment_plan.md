# Kế hoạch thực nghiệm vòng 2 (đăng ký trước khi chạy)

*Viết ngày 2026‑12‑14, trước khi chạy Wave 0. Mọi ngưỡng PASS/FAIL dưới đây không được sửa sau
khi thấy kết quả. Nếu có thay đổi, nó được ghi ở cuối tệp kèm lý do và thời điểm.*

Ghi chú trung thực: trước khi viết tệp này, mình đã chạy một lần kiểm tra tính đúng (seed 0, hai
dataset breast_cancer và wine) cho D1, D2, D3 để chắc mã chạy được. Các con số đó không được
dùng cho gate.

## Primary / secondary metric
* Phân loại: **primary = log loss** (hàm mất mát mà gốc rễ R1 của CSAK làm hỏng);
  secondary = accuracy, AUC (macro OvR).
* Hồi quy: **primary = RMSE**; secondary = R², MAE.
* Chi phí: thời gian fit (gồm cả tìm siêu tham số), thời gian dự đoán.

## Wave 0 — kiểm tra cơ chế (3 hướng song song, độc lập)

| Job | Mục đích | Giả thuyết | Dataset | So với | Cấu hình |
|---|---|---|---|---|---|
| W0‑D1 | Kiểm tra hướng D1 (GAM nhóm lồi trên feature map quantile‑Sobolev) | Hàm mất mát đúng + phạt nhóm lồi sửa R1, R2; primal sửa R4 | breast_cancer, wine, diabetes, friedman1, mixed_smoothness; seed 0,1,2; chia 70/30 | CSAK (vòng 1), LightGBM (tham chiếu) | M=16, α=0.9, 15 λ, CV 5‑fold |
| W0‑D2 | Kiểm tra hướng D2 (CSAK + likelihood Bernoulli, Laplace) | Likelihood đúng + evidence đúng sửa R1 mà giữ tương tác | 2 dataset phân loại ở trên | CSAK | chọn bậc {1,2,đủ} bằng evidence Laplace |
| W0‑D3 | Kiểm tra hướng D3 (đặc trưng tương tác ngẫu nhiên) | Đặc trưng ngẫu nhiên không chệch của nhân CSAK bậc 2 + loss đúng sửa R1, R4 mà vẫn có tương tác | như W0‑D1 | CSAK | M=16, R=1000, L2 chọn bằng CV |

**Gate của mỗi hướng (PASS khi tất cả điều kiện áp dụng được đều đạt):**
* G0.1 Đúng đắn: các unit test của hướng đó đạt (feature map hội tụ về nhân, gradient Laplace
  khớp sai phân hữu hạn, nghiệm FISTA thoả điều kiện tối ưu).
* G0.2 Cơ chế: log loss trung bình (2 dataset phân loại × 3 seed) ≤ 0.8 × của CSAK.
* G0.3 Không làm hỏng hồi quy (D1, D3): RMSE trung bình mỗi dataset hồi quy ≤ 1.05 × của CSAK.
* G0.4 Chi phí: trung vị thời gian fit ≤ của CSAK (D1, D3); ≤ 3 × của CSAK (D2).

FAIL ở một hướng chỉ khoá Wave 1 của chính hướng đó.

## Wave 1 — kiểm chứng khoa học (chỉ các hướng PASS Wave 0)

* Dataset (14, gồm mọi dataset truy cập được, chọn trước khi chạy): phân loại – breast_cancer,
  wine, digits, titanic, penguins, mixed_clf (tổng hợp); hồi quy – diabetes, mpg, diamonds (mẫu
  3000), tips, healthexp, taxis (mẫu 2000, dự đoán fare), friedman1, mixed_smoothness.
  OpenML, UCI và PMLB không truy cập được từ môi trường chạy.
* Seed 0–4, chia 70/30 (phân tầng với phân loại), cùng phép chia cho mọi phương pháp.
* Baseline (8): Logistic/Ridge, SVM‑RBF, RandomForest, ExtraTrees, HistGradientBoosting,
  XGBoost, LightGBM, CatBoost; mạnh = SVM, RF, HistGB, XGBoost, LightGBM, CatBoost. Mỗi baseline
  được tinh chỉnh bằng lưới cố định 3‑fold CV, 4–12 cấu hình (xem `experiments/qsa_methods.py`).
  CSAK vòng 1 cũng được chạy làm đối chứng.
* Kiểm định: với mỗi baseline mạnh B, tính hiệu tương đối trên primary metric
  $r_D = \text{score}_{new}/\text{score}_B - 1$ (trung bình 5 seed) cho từng dataset D; kiểm định
  Wilcoxon signed‑rank một phía trên 14 dataset; hiệu chỉnh Holm trên 6 baseline mạnh. Kèm
  khoảng tin cậy bootstrap 95% của trung vị $r_D$ và hiệu ứng (rank‑biserial).
* **PASS Wave 1 (“vượt ≥3 baseline mạnh”)**: ≥3 baseline mạnh có p (Holm) < 0.05 và trung vị
  $r_D$ < 0.
* **Promising**: không đạt PASS nhưng hạng trung bình trên primary metric nằm trong nhóm 3 phương
  pháp đầu, hoặc vượt có ý nghĩa ≥1 baseline mạnh.
* **FAIL**: còn lại.
* Ablation của hướng được chọn (chạy trong Wave 1, cùng 14 dataset, 5 seed): bỏ copula; chỉ stump;
  chỉ phần trơn; thay phạt nhóm bằng ridge thuần.

## Wave 2 — đánh giá quy mô lớn (chỉ khi Wave 1 PASS)
Độ bền (biến đổi đơn điệu, 5% outlier, 10% thiếu dữ liệu, 10% nhãn nhiễu), mở rộng theo n
(diamonds 1k→16k), dịch chuyển phân phối. Nếu Wave 1 không PASS, Wave 2 không chạy và báo cáo
ghi rõ điều đó.

---

## Thay đổi sau Wave 0 (ghi lúc 2026‑12‑14, sau khi thấy kết quả Wave 0 của D1–D3, trước khi chạy D4)

### Kết quả Wave 0 của D1–D3 theo đúng gate đã đăng ký (không sửa)
Số liệu: `results/round2/wave0.jsonl`, chấm bằng `experiments/qsa_gates_wave0.py` →
`results/round2/wave0_gates.csv`. CSAK lấy từ `results/main.csv`, seed 0–2, cùng phép chia.

| Hướng | G0.2 log loss / CSAK (≤0.8) | G0.3 RMSE / CSAK (≤1.05 mỗi dataset) | G0.4 thời gian | Kết luận |
|---|---|---|---|---|
| D1 QSGroupAdditive | 0.53 ✓ | diabetes 0.98 ✓, friedman1 1.49 ✗, mixed 1.21 ✗ | 1.4 s vs 6.3 s ✓ | **FAIL** (G0.3) |
| D2 LaplaceCSAK | 1.64 ✗ | không áp dụng | 20.7 s vs 3×11.9 s ✓ | **FAIL** (G0.2) |
| D3 QSRandomPairs | 0.71 ✓ | 1.10 ✗, 2.74 ✗, 2.06 ✗ | 0.10 s ✓ | **FAIL** (G0.3) |

G0.1 (unit test) chưa chấm vì cả ba đã FAIL ở gate khác. Theo luật đã đăng ký, Wave 1 của D1, D2, D3
bị khoá và không chạy.

Chẩn đoán (sau khi thấy dữ liệu, chỉ để hiểu, không dùng để cứu các hướng trên):
* D1 sửa được loss (R1) và chi phí (R4) nhưng chỉ cộng tính, nên thua CSAK ở hai bài có tương
  tác mạnh (friedman1 có sin(π x1 x2)).
* D2: one‑vs‑rest Laplace với moderation cho xác suất quá “rụt rè” trên wine (đa lớp).
* D3: thêm 1000 đặc trưng tương tác ngẫu nhiên làm *xấu* hơn bỏ chúng đi (friedman1 seed 0:
  RMSE 3.09 khi có, 1.65 khi R=0, 1.68 khi giảm thang tương tác xuống 0.1). Phương sai Monte‑Carlo
  của xấp xỉ nhân dưới một phạt L2 chung là nguyên nhân; đây là lỗi thiết kế, không phải lỗi mã.

### Một hướng bổ sung duy nhất: D4 QSPairScreen
Đề bài cho phép 3–5 hướng; D4 là hướng thứ 4, được thiết kế **sau khi** thấy chẩn đoán trên, nên
nó không còn “mù” với 5 dataset Wave 0. Để không đổi luật sau khi thấy kết quả:
* D4 chịu **đúng các gate G0.1–G0.4 của D1/D3**, không nới ngưỡng nào.
* Cấu hình cố định trước khi chạy: M=16 cho hiệu ứng chính, cơ sở rút gọn M=3 cho mỗi biến trong
  tích tensor (7 hàm/biến → 49 cột/cặp), tối đa 20 cặp được giữ theo điểm KKT, α=0.9, 15 λ, CV 5‑fold.
  Không chạy lưới siêu tham số nào khác cho D4.
* Nếu D4 PASS Wave 0, Wave 1 chạy đúng như trên (14 dataset, 5 seed, 8 baseline, luật PASS/Promising/
  FAIL không đổi). Vì 5 dataset Wave 0 đã được nhìn, báo cáo thêm một phân tích độ nhạy **phụ**
  trên 9 dataset còn lại (không thay luật chính).
* Đây là thay đổi duy nhất. Nếu D4 FAIL Wave 0, nghiên cứu dừng ở mức Failed và báo cáo như vậy;
  không thiết kế thêm hướng nào nữa.

### Kết quả Wave 0 của D4 (ghi sau khi chạy)
G0.1 ✓ (40/40 test). G0.2 ✓ (log loss 0.51 lần CSAK). G0.3 ✗: diabetes 0.99 ✓, friedman1 1.01 ✓,
mixed_smoothness **1.18** ✗. G0.4 ✓ (5.0 s so với 6.3 s). **D4 FAIL.**

Theo điều khoản ở trên, nghiên cứu dừng: Wave 1 và Wave 2 không chạy, đánh giá cuối là **Failed**.
Chi tiết và bảng mô tả: `docs/qsa_research_report.md`.
