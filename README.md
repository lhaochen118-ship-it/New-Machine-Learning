# CSAK – Centered‑Stump ANOVA Kernel machine

Nguyên mẫu nghiên cứu một thuật toán học có giám sát cho **dữ liệu bảng cỡ nhỏ và vừa**, nằm giữa
cây quyết định và phương pháp nhân.

**Ý tưởng trong một câu:** đặt đặc trưng vào không gian thứ hạng (copula); khi đó hiệp phương sai
của một *ensemble vô hạn các stump đã trừ trung bình, ngưỡng đều theo phân vị* đúng bằng nhân
Sobolev bậc 1 trung bình 0, và của các *hàm bản lề đã khử xu hướng* đúng bằng nhân Sobolev bậc 2.
CSAK trộn hai loại này (cộng phần tuyến tính) cho **từng đặc trưng**, ghép bằng nhân tích ANOVA,
giải chính xác bằng quá trình Gauss và học trọng số trộn bằng evidence.

Hệ quả (chứng minh trong [REPORT.md](REPORT.md)):

* bất biến với mọi biến đổi đơn điệu của đặc trưng, như cây;
* mỗi đặc trưng tự chọn "bậc thang" (kiểu cây) hay "trơn" (kiểu spline);
* phân rã Hoeffding/ANOVA **chính xác** của hàm đã học; mọi chỉ số Sobol toàn phần trong $O(n^2d)$;
* độ nhạy của ma trận nhân với $m$ hàng outlier ở đặc trưng bị chặn bởi $O(m/n)$;
* cận tổng quát hoá có tính đến sai số của copula thực nghiệm (DKW).

> **Trạng thái trung thực.** Đây là một *tổ hợp mới có nguyên lý* của các mảnh đã biết
> (stump kernel của Lin & Li 2008, SS‑ANOVA của Wahba, nhân ANOVA trung bình 0 của Durrande et al.
> 2013), không phải một mô hình học máy mới về nguyên lý. Smoke test trên 6 dataset (5 seed)
> **không** cho thấy CSAK ngang hoặc vượt XGBoost/LightGBM/SVM nói chung: nó tốt ở hồi quy với hàm
> trơn hoặc độ trơn hỗn hợp, nhưng kém hơn ở phân loại và chậm hơn ($O(n^3)$). Xem mục 11–13 của
> báo cáo.

## Cài đặt

```bash
pip install -e .                    # chỉ numpy, scipy, scikit-learn
pip install -e ".[experiments,test]"  # thêm xgboost, lightgbm, pandas, pytest
```

## Dùng

```python
from csak import CSAKRegressor, CSAKClassifier

reg = CSAKRegressor(random_state=0).fit(X_train, y_train)
y_hat = reg.predict(X_test)

s = reg.sobol_indices()          # {"variance", "first_order", "total"} theo từng đặc trưng gốc
w = reg.component_weights()      # trọng số stump / linear / hinge đã học cho từng đặc trưng

clf = CSAKClassifier().fit(X_train, y_train)
proba = clf.predict_proba(X_test)
```

Tham số chính: `components` (mặc định `("stump","linear","hinge")`), `max_order`
(`None` = tích đầy đủ, `2` = tương tác bậc ≤2, `1` = cộng tính), `copula_mode`
(`"linear"` hoặc `"step"` cho bất biến đơn điệu chính xác cả lúc dự đoán), `n_bins`
(mật độ ngưỡng học được; thực nghiệm cho thấy dễ quá khớp), `kernel="rbf"` (baseline GP‑RBF).

## Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `csak/kernels.py` | nhân stump, bin, tuyến tính, bản lề; tích phân Gram chính xác |
| `csak/copula.py` | biến đổi copula thực nghiệm (mid‑rank) |
| `csak/model.py` | `CSAKRegressor`, `CSAKClassifier`, evidence + gradient, chỉ số Sobol |
| `tests/test_csak.py` | 19 test: các đồng nhất thức (Bổ đề 1–2), PSD, gradient, Định lý 1 bằng Monte Carlo, bất biến, API |
| `docs/derivations.md` | các phép tính chi tiết |
| `experiments/` | dataset, baseline, script chạy, khôi phục Sobol, tổng hợp bảng |
| `results/` | CSV kết quả thô và `summary.md` |
| `REPORT.md` | báo cáo nghiên cứu 14 mục |

## Tái lập

Mọi seed cố định (0–4), mọi phép chia giống nhau giữa các phương pháp. Trên 4 lõi CPU:

```bash
pytest -q                                              # ~1 phút
cd experiments
python run.py --suite main --jobs 4                    # ~7 phút
CSAK_CACHE_GB=3 python run.py --suite digits --jobs 1  # CSAK trên digits chậm (xem báo cáo)
python run.py --suite ablation --jobs 3
python run.py --suite robust --jobs 4
python sobol_recovery.py
python summarize.py                                    # ghi results/summary.md
```

Phiên bản đã dùng: Python 3.13, numpy 2.5, scipy 1.18, scikit‑learn 1.10, xgboost 3.4,
lightgbm 4.7. Dataset chỉ gồm các bộ đi kèm scikit‑learn và bộ tổng hợp, vì OpenML/UCI không truy
cập được từ môi trường chạy thí nghiệm.

## Kết quả smoke test (tóm tắt)

RMSE (hồi quy, thấp hơn là tốt) và accuracy / log loss (phân loại), trung bình 5 seed:

| dataset | CSAK | GP‑RBF | SVM | XGBoost | LightGBM | RF |
|---|---|---|---|---|---|---|
| diabetes (RMSE) | 55.57 | **54.77** | 54.78 | 57.59 | 60.23 | 57.67 |
| friedman1 (RMSE, sàn 1.0) | 1.063 | **1.013** | 1.735 | 1.547 | 1.563 | 2.220 |
| mixed_smoothness* (RMSE, sàn 0.5) | **0.567** | 0.803 | 1.090 | 0.616 | 0.616 | 0.713 |
| breast_cancer (acc / logloss) | 0.959 / 0.175 | 0.957 / 0.165 | **0.967 / 0.108** | 0.960 / 0.130 | 0.964 / 0.211 | 0.959 / 0.269 |
| wine (acc / logloss) | 0.970 / 0.121 | 0.956 / 0.131 | 0.989 / 0.085 | **0.996** / 0.053 | 0.989 / **0.027** | 0.993 / 0.139 |
| friedman1, biến đổi đơn điệu (RMSE) | **1.063** | 3.435 | 3.766 | 1.547 | 1.563 | 2.225 |
| mixed*, 5% ô outlier (RMSE) | **0.807** | 1.478 | 1.943 | 0.823 | 0.824 | 0.931 |

\* dataset tổng hợp được thiết kế để kiểm tra giả thuyết của CSAK; thắng ở đó không chứng minh
vượt trội nói chung. CSAK chậm hơn SVM/GBDT (1–24 s mỗi lần fit so với 1–6 s kể cả tìm kiếm lưới).
Biến thể cộng tính (`max_order=1`) tốt hơn rõ ở phân loại (log loss 0.048 trên wine, 0.123 trên
breast_cancer).

Bảng đầy đủ: [results/summary.md](results/summary.md).
