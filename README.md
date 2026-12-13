# Cut-Cone Kriging (CCK)

Branch này chứa một thuật toán học có giám sát cho dữ liệu dạng bảng, kèm chứng minh toán học, mã nguồn Python, unit test và smoke test trên CPU.

* Báo cáo nghiên cứu đầy đủ (bài toán, prior art, chứng minh, thực nghiệm, kết luận): [docs/REPORT.md](docs/REPORT.md)
* Kết quả thô của các lần chạy: [experiments/results/](experiments/results/)

> Trạng thái: nguyên mẫu nghiên cứu, chưa qua bình duyệt. Các con số bên dưới là smoke test trên dữ liệu nhỏ, không phải benchmark. Chúng không chứng minh CCK ngang hay hơn XGBoost, LightGBM, SVM hay Random Forest nói chung.

## Thuật toán là gì

CCK là một phương pháp kernel mà **hình học của kernel được học từ nhãn bằng một bài toán lồi, ở độ phân giải từng ngưỡng của từng đặc trưng**.

1. Mỗi đặc trưng được đổi sang tọa độ hạng và chia thành `n_bins` ô. Mỗi ô của mỗi đặc trưng là một "nhát cắt" mang một trọng số không âm.
2. Khoảng cách giữa hai điểm là tổng trọng số của các nhát cắt nằm giữa chúng (một metric cắt, tức khoảng cách L1 sau khi bóp méo đơn điệu từng trục).
3. Trọng số được học bằng bình phương tối thiểu không âm (NNLS): hồi quy nửa bình phương hiệu nhãn của các cặp điểm gần nhau theo độ dài mà cặp đó cắt qua từng ô. Lặp 4 vòng, mỗi vòng lấy trung bình trọng số cũ và mới.
4. Dự đoán bằng kriging thường (bộ dự đoán tuyến tính không chệch tốt nhất) với kernel `exp(-D / ell)`. Hai tham số còn lại (`ell` và nugget) được chọn bằng sai số leave-one-out chính xác, có công thức đóng.

## Giải quyết bài toán gì

* Hồi quy và phân loại trên dữ liệu bảng cỡ nhỏ và vừa (vài trăm tới vài nghìn dòng).
* Kết hợp hai ưu điểm thường không đi cùng nhau: bất biến với biến đổi đơn điệu của đặc trưng và tự giảm trọng số đặc trưng thừa (như cây), với nội suy trơn và nghiệm đóng (như kernel).
* Không có bước tối ưu không lồi theo gradient, không có tốc độ học, không có số cây. Mặc định dùng được ngay.

## Nguyên lý hoạt động và nền tảng toán học

Chi tiết và chứng minh ở [docs/REPORT.md](docs/REPORT.md), mục 7 và 8. Tóm tắt:

| Kết quả | Nội dung | Trạng thái |
|---|---|---|
| Định lý 8.1 | `exp(-D_g / ell)` là kernel xác định dương với mọi độ đo cắt `g >= 0` | kinh điển |
| Định lý 8.2 | Kernel bằng xác suất hai điểm cùng ô của một phân hoạch ngẫu nhiên theo trục với cường độ ngưỡng `g` | đã biết |
| Mệnh đề 8.3 | Nửa bình phương gia số của nhãn xấp xỉ tuyến tính theo độ dài cắt, nên `g` là nghiệm của một hồi quy tuyến tính không âm | kinh điển |
| Định lý 8.4 | Bài toán NNLS lồi, nghiệm duy nhất, ước lượng vững với trọng số chọn cặp cố định | tự chứng minh, kỹ thuật chuẩn |
| Mệnh đề 8.5 | Đặc trưng thừa độc lập nhận trọng số quần thể bằng 0 | tự chứng minh |
| Mệnh đề 8.6 | Với hàm kiểu XOR, cặp ngẫu nhiên cho hệ số góc bằng 0, cặp gần nhau thì không: tính cục bộ là bắt buộc | tự chứng minh |
| Mệnh đề 8.7 | Trong chế độ tuyến tính cục bộ, phép lặp trần dao động chu kỳ 2; lấy trung bình chính là phép lặp Heron và hội tụ về metric tỉ lệ với độ nhạy của hàm theo từng trục | tự chứng minh |
| Định lý 8.8 | Kriging thường là BLUP; phần dư leave-one-out có công thức đóng | kinh điển |
| Định lý 8.9 | Khi `ell` lớn, mô hình tiến về mô hình cộng tính; `ell` điều khiển bậc tương tác | tự chứng minh, liên quan kết quả đã biết |
| Mệnh đề 8.10 | Dự đoán bất biến với biến đổi đơn điệu ngặt của từng đặc trưng và đẳng biến affine theo nhãn | tự chứng minh |

Chưa chứng minh: tính vững và tốc độ hội tụ của thủ tục đầy đủ khi láng giềng được chọn theo chính metric đang học.

**Có thực sự mới không?** Dạng kernel, không gian hàm, kriging và ý tưởng chung "học metric từ hiệu nhãn của láng giềng" đều đã có. Điểm theo tra cứu của tôi chưa thấy ở đâu là: ước lượng một metric cắt phi tham số theo từng ngưỡng bằng một bài toán NNLS hồi quy variogram, dùng làm kernel kriging, cùng phân tích điểm bất động kiểu Heron. Đây là một tổ hợp mới trong họ kernel, không phải một mô hình tính toán mới về nền tảng. Xem mục 3 và mục 15 của báo cáo.

## Cài đặt

Cần Python 3.9 trở lên. Thư viện lõi chỉ dùng NumPy, SciPy và scikit-learn.

```bash
git clone -b cut-cone-kriging https://github.com/lhaochen118-ship-it/New-Machine-Learning.git
cd New-Machine-Learning
pip install -e .                               # thư viện lõi
pip install -r requirements-experiments.txt    # thêm cho thực nghiệm và test
pip install --no-deps ISLP                     # chỉ để lấy các file CSV đi kèm gói này
```

Đã chạy với Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.10, XGBoost 3.4, LightGBM 4.7. Các phiên bản khác chưa được kiểm thử.

## Cách sử dụng

```python
from sklearn.datasets import make_friedman1
from sklearn.model_selection import train_test_split
from cck import CCKRegressor, CCKClassifier

X, y = make_friedman1(n_samples=1000, noise=1.0, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

model = CCKRegressor()               # mặc định: metric="cut", n_bins=8, n_neighbors=12, n_rounds=4
model.fit(X_train, y_train)
print(model.score(X_test, y_test))   # R^2
print(model.feature_importances_)    # tỉ lệ khối lượng cắt của từng đặc trưng
print(model.ell_, model.nugget_)     # tầm và nugget do leave-one-out chọn

clf = CCKClassifier().fit(X_train, y_train > y_train.mean())
print(clf.predict(X_test)[:5], clf.predict_proba(X_test)[:2])
```

Tham số chính:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `metric` | `"cut"` | `"cut"` một trọng số cho mỗi ô; `"feature"` một trọng số cho mỗi đặc trưng; `"uniform"` không học; `"auto"` chọn bằng cross-validation |
| `n_bins` | 8 | số ô trên trục hạng của mỗi đặc trưng |
| `n_neighbors` | 12 | số láng giềng mỗi điểm để tạo cặp gần |
| `n_rounds` | 4 | số vòng lặp điểm bất động |
| `max_points` | 4000 | số điểm tối đa dùng cho kriging (lấy mẫu con nếu nhiều hơn) |

Các bộ ước lượng tuân theo giao diện scikit-learn (`fit`, `predict`, `predict_proba`, `score`, `get_params`, `clone`, dùng được trong `cross_val_score` và `Pipeline`). Không cần chuẩn hóa đặc trưng. Đặc trưng phân loại cần được mã hóa số trước (ví dụ one-hot).

## Cách chạy test và smoke test

```bash
pytest -q                                  # 36 unit test, vài giây
python -m experiments.theory_checks        # kiểm tra số cho các định lý và mệnh đề
python -m experiments.smoke_test           # CCK so với SVM, XGBoost, LightGBM, Random Forest (khoảng 4 phút, 4 nhân)
python -m experiments.ablation             # các biến thể của CCK (khoảng 11 phút)
python -m experiments.gp_reference         # mốc tham chiếu Gaussian process ARD (khoảng 35 phút)
python -m experiments.smoke_test --datasets steps wine --seeds 0 --tag quick   # chạy nhanh một phần
```

Cấu hình (seed, tỉ lệ chia, lưới của baseline) nằm trong [experiments/config.json](experiments/config.json). Mọi phương pháp dùng chung một phép chia train/test cho mỗi seed. Mọi lựa chọn siêu tham số chỉ dùng phần train. Dữ liệu là dữ liệu tổng hợp hoặc dữ liệu công khai đi kèm các gói scikit-learn, ISLP và river, nên không cần mạng khi chạy.

## Kết quả ban đầu

Smoke test trên CPU, 20 bộ dữ liệu nhỏ (n train từ 124 tới 1400), 3 seed, cùng phép chia 70/30 cho mọi phương pháp. CCK chạy với cấu hình mặc định, không chỉnh. Điểm thấp hơn là tốt hơn, số in đậm là tốt nhất trên dòng. Bộ có dấu (P) đã được dùng trong lúc thiết kế thuật toán nên kết quả trên đó lạc quan hơn thực tế.

Hồi quy, nRMSE (RMSE chia độ lệch chuẩn của nhãn train):

| Bộ dữ liệu | CCK | SVM | XGBoost | LightGBM | Random Forest |
|---|---:|---:|---:|---:|---:|
| friedman1 (P) | **0.2262** | 0.2697 | 0.2554 | 0.2517 | 0.3678 |
| friedman2 | 0.3006 | **0.2979** | 0.3264 | 0.3290 | 0.3192 |
| friedman3 | **0.3252** | 0.4055 | 0.3562 | 0.3584 | 0.3664 |
| steps (P) | 0.2807 | 0.5425 | 0.2874 | 0.2912 | **0.2754** |
| diabetes (P) | 0.7373 | **0.7081** | 0.7941 | 0.7780 | 0.7630 |
| auto\_mpg (P) | **0.3515** | 0.3685 | 0.3672 | 0.3627 | 0.3624 |
| carseats | 0.4128 | **0.4004** | 0.5106 | 0.4933 | 0.5459 |
| college | 0.4308 | **0.4191** | 0.4235 | 0.4228 | 0.4256 |
| credit | **0.1159** | 0.1475 | 0.1901 | 0.1981 | 0.2302 |
| hitters | 0.5050 | 0.5567 | **0.4693** | 0.5444 | 0.4834 |
| wage | 0.8163 | **0.7965** | 0.8572 | 0.8342 | 0.8808 |
| bikeshare | **0.2641** | 0.6735 | 0.2765 | 0.2774 | 0.3294 |

Phân loại, tỉ lệ lỗi:

| Bộ dữ liệu | CCK | SVM | XGBoost | LightGBM | Random Forest |
|---|---:|---:|---:|---:|---:|
| checkerboard (P) | **0.0919** | 0.5000 | 0.1526 | 0.1674 | 0.3756 |
| breast\_cancer | 0.0409 | **0.0312** | 0.0370 | 0.0429 | 0.0390 |
| wine (P) | 0.0247 | 0.0062 | 0.0123 | 0.0062 | **0.0000** |
| digits | 0.0222 | **0.0191** | 0.0302 | 0.0259 | 0.0290 |
| orange\_juice | **0.1693** | 0.1724 | 0.1994 | 0.1931 | 0.2077 |
| phishing (P) | **0.0738** | 0.0809 | 0.0836 | 0.0889 | 0.0800 |
| segment | 0.0267 | 0.0372 | **0.0261** | 0.0267 | 0.0289 |
| banana | 0.0944 | **0.0833** | 0.1106 | 0.1056 | 0.1044 |

Hạng trung bình (1 là tốt nhất) và số bộ dữ liệu CCK tốt hơn / bằng / kém hơn từng baseline:

| Nhóm | CCK | SVM | XGBoost | LightGBM | Random Forest | so với SVM | so với XGBoost | so với LightGBM | so với Random Forest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cả 20 bộ | 2.08 | 2.83 | 3.25 | 3.40 | 3.45 | 11 / 0 / 9 | 15 / 0 / 5 | 17 / 1 / 2 | 15 / 0 / 5 |
| 7 bộ phát triển | 1.86 | 3.64 | 3.57 | 3.36 | 2.57 | 5 / 0 / 2 | 6 / 0 / 1 | 6 / 0 / 1 | 5 / 0 / 2 |
| 13 bộ giữ lại | 2.19 | 2.38 | 3.08 | 3.42 | 3.92 | 6 / 0 / 7 | 9 / 0 / 4 | 11 / 1 / 1 | 10 / 0 / 3 |

**Đọc các con số này thế nào** (phân tích đầy đủ ở mục 11, 12 và 15 của [báo cáo](docs/REPORT.md)):

* CCK có hạng trung bình tốt nhất trong năm phương pháp, nhưng trên 13 trong 20 bộ khoảng cách giữa CCK và baseline tốt nhất nhỏ hơn một độ lệch chuẩn giữa các seed. CCK hơn rõ trên 5 bộ có đặc trưng thừa, tương tác hoặc ngưỡng (checkerboard, friedman1, friedman3, credit, bikeshare).
* **CCK thua** baseline tốt nhất trên 12 trong 20 bộ, rõ nhất ở breast\_cancer, digits, banana, hitters và wine. Trên 13 bộ giữ lại, SVM với một lưới nhỏ thắng CCK trên 7 bộ.
* **Thứ hạng tốt chủ yếu không đến từ cơ chế mới.** Biến thể không học metric (`metric="uniform"`, chỉ gồm các thành phần đã biết) đạt hạng trung bình 1.88 so với cùng bốn baseline. Bước học độ đo cắt giúp nhiều ở vài bộ (checkerboard từ 0.42 xuống 0.09, steps từ 0.36 xuống 0.28) và làm hại nhẹ ở 8 bộ khác (digits từ 0.014 lên 0.022).
* **Gaussian process ARD chuẩn chính xác hơn CCK** trên 8 trong 12 bộ hồi quy. CCK chỉ hơn rõ trên hàm có ngưỡng, và huấn luyện nhanh hơn khoảng 24 lần.
* Một trọng số cho mỗi ngưỡng (`cut`) không hơn một trọng số cho mỗi đặc trưng (`feature`): tốt hơn trên 8 bộ, kém hơn trên 10 bộ.
* Giảm chấn, lặp nhiều vòng và dùng cặp gần nhau đều cần thiết, đúng như lý thuyết dự đoán: bỏ mỗi thứ làm kết quả xấu đi trên 16 trong 20 bộ.
* Thời gian huấn luyện của CCK là 1.8 tới 3.6 giây khi có 1050 tới 1400 điểm train, chậm hơn các baseline từ vài lần tới hơn mười lần ở cỡ dữ liệu đó, và tăng bậc ba theo số điểm.
* Không chạy CatBoost. Dữ liệu lấy từ các gói Python vì máy chủ OpenML và UCI không truy cập được từ môi trường chạy thử.

**Kết luận ngắn.** Cơ chế hoạt động đúng như phần toán mô tả và có ích ở một chế độ hẹp (ít đặc trưng có ích, có ngưỡng và tương tác, dữ liệu nhỏ). Chưa có bằng chứng rằng nó cạnh tranh được với XGBoost, LightGBM hay CatBoost nói chung, và chưa đủ cơ sở cho một bài báo ở hội nghị hạng đầu.

## Cấu trúc thư mục

```
cck/core.py                  lõi số: tọa độ hạng, độ dài cắt, NNLS, điểm bất động, kriging, leave-one-out
cck/estimators.py            CCKRegressor, CCKClassifier (giao diện scikit-learn)
experiments/datasets.py      bộ nạp 20 bộ dữ liệu
experiments/common.py        chia dữ liệu, baseline, thước đo
experiments/config.json      cấu hình tái lập
experiments/smoke_test.py    so sánh với baseline
experiments/ablation.py      ablation
experiments/gp_reference.py  mốc tham chiếu Gaussian process ARD
experiments/theory_checks.py kiểm tra số các kết quả lý thuyết
experiments/results/         kết quả (JSON và bảng Markdown)
tests/                       unit test
docs/REPORT.md               báo cáo nghiên cứu và kết luận
```
