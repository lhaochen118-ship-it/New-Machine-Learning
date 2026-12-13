# Cut-Cone Kriging (CCK)

**Báo cáo nghiên cứu.** Học một metric cắt (cut metric) phi tham số từ gia số của nhãn bằng một bài toán bình phương tối thiểu không âm, rồi dự đoán bằng kriging thường (ordinary kriging) với hiệu chỉnh leave-one-out dạng đóng.

Trạng thái của tài liệu: bản nháp nghiên cứu, chưa qua bình duyệt. Mỗi kết quả toán học bên dưới đều ghi rõ nó là kết quả kinh điển, kết quả đã biết, hệ quả sơ cấp do tôi tự chứng minh, hay mới chỉ là giả thuyết.

## Mục lục

1. [Phát biểu bài toán](#1-phát-biểu-bài-toán)
2. [Động lực nghiên cứu](#2-động-lực-nghiên-cứu)
3. [Các công trình liên quan](#3-các-công-trình-liên-quan)
4. [Hạn chế của các phương pháp hiện tại](#4-hạn-chế-của-các-phương-pháp-hiện-tại)
5. [Ý tưởng mới](#5-ý-tưởng-mới)
6. [Cơ chế cốt lõi](#6-cơ-chế-cốt-lõi)
7. [Xây dựng mô hình toán học](#7-xây-dựng-mô-hình-toán-học)
8. [Định lý, bổ đề và chứng minh](#8-định-lý-bổ-đề-và-chứng-minh)
9. [Phân tích độ phức tạp](#9-phân-tích-độ-phức-tạp)
10. [Thiết kế thực nghiệm](#10-thiết-kế-thực-nghiệm)
11. [Kết quả smoke test](#11-kết-quả-smoke-test)
12. [Phân tích kết quả](#12-phân-tích-kết-quả)
13. [Hạn chế hiện tại](#13-hạn-chế-hiện-tại)
14. [Hướng nghiên cứu tiếp theo](#14-hướng-nghiên-cứu-tiếp-theo)
15. [Kết luận nghiên cứu](#15-kết-luận-nghiên-cứu)
16. [Tài liệu tham khảo](#16-tài-liệu-tham-khảo)

---

## 1. Phát biểu bài toán

Cho mẫu huấn luyện $`(x_i, y_i)_{i=1}^n`$ với $`x_i \in \mathbb{R}^d`$ là dữ liệu dạng bảng (các đặc trưng có thang đo khác nhau, có đặc trưng thừa, có ngưỡng và tương tác) và $`y_i`$ là số thực (hồi quy) hoặc nhãn lớp (phân loại). Cần một bộ dự đoán $`\hat f`$ thỏa đồng thời bốn yêu cầu:

1. **Bất biến theo thang đo.** Thay một đặc trưng bằng một hàm đơn điệu ngặt của nó (log, lũy thừa, đổi đơn vị) không làm đổi dự đoán. Cây quyết định có tính chất này, các phương pháp kernel thông thường thì không.
2. **Thích nghi theo ngưỡng.** Độ nhạy của hàm mục tiêu theo từng đặc trưng, và theo từng vùng giá trị của đặc trưng đó, phải được học từ dữ liệu.
3. **Huấn luyện bằng các bước lồi hoặc có nghiệm đóng.** Không dùng tối ưu không lồi theo gradient, ít siêu tham số, kết quả tất định.
4. **Mạnh ở chế độ mẫu nhỏ và vừa** (vài trăm đến vài nghìn điểm), nơi mỗi điểm dữ liệu đều quý và nội suy trơn có lợi hơn hàm hằng từng khúc.

Câu hỏi nghiên cứu trung tâm:

> Có thể học hình học (metric) của một phương pháp kernel ở độ phân giải từng ngưỡng như cây quyết định, một cách phi tham số, bằng một bài toán lồi, trực tiếp từ nhãn hay không?

## 2. Động lực nghiên cứu

Hai họ phương pháp mạnh nhất trên dữ liệu bảng có ưu điểm bù nhau.

* **Tập hợp cây** (Random Forest, XGBoost, LightGBM, CatBoost) tự chọn đặc trưng và ngưỡng, bất biến với biến đổi đơn điệu, nhưng hàm dự đoán là hằng từng khúc, việc tìm cây là tham lam và không lồi, và chất lượng phụ thuộc nhiều siêu tham số.
* **Kernel và Gaussian process** (SVM, kernel ridge, kriging) có nghiệm đóng, nội suy trơn, có công thức leave-one-out chính xác, nhưng chất lượng phụ thuộc hoàn toàn vào metric. Metric đẳng hướng hỏng khi có đặc trưng thừa. Automatic relevance determination (ARD) học một thang cho mỗi đặc trưng bằng cực đại hợp lý biên, là bài toán không lồi tốn $`O(n^3)`$ cho mỗi bước gradient, và vẫn không bất biến với biến đổi đơn điệu.

Cầu nối giữa hai họ đã được biết: một phân hoạch ngẫu nhiên theo trục sinh ra một kernel, cụ thể kernel bằng xác suất hai điểm rơi vào cùng một ô (Rahimi & Recht 2007; Balog và cộng sự 2016; Davies & Ghahramani 2014; Scornet 2016). Điều còn thiếu là một cách **ước lượng trực tiếp cường độ cắt** của phân hoạch đó từ nhãn, ở mức từng ngưỡng, mà không phải trồng cây. Quan sát xuất phát của công trình này:

> Với trường ngẫu nhiên hằng từng khúc trên một phân hoạch ngẫu nhiên, nửa bình phương gia số của nhãn giữa hai điểm gần nhau có kỳ vọng xấp xỉ **tuyến tính** theo "độ dài mà đoạn nối hai điểm cắt qua từng ô ngưỡng". Vì vậy cường độ cắt là nghiệm của một bài toán hồi quy tuyến tính với ràng buộc không âm.

## 3. Các công trình liên quan

Phần này dựa trên một đợt tra cứu tài liệu có giới hạn thời gian. Tôi không kết luận "mới" chỉ vì không thấy trùng tên. Với từng thành phần của CCK, tôi nêu công trình gần nhất mà tôi tìm được và chỗ khác nhau về cơ chế.

**(a) Kernel từ phân hoạch ngẫu nhiên. Dạng kernel của CCK là đã biết.** Random binning features (Rahimi & Recht 2007) và Mondrian kernel (Balog và cộng sự 2016) cho kernel Laplace $`\exp(-\lVert x-x'\rVert_1/\ell)`$. Stump kernel (Lin & Li 2008) là $`-\lVert x-x'\rVert_1`$ cộng hằng số. Random forest kernel (Breiman 2000; Davies & Ghahramani 2014; Scornet 2016) và giới hạn kernel của BART (Linero 2017) cùng họ. Trường ngẫu nhiên mosaic (Schwab, Schlather & Potthoff 2018) là mô hình xác suất tương ứng. Các công trình này **không học** cường độ cắt theo từng ngưỡng từ nhãn bằng hồi quy gia số.

**(b) Ước lượng variogram trong địa thống kê.** Variogram thực nghiệm và kriging là kinh điển (Matheron 1963; Cressie 1993; Chilès & Delfiner 2012; Stein 1999). Shapiro & Botha (1991) khớp variogram phi tham số bằng bình phương tối thiểu có ràng buộc, nhưng theo một biến khoảng cách vô hướng trong không gian 2 đến 3 chiều. Sampson & Guttorp (1992) học một phép biến dạng không gian từ hiệp phương sai lặp lại. Cả hai không học một metric nhiều chiều theo ngưỡng cho bài toán học có giám sát.

**(c) Học trọng số đặc trưng từ hiệu nhãn của các cặp gần nhau. Đây là nhóm gần CCK nhất về cơ chế.**

* Relief, ReliefF, RReliefF (Kira & Rendell 1992; Kononenko 1994; Robnik-Šikonja & Kononenko 2003) cộng dồn hiệu đặc trưng của láng giềng theo hiệu nhãn. Kết quả là điểm xếp hạng đặc trưng, không phải nghiệm của một bài toán hồi quy lồi và không phải một metric dùng cho kernel.
* Gamma test và Delta test (Stefánsson, Končar & Jones 1997; Evans & Jones 2002; Pi & Peterson 1994) hồi quy nửa bình phương hiệu nhãn theo bình phương khoảng cách láng giềng để ước lượng phương sai nhiễu qua hệ số chặn. CCK dùng đúng loại hồi quy này nhưng lấy **hệ số góc theo từng nhát cắt** làm metric.
* NPDR (Le, Dawkins & McKinney 2020) hồi quy hiệu nhãn theo hiệu từng đặc trưng trên các cặp láng giềng, có bản chính quy hóa. Mục đích là chọn đặc trưng, một hệ số cho mỗi đặc trưng, không ràng buộc để tạo metric và không dùng cho dự đoán.
* SDPP (Zhu, Similä & Corona 2013) học phép chiếu tuyến tính sao cho khoảng cách sau chiếu khớp khoảng cách nhãn của các cặp láng giềng. Metric là Mahalanobis (tuyến tính), không theo ngưỡng.
* I-RELIEF và LOGO (Sun 2007; Sun, Todorovic & Goodison 2010) lặp điểm bất động giữa trọng số đặc trưng và láng giềng tính theo trọng số đó, dùng logistic loss cho phân loại. CCK có vòng lặp điểm bất động tương tự về tinh thần, khác ở mục tiêu (variogram), ở độ phân giải (theo ngưỡng) và ở phân tích dao động chu kỳ 2 cùng phép giảm chấn Heron.
* MLKR (Weinberger & Tesauro 2007) học metric Mahalanobis bằng cách cực tiểu sai số leave-one-out của kernel regression, là bài toán không lồi.
* Boosted similarity-sensitive coding và parameter-sensitive hashing (Shakhnarovich, Viola & Darrell 2003; Shakhnarovich 2005) chọn các ngưỡng theo trục bằng boosting để các cặp "giống nhau về nhãn" ít bị cắt. Đây là công trình gần nhất về ý "học metric từ các nhát cắt theo trục", nhưng bằng boosting tham lam trên cặp đã gán nhãn giống hoặc khác, không phải một hồi quy variogram lồi.

**(d) Học kernel.** Kernel alignment và alignf (Cortes, Mohri & Rostamizadeh 2012) học tổ hợp không âm của các kernel cơ sở bằng quy hoạch toàn phương. Mục tiêu của CCK khác: khớp **semivariogram cục bộ** bằng tổ hợp không âm của các **nửa metric cắt**, rồi mũ hóa. Srebro & Ben-David (2006) cho chặn tổng quát hóa cho SVM với họ kernel có giả chiều hữu hạn, áp dụng được cho họ kernel của CCK (xem Nhận xét 8.11).

**(e) Không gian hàm.** Highly Adaptive Lasso và Highly Adaptive Ridge (Benkeser & van der Laan 2016; Schuler và cộng sự 2024) dùng cơ sở là tích các hàm chỉ thị ngưỡng tại các điểm dữ liệu. Không gian hàm của kernel tích Laplace trên tọa độ hạng rất gần họ này. CCK không tuyên bố không gian hàm mới.

**(f) Học đặc trưng trong máy kernel.** Recursive Feature Machines dùng average gradient outer product (Radhakrishnan và cộng sự 2024; xRFM 2025; Trivedi và cộng sự 2014; Kpotufe & Boularias 2012) lặp giữa việc khớp kernel và việc đặt lại metric theo gradient của hàm đã khớp. Mệnh đề 8.7 cho thấy điểm bất động của CCK cũng là một metric độ nhạy (tỉ lệ với $`|\partial_j f|`$), nhưng CCK lấy nó từ hồi quy gia số của nhãn thô, không cần khớp mô hình trước, và theo chuẩn $`\ell_1`$ theo ngưỡng thay vì Mahalanobis.

**(g) Input warping cho Gaussian process** (Snoek và cộng sự 2014; Xiong và cộng sự 2007) học một phép bóp méo đơn điệu cho từng trục bằng hợp lý biên, với họ tham số (Beta CDF hoặc tuyến tính từng khúc), là bài toán không lồi. CCK cũng cho một phép bóp méo đơn điệu tuyến tính từng khúc, nhưng lấy từ bài toán lồi.

**(h) Gaussian process cộng tính và giới hạn phẳng** (Duvenaud, Nickisch & Rasmussen 2011; Durrande, Ginsbourger & Roustant 2012; Lu, Boukouvalas & Hensman 2022; Barthelmé và cộng sự 2023) liên quan tới Định lý 8.9.

**(i) Bình phương tối thiểu không âm** (Slawski & Hein 2013) cho thấy NNLS tự chính quy hóa và cho nghiệm thưa mà không cần tham số phạt, là lý do CCK không có tham số chính quy hóa ở bước học metric.

**Định vị trung thực.** Theo những gì tôi tra cứu được, tuyên bố có thể bảo vệ là:

> CCK là phương pháp đầu tiên mà tôi biết ước lượng một metric cắt ($`\ell_1`$) phi tham số theo từng ngưỡng bằng **một** bài toán NNLS hồi quy variogram trên gia số nhãn của các cặp gần nhau, và dùng metric đó làm kernel cho kriging thường. Phân tích điểm bất động (ánh xạ đối hợp, giảm chấn Heron, metric độ nhạy $`\ell_1`$) theo tôi biết chưa được phát biểu ở dạng này.

CCK **không** mới ở các điểm sau: dạng kernel, không gian hàm, ý tưởng chung "học metric từ hiệu nhãn của láng giềng", kriging và công thức leave-one-out. Đây là một tổ hợp mới bên trong họ kernel và Gaussian process, không phải một mô hình tính toán mới về nền tảng.

## 4. Hạn chế của các phương pháp hiện tại

| Phương pháp | Hạn chế liên quan tới bài toán ở mục 1 |
|---|---|
| SVM, kernel ridge với RBF | Metric đẳng hướng sau chuẩn hóa. Nhạy với đặc trưng thừa và với thang đo. Không bất biến với biến đổi đơn điệu. |
| Gaussian process với ARD | Một thang cho mỗi đặc trưng, không theo ngưỡng. Hợp lý biên không lồi, $`O(n^3)`$ mỗi bước, nhiều cực trị địa phương khi $`d`$ lớn. |
| Random Forest | Hàm hằng từng khúc, ngoại suy và nội suy kém trên hàm trơn. Tách tham lam. |
| XGBoost, LightGBM, CatBoost | Rất mạnh khi $`n`$ lớn. Ở mẫu nhỏ cần chỉnh tốc độ học, độ sâu, số cây. Hàm hằng từng khúc. |
| Relief, NPDR, Gamma test | Chỉ cho điểm quan trọng của đặc trưng hoặc ước lượng nhiễu, không cho bộ dự đoán và không cho metric theo ngưỡng. |
| MLKR, input warping | Học metric bằng tối ưu không lồi. |
| Mondrian kernel, random forest kernel | Kernel cố định hoặc lấy từ cây đã trồng, không ước lượng cường độ cắt bằng bài toán lồi. |

## 5. Ý tưởng mới

**Cut-Cone Kriging** gồm ba ý ghép lại.

1. **Metric là một độ đo trên các nhát cắt.** Mỗi đặc trưng được đưa về tọa độ hạng. Trục hạng của mỗi đặc trưng được chia thành $`B`$ ô. Mỗi ô $`c`$ mang một trọng số $`g_c \ge 0`$, hiểu là cường độ của các ngưỡng ngẫu nhiên nằm trong ô đó. Khoảng cách giữa hai điểm là tổng cường độ của các ngưỡng tách chúng. Tập các khoảng cách như vậy là một nón lồi con của nón cắt (cut cone, Deza & Laurent 1997), từ đó có tên gọi.
2. **Học độ đo cắt bằng hồi quy gia số không âm.** Hồi quy nửa bình phương hiệu nhãn của các cặp gần nhau theo độ dài cắt qua từng ô, với ràng buộc $`g \ge 0`$. Đây là bài toán lồi, không có tham số chính quy hóa. Vì "gần nhau" phụ thuộc metric, lặp điểm bất động vài vòng với giảm chấn $`g \leftarrow \tfrac12(g + \hat g)`$.
3. **Dự đoán bằng kriging thường** với kernel $`\exp(-D_g/\ell)`$. Hai số còn lại (tầm $`\ell`$ và tỉ lệ nhiễu $`\rho`$) được chọn bằng sai số leave-one-out chính xác, tính theo công thức đóng.

## 6. Cơ chế cốt lõi

### 6.1 Ký hiệu

* **Tọa độ hạng.** Với đặc trưng $`j`$, gọi $`\tilde F_j(v) = \frac{1}{2n}\big(\#\{i: x_{ij} < v\} + \#\{i: x_{ij} \le v\}\big)`$ là hàm phân phối thực nghiệm kiểu hạng giữa (mid-rank). Đặt $`B_j = \min(B, m_j - 1)`$ với $`m_j`$ là số giá trị phân biệt của đặc trưng $`j`$, và

```math
z_j(x) = B_j\,\tilde F_j(x_j) \in [0, B_j].
```

  Đặc trưng hằng có $`B_j = 0`$ và bị bỏ qua. Đặc trưng nhị phân có đúng một ô.

* **Nhát cắt và độ dài cắt.** Một nhát cắt là cặp $`c = (j, b)`$ với $`b \in \{0, \dots, B_j - 1\}`$, ứng với ô $`[b, b+1]`$ trên trục hạng của đặc trưng $`j`$. Tổng số nhát cắt là $`p = \sum_j B_j`$. Độ dài cắt của cặp $`(x, x')`$ qua $`c`$ là

```math
a_c(x, x') = \big|\,[\min(z_j, z_j'),\ \max(z_j, z_j')] \cap [b, b+1]\,\big| \in [0, 1],
\qquad \sum_{b} a_{(j,b)}(x,x') = |z_j(x) - z_j(x')|.
```

* **Độ đo cắt và khoảng cách cắt.** Với $`g \in \mathbb{R}^p_{\ge 0}`$,

```math
D_g(x, x') = \sum_{c} g_c\, a_c(x, x') = \sum_{j=1}^d \big|\Gamma_j(z_j(x)) - \Gamma_j(z_j(x'))\big|,
\qquad \Gamma_j(z) = \int_0^z g_{(j, \lfloor s \rfloor)}\, ds .
```

  Tức $`D_g`$ là khoảng cách $`\ell_1`$ giữa các tọa độ đã bóp méo $`u_j(x) = \Gamma_j(z_j(x))`$, với $`\Gamma_j`$ không giảm và tuyến tính từng khúc.

* **Kernel và bộ dự đoán.** $`k(x, x') = \exp(-D_g(x, x')/\ell)`$, $`C = K + \rho I`$, và

```math
\hat f(x) = \hat\mu + k(x)^\top C^{-1}(y - \hat\mu \mathbf{1}), \qquad
\hat\mu = \frac{\mathbf{1}^\top C^{-1} y}{\mathbf{1}^\top C^{-1}\mathbf{1}} .
```

### 6.2 Thuật toán

```
Đầu vào: X (n x d), y, số ô B = 8, số láng giềng k = 12, số vòng R = 4.

1. Tính tọa độ hạng z và ma trận độ dài cắt (tính theo từng lô cặp).
2. g <- độ đo đều (mỗi đặc trưng tổng khối lượng 1).
3. Lặp r = 1..R:
     P   <- các cặp (i, i') với i' thuộc k láng giềng gần nhất của i theo D_g
     t   <- 1/2 * ||y_i - y_i'||^2 với mọi cặp trong P
     (ĝ, ν̂) <- argmin trên g >= 0, ν >= 0 của  Σ_P ( t - ν - Σ_c g_c a_c )^2      (NNLS, lồi)
     g   <- ĝ nếu r = 1, ngược lại g <- (g + ĝ) / 2                               (giảm chấn)
4. D <- ma trận khoảng cách cắt D_g trên tập huấn luyện.
5. Chọn (ℓ, ρ) cực tiểu sai số leave-one-out chính xác của kriging thường
   (lưới ℓ = median(D) x {1/8, 1/2, 2, 8, 32}, tinh chỉnh thêm ở 1/2 và 2 lần giá trị tốt nhất;
    ρ thuộc 11 giá trị từ 1e-4 đến 10; mỗi ℓ chỉ cần một phân rã trị riêng cho mọi ρ).
6. Tính μ̂ và α = C^{-1}(y - μ̂ 1). Dự đoán: f̂(x) = μ̂ + Σ_i α_i exp(-D_g(x, x_i)/ℓ).
```

Ghi chú cài đặt:

* **Phân loại.** $`y`$ được mã hóa one-hot thành ma trận $`Y \in \{0,1\}^{n \times K}`$. Khi đó $`t = \tfrac12\lVert Y_i - Y_{i'}\rVert^2 = \mathbf{1}\{y_i \ne y_{i'}\}`$. Kriging áp dụng cho từng cột với cùng kernel, dự đoán là cột lớn nhất.
* **Luật khi bằng khoảng cách.** Tọa độ hạng nằm trên lưới nên có nhiều cặp cách đều nhau tuyệt đối. Khoảng cách được làm tròn tới độ chính xác tương đối $`10^{-9}`$, các ứng viên bằng nhau được lấy theo thứ tự chỉ số. Một lượng $`10^{-6}`$ của độ đo đều được cộng vào metric dùng để chọn láng giềng, để phá thế hòa do các ô có trọng số 0 gây ra.
* **Hệ số chặn $`\hat\nu`$** hấp thụ mức nhiễu trong hồi quy nhưng không được dùng làm nugget của kriging, vì với hàm trơn mô hình variogram tuyến tính bị lệch và $`\hat\nu`$ thường bằng 0. Nugget lấy từ leave-one-out.
* **Các họ metric.** `cut` (mặc định, một trọng số cho mỗi ô), `feature` (một trọng số cho mỗi đặc trưng, $`B = 1`$), `uniform` (không học), `auto` (chọn một trong ba bằng cross-validation 3 phần, học lại độ đo trong từng phần).
* **Tập lớn.** Kriging dùng tối đa 4000 điểm (lấy mẫu con ngẫu nhiên nếu nhiều hơn), hiệu chỉnh leave-one-out dùng tối đa 1500 điểm.

## 7. Xây dựng mô hình toán học

### 7.1 Mô hình sinh: trường ngẫu nhiên mosaic theo trục

Trên trục hạng của mỗi đặc trưng $`j`$, trong mỗi ô $`c = (j, b)`$, rải các ngưỡng theo quá trình Poisson với cường độ $`g_c/\ell`$, độc lập giữa các ô và các đặc trưng. Các ngưỡng chia không gian thành các hộp. Gán cho mỗi hộp một giá trị độc lập, kỳ vọng 0, phương sai $`s^2`$. Gọi $`W(x)`$ là giá trị của hộp chứa $`x`$ và giả sử

```math
Y(x) = m + W(x) + \varepsilon, \qquad \mathbb{E}\varepsilon = 0,\ \operatorname{Var}\varepsilon = \sigma^2 .
```

Định lý 8.2 cho $`\operatorname{Cov}(W(x), W(x')) = s^2 \exp(-D_g(x,x')/\ell)`$. Đây là mô hình làm việc để dẫn ra thuật toán, không phải giả định rằng dữ liệu thật sinh ra như vậy.

### 7.2 Từ hiệp phương sai tới hồi quy gia số

Với $`x \ne x'`$ (Mệnh đề 8.3):

```math
\tfrac12\,\mathbb{E}\big(Y(x) - Y(x')\big)^2 = \sigma^2 + s^2\big(1 - e^{-D_g(x,x')/\ell}\big)
\;\approx\; \sigma^2 + \sum_c \theta_c\, a_c(x, x'), \qquad \theta = \frac{s^2}{\ell}\, g ,
```

khi $`D_g(x,x') \ll \ell`$. Vế phải tuyến tính theo $`(\sigma^2, \theta)`$ với các biến giải thích $`a_c \ge 0`$ đã biết, và các hệ số phải không âm. Suy ra ước lượng

```math
(\hat g, \hat\nu) \in \arg\min_{g \ge 0,\ \nu \ge 0}\ \sum_{(i,i') \in P} \Big( \tfrac12 \lVert y_i - y_{i'}\rVert^2 - \nu - \sum_c g_c\, a_c(x_i, x_{i'}) \Big)^2 .
```

Chỉ hướng của $`\theta`$ (tức $`g`$ sai khác một hằng số nhân) được xác định từ hệ số góc. Thang còn lại được nhập vào $`\ell`$ ở bước hiệu chỉnh.

### 7.3 Vì sao cần cặp gần nhau, và vì sao cần điểm bất động

Xấp xỉ tuyến tính chỉ đúng khi $`D_g \ll \ell`$, tức với các cặp gần nhau **theo chính metric đang học**. Mệnh đề 8.6 cho thấy điều này là bắt buộc chứ không chỉ là tiện lợi: với hàm kiểu XOR, hồi quy trên cặp ngẫu nhiên cho hệ số góc đúng bằng 0. Vì tập cặp phụ thuộc $`g`$, ta giải phương trình điểm bất động $`g = T(g)`$, trong đó $`T(g)`$ là nghiệm NNLS trên các cặp láng giềng theo $`D_g`$. Mệnh đề 8.7 cho thấy trong chế độ tuyến tính cục bộ, $`T`$ là một phép đối hợp (lặp trần sẽ dao động chu kỳ 2), và phép lấy trung bình $`g \leftarrow \tfrac12(g + T(g))`$ chính là phép lặp Heron tính căn bậc hai, hội tụ về metric tỉ lệ với $`|\partial_j f|`$.

### 7.4 Vì sao dùng kriging thường và leave-one-out

Với hiệp phương sai đã cho và trung bình hằng chưa biết, bộ dự đoán tuyến tính không chệch tốt nhất là kriging thường (Định lý 8.8). Bộ dự đoán chỉ phụ thuộc $`(\ell, \rho)`$ với $`\rho = \sigma^2/s^2`$, không phụ thuộc $`s^2`$. Sai số leave-one-out của kriging thường có công thức đóng, nên việc chọn $`(\ell, \rho)`$ trên một lưới chỉ tốn vài phân rã trị riêng. Tham số $`\ell`$ còn có ý nghĩa cấu trúc: nó điều khiển bậc tương tác của mô hình (Định lý 8.9).

## 8. Định lý, bổ đề và chứng minh

Quy ước ghi trạng thái: **[kinh điển]** là kết quả sách giáo khoa; **[đã biết]** là kết quả có trong tài liệu gần đây, được chứng minh lại cho đầy đủ; **[sơ cấp, tự chứng minh]** là hệ quả do tôi chứng minh, theo tra cứu của tôi chưa thấy phát biểu ở dạng này, chưa qua bình duyệt; **[giả thuyết]** là chưa chứng minh. Các kiểm tra số tương ứng nằm trong `experiments/theory_checks.py` và `tests/`.

### Định lý 8.1 (xác định dương) [kinh điển]

Với mọi $`g \ge 0`$ và $`\ell > 0`$, hàm $`k(x,x') = \exp(-D_g(x,x')/\ell)`$ là một kernel nửa xác định dương. Nếu các điểm $`u(x_1), \dots, u(x_n)`$ đôi một khác nhau thì ma trận Gram xác định dương ngặt.

*Chứng minh.* $`k(x,x') = \prod_{j=1}^d \exp(-|u_j(x) - u_j(x')|/\ell)`$. Hàm $`h(t) = e^{-|t|/\ell}`$ trên $`\mathbb{R}`$ là hàm đặc trưng của phân phối Cauchy với tham số thang $`1/\ell`$, nên theo định lý Bochner nó xác định dương. Hợp với ánh xạ $`x \mapsto u_j(x)`$ vẫn là kernel nửa xác định dương, và tích Schur của các kernel nửa xác định dương là nửa xác định dương. Về tính ngặt: trên $`\mathbb{R}^d`$, $`\prod_j e^{-|t_j|/\ell}`$ là hàm đặc trưng của tích các phân phối Cauchy, có mật độ dương khắp nơi, nên kernel bất biến tịnh tiến tương ứng xác định dương ngặt trên các điểm phân biệt. $`\blacksquare`$

*Phạm vi.* Phép bóp méo có thể nhập nhiều điểm $`x`$ khác nhau thành một điểm $`u`$ (khi các ô giữa chúng có trọng số 0). Khi đó $`K`$ suy biến. Nugget $`\rho > 0`$ (nhỏ nhất $`10^{-4}`$ trong lưới) bảo đảm $`C = K + \rho I`$ luôn xác định dương ngặt.

*Kiểm tra số.* Trị riêng nhỏ nhất trên 600 kernel cắt ngẫu nhiên là $`-3.3\times10^{-15}`$ (sai số làm tròn).

### Định lý 8.2 (biểu diễn bằng phân hoạch ngẫu nhiên) [đã biết]

Với mô hình ngưỡng Poisson ở mục 7.1, xác suất để $`x`$ và $`x'`$ nằm cùng một hộp bằng $`\exp(-D_g(x,x')/\ell)`$. Do đó $`\operatorname{Cov}(W(x), W(x')) = s^2 \exp(-D_g(x,x')/\ell)`$.

*Chứng minh.* Hai điểm bị tách bởi một ngưỡng $`\tau`$ của đặc trưng $`j`$ khi và chỉ khi $`\tau`$ nằm giữa $`z_j(x)`$ và $`z_j(x')`$. Trong ô $`c`$, phần của đoạn này nằm trong ô có độ dài $`a_c(x,x')`$, nên số ngưỡng tách hai điểm trong ô $`c`$ có phân phối Poisson với trung bình $`g_c a_c/\ell`$. Các ô độc lập, nên tổng số ngưỡng tách hai điểm là Poisson với trung bình $`\sum_c g_c a_c/\ell = D_g/\ell`$, và xác suất bằng 0 là $`e^{-D_g/\ell}`$. Cuối cùng $`\mathbb{E}[W(x)W(x')] = s^2\, \mathbb{P}(\text{cùng hộp})`$ vì các hộp khác nhau mang giá trị độc lập kỳ vọng 0. $`\blacksquare`$

*Ý nghĩa.* Đây là chứng minh thứ hai của tính nửa xác định dương ($`k = \mathbb{E}[\phi(x)^\top\phi(x')]`$ với $`\phi`$ là vectơ chỉ thị hộp), và là cầu nối với cây: $`g_c`$ là "mật độ ngưỡng tách" mà một rừng cây ngẫu nhiên vô hạn sẽ đặt vào ô $`c`$. Trường hợp $`g`$ đều chính là random binning (Rahimi & Recht 2007) và Mondrian kernel (Balog và cộng sự 2016).

*Kiểm tra số.* Mô phỏng 40 000 phân hoạch: sai lệch lớn nhất trên 66 cặp là 0.0033, sai số chuẩn Monte Carlo 0.0025.

### Mệnh đề 8.3 (đồng nhất thức gia số và tuyến tính hóa) [kinh điển]

Trong mô hình mục 7.1, với $`x \ne x'`$ và nhiễu độc lập:

```math
\tfrac12\,\mathbb{E}\big(Y(x) - Y(x')\big)^2 = \sigma^2 + s^2\big(1 - e^{-D_g(x,x')/\ell}\big).
```

Đặt $`\theta = s^2 g/\ell`$ và $`D_\theta = \sum_c \theta_c a_c`$. Khi đó

```math
D_\theta - \frac{D_\theta^2}{2 s^2} \;\le\; s^2\big(1 - e^{-D_g/\ell}\big) \;\le\; D_\theta .
```

*Chứng minh.* $`\tfrac12\mathbb{E}(Y - Y')^2 = \tfrac12[\operatorname{Var}Y + \operatorname{Var}Y' - 2\operatorname{Cov}(Y, Y')] = (s^2 + \sigma^2) - s^2 e^{-D_g/\ell}`$. Bất đẳng thức suy từ $`u - u^2/2 \le 1 - e^{-u} \le u`$ với $`u = D_g/\ell = D_\theta/s^2 \ge 0`$. $`\blacksquare`$

*Ý nghĩa.* Sai số tương đối của xấp xỉ tuyến tính không vượt quá $`D_\theta/(2s^2)`$, nhỏ với các cặp gần nhau. Đây là lý do của bước 3 trong thuật toán.

### Định lý 8.4 (bài toán lồi, nghiệm duy nhất, tính vững) [sơ cấp, tự chứng minh; kỹ thuật chuẩn]

Giả sử $`(X_i, Y_i)`$ độc lập cùng phân phối với $`\mathbb{E}Y^4 < \infty`$. Cho $`w(x,x') \in [0, w_{\max}]`$ là một hàm trọng số đối xứng **cố định** (ví dụ $`w = \mathbf{1}\{D_{g_0}(x,x') \le r\}`$ với $`g_0, r`$ cố định). Đặt $`\tilde a = (a_c)_c \cup (1) \in \mathbb{R}^{p+1}`$, $`T = \tfrac12(Y - Y')^2`$, $`G = \mathbb{E}[w\,\tilde a \tilde a^\top]`$, $`h = \mathbb{E}[w\,\tilde a\, T]`$ với $`(X, Y), (X', Y')`$ độc lập, và giả sử $`G \succ 0`$. Gọi $`f(x) = \mathbb{E}[Y \mid X = x]`$, $`\sigma^2(x) = \operatorname{Var}(Y \mid X = x)`$. Khi đó:

1. Bài toán $`\min_{\theta \ge 0} \mathbb{E}[w\,(T - \theta^\top \tilde a)^2]`$ lồi ngặt và có nghiệm duy nhất $`\theta^\circ`$.
2. $`\theta^\circ`$ cũng là nghiệm duy nhất của $`\min_{\theta \ge 0} \mathbb{E}[w\,(\psi - \theta^\top \tilde a)^2]`$ với

```math
\psi(x, x') = \tfrac12\big(f(x) - f(x')\big)^2 + \tfrac12\big(\sigma^2(x) + \sigma^2(x')\big).
```

   Nói cách khác, $`\theta^\circ`$ là hình chiếu (theo $`L^2(w)`$, lên nón không âm) của nửa bình phương gia số của hàm hồi quy cộng với mức nhiễu.
3. Ước lượng mẫu $`\hat\theta_n`$ (NNLS trên mọi cặp $`i < i'`$ với trọng số $`w`$) hội tụ hầu chắc chắn về $`\theta^\circ`$. Điều này đúng cả khi tọa độ hạng được tính bằng hàm phân phối thực nghiệm.

*Chứng minh.* (1) Hàm mục tiêu bằng $`\theta^\top G\theta - 2h^\top\theta + \text{hằng số}`$, lồi mạnh vì $`G \succ 0`$, trên một nón lồi đóng. (2) Với $`\psi = \mathbb{E}[T \mid X, X']`$ ta có $`\mathbb{E}[w(T - \theta^\top\tilde a)^2] = \mathbb{E}[w(\psi - \theta^\top\tilde a)^2] + \mathbb{E}[w(T - \psi)^2]`$, vì số hạng chéo triệt tiêu khi lấy kỳ vọng có điều kiện theo $`(X, X')`$. Tính $`\psi`$: $`\mathbb{E}[(Y - Y')^2 \mid X, X'] = (f(X) - f(X'))^2 + \sigma^2(X) + \sigma^2(X')`$ do $`Y, Y'`$ độc lập có điều kiện. (3) $`G_n`$ và $`h_n`$ là các U-thống kê với nhân khả tích ($`|a_c| \le 1`$, $`w`$ bị chặn, $`\mathbb{E}|T| < \infty`$), nên hội tụ hầu chắc chắn về $`G, h`$ theo luật mạnh số lớn cho U-thống kê (Hoeffding 1961). Viết điều kiện tối ưu dạng bất đẳng thức biến phân cho hai bài toán: $`(G\theta^\circ - h)^\top(\hat\theta_n - \theta^\circ) \ge 0`$ và $`(G_n\hat\theta_n - h_n)^\top(\theta^\circ - \hat\theta_n) \ge 0`$. Cộng lại và sắp xếp:

```math
\lambda_{\min}(G_n)\,\lVert\hat\theta_n - \theta^\circ\rVert^2 \le (\hat\theta_n - \theta^\circ)^\top G_n (\hat\theta_n - \theta^\circ) \le \big\lVert (G - G_n)\theta^\circ + h_n - h \big\rVert\,\lVert\hat\theta_n - \theta^\circ\rVert ,
```

nên $`\lVert\hat\theta_n - \theta^\circ\rVert \le (\lVert G - G_n\rVert\lVert\theta^\circ\rVert + \lVert h_n - h\rVert)/\lambda_{\min}(G_n) \to 0`$. Với tọa độ hạng thực nghiệm: độ dài giao của đoạn $`[z \wedge z', z \vee z']`$ với một ô cố định là hàm 1-Lipschitz theo từng biến $`z, z'`$, nên $`\sup|a_c^{(n)} - a_c| \le 2B\sup_v|\tilde F_n(v) - \tilde F(v)| \to 0`$ hầu chắc chắn theo Glivenko–Cantelli (áp dụng cho cả $`F_n(v)`$ và $`F_n(v^-)`$). Do đó $`G_n, h_n`$ tính bằng hạng thực nghiệm có cùng giới hạn. $`\blacksquare`$

*Trực giác.* Bước học của CCK tìm khoảng cách cắt $`D_\theta`$ khớp tốt nhất với "độ biến thiên bình phương của hàm hồi quy" trên các cặp được chọn. Metric lớn ở nơi hàm đổi nhanh, bằng 0 ở nơi hàm không đổi.

*Phạm vi.* Định lý yêu cầu trọng số chọn cặp **cố định**. Nó không bao phủ vòng lặp thích nghi trong đó láng giềng được chọn theo metric vừa học (xem Giả thuyết 8.12). Giả thiết $`G \succ 0`$ sai khi có hai đặc trưng trùng nhau. Khi đó khoảng cách $`D_\theta`$ trên dữ liệu vẫn xác định nhưng cách chia trọng số giữa hai bản sao thì không, và cài đặt thêm một ridge tương đối $`10^{-8}`$ để ổn định số.

### Mệnh đề 8.5 (đặc trưng thừa nhận trọng số 0) [sơ cấp, tự chứng minh]

Trong bối cảnh Định lý 8.4, chia các đặc trưng thành $`S \cup N`$. Giả sử $`X_N`$ độc lập với $`(X_S, Y)`$, và trọng số chọn cặp $`w`$ chỉ phụ thuộc $`(x_S, x'_S)`$. Khi đó nghiệm quần thể có $`\theta^\circ_c = 0`$ với mọi nhát cắt $`c`$ thuộc các đặc trưng trong $`N`$.

*Chứng minh.* Gọi $`(\theta_S^*, \nu^*)`$ là nghiệm của bài toán chỉ dùng các nhát cắt trong $`S`$, và $`R = \psi - \nu^* - \theta_S^{*\top} a_S`$ là phần dư, là hàm của $`(x_S, x'_S)`$. Điều kiện KKT theo hệ số chặn cho $`\mathbb{E}[wR] \le 0`$, với dấu bằng nếu $`\nu^* > 0`$. Với $`c \in N`$, $`a_c`$ chỉ phụ thuộc $`(x_N, x'_N)`$ nên độc lập với $`wR`$, và đạo hàm riêng của hàm mục tiêu đầy đủ tại $`(\theta_S^*, 0, \nu^*)`$ là

```math
\frac{\partial}{\partial \theta_c}\,\mathbb{E}\big[w(\psi - \theta^\top\tilde a)^2\big] = -2\,\mathbb{E}[w\,a_c\,R] = -2\,\mathbb{E}[a_c]\;\mathbb{E}[wR] \;\ge\; 0 .
```

Vậy $`(\theta_S^*, 0, \nu^*)`$ thỏa KKT của bài toán lồi đầy đủ, và là nghiệm duy nhất khi $`G \succ 0`$. $`\blacksquare`$

*Lưu ý trung thực.* Nếu $`\nu^* > 0`$ thì đạo hàm trên đúng bằng 0, tức không có bù ngặt. Ở mẫu hữu hạn khi đó khoảng một nửa số nhát cắt thừa nhận đúng 0, số còn lại nhận trọng số dương nhỏ cỡ $`O(n^{-1/2})`$. Nếu ràng buộc $`\nu \ge 0`$ chặt ($`\mathbb{E}[wR] < 0`$) thì có bù ngặt và các nhát cắt thừa bằng 0 với xác suất tiến tới 1. Điều kiện "$`w`$ chỉ phụ thuộc $`x_S`$" đúng ở vòng lặp ngay sau khi $`g_N = 0`$, tức mặt $`\{g_N = 0\}`$ bất biến qua phép lặp quần thể.

*Kiểm tra số.* Với 2 đặc trưng có ích và 4 đặc trưng thừa độc lập, tổng khối lượng cắt trên 4 đặc trưng thừa là 4.9% ($`n = 500`$) và 2.7% ($`n = 2000`$); 17 và 18 trong 32 nhát cắt thừa bằng đúng 0.

### Mệnh đề 8.6 (tính cục bộ là bắt buộc: ví dụ XOR) [sơ cấp, tự chứng minh; hiện tượng đã biết với Relief]

Cho $`f(x) = \operatorname{sign}(x_1)\operatorname{sign}(x_2)`$ không nhiễu, và xét hai nhát cắt tại ngưỡng 0 của hai trục. Gọi $`c_i \in \{0,1\}`$ là chỉ thị cặp $`(x,x')`$ nằm khác phía ngưỡng của trục $`i`$. Nếu $`c_1, c_2`$ độc lập với $`\mathbb{P}(c_i = 1) = p_i`$ thì hồi quy bình phương tối thiểu quần thể của $`T = \tfrac12(f(x) - f(x'))^2`$ theo $`(1, c_1, c_2)`$ là

```math
T \;\approx\; 4p_1p_2 + 2(1 - 2p_2)\,c_1 + 2(1 - 2p_1)\,c_2 .
```

Với cặp ngẫu nhiên độc lập trên miền đối xứng, $`p_1 = p_2 = \tfrac12`$ và cả hai hệ số góc bằng 0. Với cặp cục bộ, $`p_i \to 0`$ và hệ số góc tiến tới 2.

*Chứng minh.* $`f(x') = f(x)(-1)^{c_1 + c_2}`$ nên $`T = 2\cdot\mathbf{1}\{c_1 + c_2 \text{ lẻ}\} = 2c_1 + 2c_2 - 4c_1c_2`$. Với $`c_1, c_2`$ độc lập, $`(c_1 - p_1)(c_2 - p_2)`$ trực giao với $`1, c_1, c_2`$, nên hình chiếu của $`c_1c_2`$ lên $`\operatorname{span}\{1, c_1, c_2\}`$ là $`p_2c_1 + p_1c_2 - p_1p_2`$. Thay vào được kết quả. $`\blacksquare`$

*Ý nghĩa.* Một hồi quy gia số trên mọi cặp (kiểu kernel alignment toàn cục theo từng đặc trưng) không thấy được tương tác thuần. Chỉ các cặp gần nhau mới thấy. Hiện tượng tương ứng với Relief đã được biết (Kononenko 1994; Robnik-Šikonja & Kononenko 2003).

*Kiểm tra số.* Hệ số góc mô phỏng và lý thuyết: bán kính 0.05: 1.944 và 1.949; 0.2: 1.791 và 1.789; 0.5: 1.432 và 1.427; 1.0: 0.666 và 0.664; cặp ngẫu nhiên: 0.000 và 0.000. Trên dữ liệu bàn cờ trong ablation, thay cặp gần bằng cặp ngẫu nhiên làm sai số tăng mạnh (mục 12).

### Mệnh đề 8.7 (ánh xạ quần thể trong chế độ tuyến tính cục bộ; giảm chấn Heron) [sơ cấp, tự chứng minh]

*Giả thiết.* Xét họ một trọng số cho mỗi đặc trưng ($`B_j = 1`$, khi đó $`a_j = |\Delta_j|`$ với $`\Delta = z' - z`$). Trong một lân cận, tọa độ hạng có mật độ đều, $`f(z) = c_0 + a^\top z`$, nhiễu đồng nhất phương sai $`\sigma^2`$. Các cặp có $`\Delta`$ phân phối đều trên hình cầu của metric hiện tại, $`\{\Delta: \sum_j g_j|\Delta_j| \le r\}`$, với $`g > 0`$ và $`r`$ cố định.

*Kết luận.*

1. Hồi quy bình phương tối thiểu quần thể của $`T`$ theo $`(1, |\Delta_1|, \dots, |\Delta_d|)`$ có hệ số

```math
\hat g_j = \frac{2r}{d+3}\cdot\frac{a_j^2}{g_j}, \qquad
\hat\nu = \sigma^2 - \frac{r^2}{(d+2)(d+3)}\sum_{k=1}^d \frac{a_k^2}{g_k^2} .
```

2. Khi $`\hat\nu \ge 0`$ (ràng buộc không chặt), ánh xạ $`T(g)_j = \kappa\, a_j^2/g_j`$ với $`\kappa = 2r/(d+3)`$ thỏa $`T(T(g)) = g`$ trên các tọa độ có $`a_j \ne 0`$. Phép lặp trần $`g \leftarrow T(g)`$ vì vậy dao động với chu kỳ 2 từ mọi điểm xuất phát khác điểm bất động. Điểm bất động là $`g_j^* = \sqrt{\kappa}\,|a_j|`$. Phép lặp giảm chấn $`g \leftarrow \tfrac12(g + T(g))`$ chính là phép lặp Heron cho $`\sqrt{\kappa a_j^2}`$ trên từng tọa độ, hội tụ bậc hai về $`g^*`$ từ mọi $`g > 0`$. Tọa độ có $`a_j = 0`$ giảm một nửa sau mỗi vòng.
3. Khi không có hệ số chặn và $`\sigma^2 = 0`$ (trường hợp ràng buộc $`\nu \ge 0`$ chặt), hệ số quần thể là

```math
\hat g_j = \frac{r}{2}\left[\frac{4}{d+3}\cdot\frac{a_j^2}{g_j} - \frac{2}{(d+1)(d+3)}\; g_j \sum_{k}\frac{a_k^2}{g_k^2}\right],
```

   và điểm bất động dương vẫn có dạng $`g^* = \lambda|a|`$, với $`\lambda^2 = r(d+2)/((d+1)(d+3))`$ khi mọi $`a_j \ne 0`$.

*Chứng minh.* Đổi biến $`u_j = g_j\Delta_j/r`$ thì $`u`$ phân phối đều trên hình cầu đơn vị của $`\ell_1`$. Khi đó $`v = (|u_1|, \dots, |u_d|)`$ là $`d`$ tọa độ đầu của một vectơ Dirichlet$`(1, \dots, 1)`$ trên đơn hình $`d+1`$ đỉnh, các dấu độc lập và đối xứng. Các mô men cần dùng:

```math
\mathbb{E}v_j = \tfrac{1}{d+1},\quad \mathbb{E}v_j^2 = \tfrac{2}{(d+1)(d+2)},\quad \mathbb{E}v_jv_k = \tfrac{1}{(d+1)(d+2)},\quad \mathbb{E}v_j^3 = \tfrac{6}{(d+1)(d+2)(d+3)},\quad \mathbb{E}v_j^2v_k = \tfrac{2}{(d+1)(d+2)(d+3)} .
```

Lấy trung bình theo dấu và nhiễu: $`\mathbb{E}[T \mid v] = \tfrac12\sum_j a_j^2\Delta_j^2 + \sigma^2 = \tfrac{r^2}{2}\sum_j (a_j/g_j)^2 v_j^2 + \sigma^2`$. Vì $`T - \mathbb{E}[T\mid v]`$ trực giao với mọi hàm của $`v`$, chỉ cần chiếu $`\mathbb{E}[T \mid v]`$. Ta khẳng định hình chiếu của $`v_j^2`$ lên $`\operatorname{span}\{1, v_1, \dots, v_d\}`$ là $`\tfrac{4}{d+3}v_j - \tfrac{2}{(d+2)(d+3)}`$. Thật vậy, với $`R = v_j^2 - \tfrac{4}{d+3}v_j + \tfrac{2}{(d+2)(d+3)}`$, nhân các mô men trên với $`(d+1)(d+2)(d+3)`$:

```math
\mathbb{E}R \propto 2(d+3) - 4(d+2) + 2(d+1) = 0,\qquad
\mathbb{E}[Rv_j] \propto 6 - 8 + 2 = 0,\qquad
\mathbb{E}[Rv_k] \propto 2 - 4 + 2 = 0 \ (k \ne j).
```

Thay vào và đổi lại biến $`|\Delta_j| = r v_j/g_j`$ được (1). Phần (2): $`T(T(g))_j = \kappa a_j^2/(\kappa a_j^2/g_j) = g_j`$; phép lặp $`g_j \leftarrow \tfrac12(g_j + \kappa a_j^2/g_j)`$ là công thức Heron (Newton cho $`t^2 = \kappa a_j^2`$). Phần (3): chiếu $`v_j^2`$ lên $`\operatorname{span}\{v_1, \dots, v_d\}`$ không có hằng số. Giải hệ chuẩn với dạng $`\alpha' v_j + \beta'\sum_{k\ne j}v_k`$ được $`\beta' = -\tfrac{2}{(d+1)(d+3)}`$ và $`\alpha' = \tfrac{4}{d+3} + \beta'`$, tức hình chiếu là $`\tfrac{4}{d+3}v_j - \tfrac{2}{(d+1)(d+3)}\sum_k v_k`$. Thay vào được công thức; đặt $`g = \lambda|a|`$ vào phương trình điểm bất động được $`\lambda^2`$. $`\blacksquare`$

*Trực giác.* Tại điểm bất động, $`D_g(x,x') = \lambda\sum_j |\partial_j f|\,|\Delta z_j|`$: metric đo đúng mức thay đổi của $`f`$ dọc từng trục, tức $`f`$ trở thành hàm Lipschitz với cùng hằng số theo mọi hướng. Một vòng từ metric đều cho $`g_j \propto a_j^2`$, quá thiên về đặc trưng mạnh; điểm bất động sửa lại thành $`|a_j|`$. Điều này tương tự vai trò của average gradient outer product trong Recursive Feature Machines, nhưng theo chuẩn $`\ell_1`$ và lấy từ gia số của nhãn thô.

*Phạm vi.* Kết quả là về ánh xạ **quần thể**, với **bán kính cố định** và hàm **tuyến tính cục bộ**. Trong thuật toán thật, bán kính láng giềng phụ thuộc $`g`$ qua một hệ số vô hướng (chỉ đổi thang chung, không đổi hướng điểm bất động), nhưng sự hội tụ của phép lặp ghép đôi đó chưa được chứng minh. Mở rộng sang nhiều ô cho mỗi đặc trưng (trọng số ô tỉ lệ với $`|\partial_j f|`$ trung bình trong ô) là suy luận trực giác, chưa chứng minh.

*Kiểm tra số.* Trường hợp (1), 4 triệu cặp: hệ số góc mô phỏng (1.3702, 0.1690, 0.1716, 0.0038) so với lý thuyết (1.3714, 0.1714, 0.1714, 0), sai số chuẩn không quá 0.004; hệ số chặn 0.00485 so với 0.00500. Trường hợp (3): (0.8908, −0.7817, 1.3035, −0.3590) so với (0.8933, −0.7848, 1.3038, −0.3600). Với thuật toán thật trên $`f = 4z_1 + 2z_2 + z_3 + 0\cdot z_4`$, $`n = 4000`$: tỉ số $`g_j/g_1`$ sau 8 vòng giảm chấn là (1, 0.495, 0.256, 0.009), lý thuyết (1, 0.5, 0.25, 0); lặp trần cho tỉ số thứ hai dao động 0.24, 0.80, 0.35, 0.58, 0.46.

### Định lý 8.8 (kriging thường là BLUP; công thức leave-one-out) [kinh điển]

Cho $`C = K + \rho I \succ 0`$. (a) Trong các bộ dự đoán tuyến tính $`\lambda^\top y`$ không chệch với mọi trung bình hằng ($`\lambda^\top\mathbf{1} = 1`$), bộ cực tiểu phương sai sai số dự đoán của $`m + W(x)`$ là $`\hat f(x) = \hat\mu + k(x)^\top C^{-1}(y - \hat\mu\mathbf{1})`$ với $`\hat\mu = \mathbf{1}^\top C^{-1}y/\mathbf{1}^\top C^{-1}\mathbf{1}`$. (b) Gọi $`P = C^{-1} - C^{-1}\mathbf{1}\mathbf{1}^\top C^{-1}/(\mathbf{1}^\top C^{-1}\mathbf{1})`$. Phần dư leave-one-out của kriging thường là

```math
y_i - \hat f_{-i}(x_i) = \frac{[Py]_i}{P_{ii}} .
```

*Chứng minh.* (a) Cực tiểu $`\lambda^\top C\lambda - 2\lambda^\top k(x)`$ với ràng buộc $`\lambda^\top\mathbf{1} = 1`$ bằng nhân tử Lagrange $`\eta`$: $`C\lambda = k(x) - \eta\mathbf{1}`$, suy ra $`\lambda = C^{-1}(k(x) - \eta\mathbf{1})`$ với $`\eta = (\mathbf{1}^\top C^{-1}k(x) - 1)/\mathbf{1}^\top C^{-1}\mathbf{1}`$; thay vào $`\lambda^\top y`$ được công thức. (b) Xét $`Q(y) = y^\top P y = \min_\mu (y - \mu\mathbf{1})^\top C^{-1}(y - \mu\mathbf{1})`$. Cực tiểu $`(y - \mu\mathbf{1})^\top C^{-1}(y - \mu\mathbf{1})`$ theo $`y_i`$ với $`\mu`$ cố định cho $`y_i = \mu + c_i^\top C_{-i}^{-1}(y_{-i} - \mu\mathbf{1})`$ và giá trị cực tiểu $`(y_{-i} - \mu\mathbf{1})^\top C_{-i}^{-1}(y_{-i} - \mu\mathbf{1})`$ (phần bù Schur); cực tiểu tiếp theo $`\mu`$ cho $`\hat\mu_{-i}`$. Vậy điểm cực tiểu $`y_i^*`$ của $`Q`$ theo $`y_i`$ chính là dự đoán kriging thường từ $`n - 1`$ điểm còn lại. Mặt khác $`\partial Q/\partial y_i = 2[Py]_i = 0`$ cho $`y_i^* = y_i - [Py]_i/P_{ii}`$. $`\blacksquare`$

*Ghi chú.* Công thức (b) do Dubrule (1983). Bộ dự đoán không đổi khi nhân $`(K, \rho I)`$ với cùng một hằng số, nên chỉ có hai tham số $`(\ell, \rho)`$. Unit test so công thức này với cách bỏ từng điểm và khớp lại trực tiếp.

### Định lý 8.9 (giới hạn cộng tính và thang tương tác) [sơ cấp, tự chứng minh; liên quan tới các kết quả giới hạn phẳng đã biết]

Cố định dữ liệu, khoảng cách cắt $`D`$ (là $`\ell_1`$ giữa các tọa độ $`u`$) và $`\gamma > 0`$. Gọi $`\hat f_\ell`$ là bộ dự đoán kriging thường với kernel $`e^{-D/\ell}`$ và nugget $`\rho = \gamma/\ell`$. Khi $`\ell \to \infty`$:

```math
\hat f_\ell(x) = \hat f_\infty(x) + O(1/\ell), \qquad
\hat f_\infty(x) = \mu - \sum_{j=1}^d \sum_{i=1}^n \alpha_i\,\big|u_j(x) - u_j(x_i)\big| ,
```

trong đó $`(\alpha, \mu)`$ là nghiệm của $`(-D + \gamma I)\alpha + \mu\mathbf{1} = y,\ \mathbf{1}^\top\alpha = 0`$. Hàm giới hạn là **cộng tính**: tổng của $`d`$ hàm một biến, mỗi hàm là spline tuyến tính từng khúc theo $`u_j`$ với nút tại dữ liệu và hằng ở ngoài miền dữ liệu. Ngoài ra, với $`d_j = |u_j - u_j'|`$,

```math
e^{-D/\ell} = \sum_{S \subseteq \{1,\dots,d\}}\ \prod_{j \in S}\big(e^{-d_j/\ell} - 1\big),
```

và số hạng ứng với $`|S| = m`$ có cỡ $`O(\ell^{-m})`$, tức tương tác bậc $`m`$ bị giảm theo $`\ell^{-(m-1)}`$ so với phần cộng tính.

*Chứng minh.* Bộ dự đoán kriging thường không đổi khi (i) cộng một hằng số vào hàm hiệp phương sai, vì $`\lambda^\top\mathbf{1} = 1`$ làm hằng số chỉ dịch nhân tử Lagrange, và (ii) nhân hiệp phương sai và nugget với cùng một hằng số dương. Do đó $`\hat f_\ell`$ trùng với kriging thường dùng $`K_\ell = \ell(e^{-D/\ell} - 1)`$ và nugget $`\gamma`$. Từng phần tử, $`|K_\ell - (-D)| \le D^2/(2\ell)`$. Ma trận hệ $`M_\ell = \begin{pmatrix}K_\ell + \gamma I & \mathbf{1}\\ \mathbf{1}^\top & 0\end{pmatrix}`$ hội tụ về $`M_\infty`$ với $`-D`$ thay cho $`K_\ell`$. Khoảng cách $`\ell_1`$ có kiểu âm (Schoenberg 1938), tức $`-D`$ nửa xác định dương có điều kiện trên $`\{\alpha: \mathbf{1}^\top\alpha = 0\}`$, nên $`-D + \gamma I`$ xác định dương ngặt trên không gian con đó và $`M_\infty`$ khả nghịch. Tính liên tục của phép nghịch đảo cho $`\hat f_\ell - \hat f_\infty = O(1/\ell)`$. Dạng đối ngẫu của nghiệm giới hạn là $`\mu + \sum_i\alpha_i(-D(x, x_i))`$, và $`D(x, x_i) = \sum_j|u_j(x) - u_j(x_i)|`$ cho tính cộng tính. Vì $`\sum_i\alpha_i = 0`$, mỗi thành phần là hằng khi $`u_j`$ nằm ngoài mọi nút. Khai triển tích: $`e^{-D/\ell} = \prod_j(1 + (e^{-d_j/\ell} - 1))`$, và $`e^{-d_j/\ell} - 1 = -d_j/\ell + O(\ell^{-2})`$. $`\blacksquare`$

*Ý nghĩa.* Tham số $`\ell`$ là một "nhiệt độ tương tác": $`\ell`$ lớn cho mô hình gần cộng tính (kiểu GAM với spline tuyến tính trên trục đã bóp méo), $`\ell`$ nhỏ cho mô hình tương tác bậc cao và cục bộ. Leave-one-out chọn mức tương tác mà dữ liệu ủng hộ. Kriging với variogram tuyến tính trùng với spline tuyến tính là kết quả kinh điển; giới hạn phẳng của Gaussian process được nghiên cứu tổng quát trong Barthelmé và cộng sự (2023). Tôi không khẳng định định lý này mới.

*Kiểm tra số.* Sai phân hỗn hợp bậc hai của bộ dự đoán: 0.47 ($`\ell = 1`$), 0.43 (10), 0.137 ($`10^2`$), 0.0168 ($`10^3`$), 0.00172 ($`10^4`$), 0.000172 ($`10^5`$), tức giảm đúng 10 lần mỗi thập phân khi $`\ell`$ đủ lớn.

### Mệnh đề 8.10 (các bất biến) [sơ cấp, tự chứng minh]

1. **Biến đổi đơn điệu ngặt của từng đặc trưng.** Nếu thay $`x_j`$ bằng $`\varphi_j(x_j)`$ với $`\varphi_j`$ đơn điệu ngặt (tăng hoặc giảm) trên cả tập huấn luyện và điểm cần dự đoán thì dự đoán không đổi.
2. **Biến đổi affine của nhãn.** Nếu thay $`y`$ bằng $`\alpha y + \beta`$ với $`\alpha \ne 0`$ thì dự đoán đổi thành $`\alpha\hat f + \beta`$.
3. **Đặc trưng hằng** không ảnh hưởng tới dự đoán.

*Chứng minh.* (1) Với $`\varphi_j`$ tăng, hạng không đổi nên $`z`$ không đổi. Với $`\varphi_j`$ giảm, hàm phân phối kiểu hạng giữa thỏa $`\tilde F'(\varphi(v)) = 1 - \tilde F(v)`$, nên $`z_j \mapsto B_j - z_j`$, ô $`b`$ đổi chỗ với ô $`B_j - 1 - b`$ và các độ dài cắt được hoán vị tương ứng. Bài toán NNLS đẳng biến với hoán vị cột. Khoảng cách dùng để chọn láng giềng không đổi, và luật khi bằng khoảng cách chỉ dùng khoảng cách đã làm tròn và chỉ số điểm, nên tập cặp không đổi. Do đó $`D_g`$ ở mọi vòng, và bộ dự đoán, không đổi. (2) $`t \mapsto \alpha^2t`$ nên $`\hat g \mapsto \alpha^2\hat g`$ ở mọi vòng (việc chọn láng giềng không đổi khi nhân $`g`$ với một hằng số), $`D \mapsto \alpha^2D`$. Lưới $`\ell`$ tỉ lệ với trung vị của $`D`$ nên kernel được chọn không đổi, và kriging thường đẳng biến affine theo $`y`$. (3) $`B_j = 0`$. $`\blacksquare`$

*Kiểm tra số.* Sai lệch dự đoán lớn nhất: biến đổi tăng 0; biến đổi giảm $`3.4\times10^{-14}`$; $`y \mapsto -3y + 7`$ rồi đổi ngược lại $`7.1\times10^{-14}`$.

*Lưu ý.* Tính bất biến với biến đổi giảm chỉ đúng nhờ luật khi bằng khoảng cách ở mục 6.2. Bản cài đặt đầu tiên dùng thứ tự tùy ý khi hòa và cho sai lệch tới 3% độ lệch chuẩn của nhãn trong unit test.

### Nhận xét 8.11 (dung lượng của họ kernel) [trích dẫn, chưa kiểm lại hằng số]

Với cặp $`(x,x')`$ cố định, $`g \mapsto \exp(-\sum_c g_ca_c)`$ là hàm đơn điệu của một hàm tuyến tính theo $`g \in \mathbb{R}^p`$, nên họ kernel của CCK có giả chiều không quá $`p`$. Theo Srebro & Ben-David (2006), sai số ước lượng của bộ phân loại lề lớn với kernel học từ một họ có giả chiều $`d_\phi`$ có cỡ $`\tilde O\big(\sqrt{(d_\phi + 1/\gamma^2)/n}\big)`$ với lề $`\gamma`$. Đây là nhận xét về dung lượng: nó cho thấy việc học $`p = \sum_j B_j`$ trọng số cắt chỉ cộng thêm một số hạng tuyến tính theo $`p`$. Nó **không** phải bảo đảm tổng quát hóa cho bộ dự đoán kriging của CCK.

### 8.12 Giả thuyết và điều chưa chứng minh

* **Giả thuyết A (tính vững của thủ tục đầy đủ).** Với láng giềng chọn theo metric đang học và $`k/n \to 0`$, $`k \to \infty`$, phép lặp giảm chấn hội tụ tới một điểm bất động $`g^\star`$ của ánh xạ quần thể, và $`g^\star`$ tỉ lệ với trung bình của $`|\partial_j f|`$ trong từng ô. Chỉ có bằng chứng số (mục kiểm tra của Mệnh đề 8.7) và phân tích tuyến tính cục bộ.
* **Giả thuyết B (tốc độ).** Chưa có tốc độ hội tụ cho $`\hat g`$ hay cho sai số dự đoán.
* **Giả thuyết C (lợi ích của độ phân giải theo ngưỡng).** Với hàm có ngưỡng, họ `cut` cho sai số nhỏ hơn họ `feature` một cách có hệ thống. Bằng chứng thực nghiệm lẫn lộn (mục 12).
* **Không khẳng định** rằng mô hình mosaic là mô hình đúng của dữ liệu, rằng các tham số $`(s^2, \ell)`$ được nhận dạng riêng rẽ, hay rằng CCK tối ưu minimax trên một lớp hàm nào.

### 8.13 Trường hợp biên và phản ví dụ

| Tình huống | Điều xảy ra | Cách xử lý hoặc hệ quả |
|---|---|---|
| Tương tác thuần (XOR) với cặp ngẫu nhiên | Hệ số góc bằng 0 (Mệnh đề 8.6) | Bắt buộc dùng cặp gần nhau; vòng 1 dùng metric đều trên hạng |
| Tương tác thuần trong số chiều lớn với nhiều đặc trưng thừa | Láng giềng theo metric đều ở vòng 1 không còn "gần" theo các trục có ích, tín hiệu gia số yếu | Hạn chế thật của phương pháp, giống Relief |
| Hàm trơn, nhiễu nhỏ | Variogram thật bậc hai theo khoảng cách, mô hình tuyến tính lệch, $`\hat\nu`$ bị chặn tại 0 | Nugget lấy từ leave-one-out; kernel mũ thô hơn cần thiết nên Gaussian process với kernel trơn có thể tốt hơn (mục 12) |
| Cấu trúc xiên (hàm của $`x_1 + x_2`$ hoặc dữ liệu bị quay) | Nhát cắt theo trục không biểu diễn được hướng xiên | Hạn chế của họ metric; cần phép chiếu học được |
| Đặc trưng trùng lặp | $`G`$ suy biến, cách chia trọng số không duy nhất | Ridge $`10^{-8}`$; khoảng cách trên dữ liệu vẫn xác định |
| Nhãn hằng hoặc thuần nhiễu | $`\hat g = 0`$ | Giữ metric trước đó; leave-one-out chọn nugget lớn, dự đoán gần trung bình |
| Nhãn có đuôi nặng | $`t`$ là bình phương nên nhạy với ngoại lai | Chưa xử lý; có thể thay bằng loss vững |
| Điểm ngoài miền huấn luyện | Tọa độ hạng bão hòa ở 0 hoặc $`B_j`$ | Ngoại suy là hằng theo từng trục |
| Phân loại | Kriging trên one-hot cho điểm số, không phải xác suất đã hiệu chỉnh | `predict_proba` chỉ là cắt và chuẩn hóa lại |

## 9. Phân tích độ phức tạp

Ký hiệu $`n`$ số điểm (sau khi lấy mẫu con, tối đa 4000), $`d`$ số đặc trưng, $`p \le Bd`$ số nhát cắt, $`k`$ số láng giềng, $`R`$ số vòng, $`K`$ số cột nhãn, $`n_c \le 1500`$ số điểm dùng để hiệu chỉnh.

| Bước | Thời gian | Bộ nhớ |
|---|---|---|
| Tọa độ hạng | $`O(nd\log n)`$ | $`O(nd)`$ |
| Mỗi vòng: láng giềng (khoảng cách dày, theo lô) | $`O(n^2d + n^2\log n)`$ | $`O(n)`$ mỗi dòng của lô |
| Mỗi vòng: ma trận Gram của hồi quy | $`O(nk\,p^2)`$ | $`O(p^2)`$ |
| Mỗi vòng: NNLS trên hệ $`(p+1)\times(p+1)`$ | $`O(p^3)`$ mỗi lần đổi tập hoạt động | $`O(p^2)`$ |
| Hiệu chỉnh leave-one-out | 5 đến 7 phân rã trị riêng $`O(n_c^3)`$, cộng $`O(n_c^2K)`$ cho mỗi cặp $`(\ell, \rho)`$ | $`O(n_c^2)`$ |
| Khớp cuối (Cholesky) | $`O(n^3 + n^2K)`$ | $`O(n^2)`$ |
| Dự đoán một điểm | $`O(nd + nK)`$ | $`O(n)`$ |

Tổng thể chi phí huấn luyện là bậc ba theo $`n`$ như mọi phương pháp kernel chính xác, với hằng số khoảng 8 lần một phân rã Cholesky. Phần học metric là bậc hai theo $`n`$ và rẻ hơn phần kriging khi $`n`$ từ khoảng 1000 trở lên. So với Gaussian process ARD khớp bằng hợp lý biên (hàng chục tới hàng trăm phân rã $`O(n^3)`$), CCK dùng số phân rã cố định và nhỏ. Với $`n`$ lớn hơn vài nghìn, bản hiện tại chỉ dùng tập con dữ liệu, đây là hạn chế chính về quy mô.

## 10. Thiết kế thực nghiệm

Mục tiêu của thực nghiệm là smoke test: kiểm tra thuật toán chạy đúng, xem nó có tín hiệu tích cực ở chế độ nào và thua ở đâu. Đây không phải benchmark và không đủ để kết luận về thứ hạng giữa các phương pháp.

**Môi trường.** Máy 4 nhân CPU, 15 GB RAM, không GPU. Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.10.0, XGBoost 3.4.1, LightGBM 4.7.0.

**Dữ liệu.** 20 bộ, 12 hồi quy và 8 phân loại. Máy chủ tải dữ liệu của OpenML và UCI không truy cập được từ môi trường làm việc, nên tôi dùng dữ liệu tổng hợp và các bộ dữ liệu công khai đi kèm ba gói Python (scikit-learn, ISLP, river). Nhiều bộ trong số đó là dữ liệu kinh điển của UCI (diabetes, breast cancer Wisconsin, wine, digits, Auto MPG, image segmentation, phishing). Cột phân loại được mã hóa one-hot, dòng thiếu giá trị bị bỏ, bảng lớn hơn 2000 dòng được lấy mẫu con một lần với seed cố định.

| Bộ dữ liệu | Nguồn | Bài toán | $`n`$ | $`d`$ | Nhóm |
|---|---|---|---:|---:|---|
| friedman1 | tổng hợp (scikit-learn), 5 trong 10 đặc trưng có ích | hồi quy | 1500 | 10 | phát triển |
| friedman2 | tổng hợp, thêm nhiễu 30% độ lệch chuẩn | hồi quy | 1500 | 4 | giữ lại |
| friedman3 | tổng hợp, thêm nhiễu 30% độ lệch chuẩn | hồi quy | 1500 | 4 | giữ lại |
| steps | tổng hợp, hàm bậc thang có tương tác, 3 trong 8 đặc trưng có ích | hồi quy | 1500 | 8 | phát triển |
| diabetes | scikit-learn | hồi quy | 442 | 10 | phát triển |
| auto_mpg | ISLP (Auto) | hồi quy | 392 | 9 | phát triển |
| carseats | ISLP | hồi quy | 400 | 14 | giữ lại |
| college | ISLP (mục tiêu Outstate) | hồi quy | 777 | 18 | giữ lại |
| credit | ISLP (mục tiêu Balance) | hồi quy | 400 | 15 | giữ lại |
| hitters | ISLP (log Salary) | hồi quy | 263 | 22 | giữ lại |
| wage | ISLP, lấy mẫu con | hồi quy | 2000 | 22 | giữ lại |
| bikeshare | ISLP (log1p bikers), lấy mẫu con | hồi quy | 2000 | 25 | giữ lại |
| checkerboard | tổng hợp, bàn cờ 4x4 trên 2 trong 8 đặc trưng, 5% nhãn nhiễu | phân loại, 2 lớp | 1500 | 8 | phát triển |
| breast_cancer | scikit-learn | phân loại, 2 lớp | 569 | 30 | giữ lại |
| wine | scikit-learn | phân loại, 3 lớp | 178 | 13 | phát triển |
| digits | scikit-learn | phân loại, 10 lớp | 1797 | 64 | giữ lại |
| orange_juice | ISLP (OJ) | phân loại, 2 lớp | 1070 | 18 | giữ lại |
| phishing | river | phân loại, 2 lớp | 1250 | 9 | phát triển |
| segment | river, lấy mẫu con | phân loại, 7 lớp | 2000 | 18 | giữ lại |
| banana | river, lấy mẫu con | phân loại, 2 lớp | 2000 | 2 | giữ lại |

**Nhóm phát triển và nhóm giữ lại.** Bảy bộ "phát triển" được dùng trong lúc thiết kế thuật toán (chọn giảm chấn, cách hiệu chỉnh, giá trị mặc định). Mười ba bộ "giữ lại" chỉ được chạy lần đầu sau khi thiết kế đã chốt. Kết quả được báo cáo riêng cho từng nhóm, vì kết quả trên nhóm phát triển lạc quan hơn thực tế.

**Giao thức.** Với mỗi bộ dữ liệu và mỗi seed (0, 1, 2), một phép chia 70/30 (phân tầng theo lớp với phân loại) được dùng chung cho mọi phương pháp. Không có gì được khớp trên phần test: chuẩn hóa cho SVM nằm trong pipeline, mọi lựa chọn siêu tham số chỉ dùng phần train.

**Thước đo.** Hồi quy: nRMSE = RMSE chia độ lệch chuẩn của nhãn train (0 là hoàn hảo, 1 là ngang với dự đoán hằng). Phân loại: tỉ lệ lỗi. Thời gian huấn luyện (gồm cả phần chọn siêu tham số của từng phương pháp) và thời gian dự đoán trên phần test, theo đồng hồ treo tường.

**Phương pháp và cấu hình.** Mỗi phương pháp có một bộ cấu hình nhỏ, chọn theo nguyên tắc chứ không dò rộng.

| Phương pháp | Cấu hình |
|---|---|
| CCK | Mặc định, không chỉnh: `metric="cut"`, 8 ô, 12 láng giềng, 4 vòng |
| SVM (RBF) | Chuẩn hóa đặc trưng (và nhãn với hồi quy); lưới $`C \in \{1, 10, 100\}`$, $`\gamma \in \{0.3, 1, 3\}/d`$, chọn bằng cross-validation 3 phần trong train |
| XGBoost | Tốt nhất trong 2 cấu hình theo cross-validation 3 phần: mặc định của thư viện; hoặc 500 cây, tốc độ học 0.05, độ sâu 4, lấy mẫu dòng và cột 0.8 |
| LightGBM | Tốt nhất trong 2 cấu hình: mặc định; hoặc 500 cây, tốc độ học 0.03, 15 lá, ít nhất 10 mẫu mỗi lá, lấy mẫu dòng và cột 0.8 |
| Random Forest | 500 cây, còn lại mặc định |

CatBoost không được chạy.

**Ablation.** Bảy biến thể của CCK trên cùng các phép chia: `cut` (mặc định), `feature`, `uniform`, `auto`, `undamped` (bỏ giảm chấn), `one_round` (một vòng), `random_pairs` (cặp ngẫu nhiên thay cho cặp gần).

**Mốc tham chiếu trong cùng họ mô hình.** Gaussian process với kernel Matérn ARD (một thang cho mỗi đặc trưng) khớp bằng cực đại hợp lý biên của scikit-learn, với độ trơn 1/2 (cùng độ trơn với kernel của CCK) và 5/2, trên 12 bộ hồi quy. Đây không phải baseline bắt buộc. Nó trả lời câu hỏi: bước học metric lồi của CCK được và mất gì so với cách học metric tiêu chuẩn.

**Ghi chú về thứ tự công việc.** Sau lần chạy đầy đủ đầu tiên, tôi sửa luật chọn láng giềng khi bằng khoảng cách (mục 6.2) vì một unit test về tính bất biến với biến đổi giảm bị sai, rồi chạy lại toàn bộ. Quyết định sửa dựa trên unit test, không dựa trên kết quả so sánh. Sau khi sửa, điểm trung bình của CCK thay đổi không quá 3% tương đối trên 19 bộ, và trên wine đổi từ 0.031 xuống 0.025 (một mẫu test); hạng trung bình và số bộ dữ liệu hơn kém so với từng baseline không đổi. Mọi con số trong báo cáo là của mã cuối cùng. Riêng hai cột GP ở mục 11.6 được chạy một lần, với 2 luồng BLAS và một phần song song với lần chạy ablation, nên thời gian của GP chỉ đúng về bậc độ lớn.

**Những điều không làm.** Không có dữ liệu lớn ($`n`$ train không quá 1400), không có dữ liệu số chiều rất cao, không dò siêu tham số rộng cho baseline, không kiểm định thống kê (chỉ 3 seed), không so với CatBoost hay mạng nơ-ron cho dữ liệu bảng.

## 11. Kết quả smoke test

Mọi con số dưới đây được sinh trực tiếp từ các tệp trong `experiments/results/` của mã cuối cùng. Điểm thấp hơn là tốt hơn. Số in đậm là trung bình tốt nhất trên dòng. Dấu ± là độ lệch chuẩn giữa 3 seed. Bộ dữ liệu có dấu (P) thuộc nhóm phát triển.

### 11.1 Hồi quy (nRMSE)

| Bộ dữ liệu | n train | d | CCK | SVM | XGBoost | LightGBM | Random Forest |
|---|---:|---:|---:|---:|---:|---:|---:|
| friedman1 (P) | 1050 | 10 | **0.2262** ± 0.0104 | 0.2697 ± 0.0148 | 0.2554 ± 0.0101 | 0.2517 ± 0.0146 | 0.3678 ± 0.0187 |
| friedman2 | 1050 | 4 | 0.3006 ± 0.0029 | **0.2979** ± 0.0036 | 0.3264 ± 0.0031 | 0.3290 ± 0.0054 | 0.3192 ± 0.0107 |
| friedman3 | 1050 | 4 | **0.3252** ± 0.0100 | 0.4055 ± 0.0060 | 0.3562 ± 0.0095 | 0.3584 ± 0.0136 | 0.3664 ± 0.0277 |
| steps (P) | 1050 | 8 | 0.2807 ± 0.0049 | 0.5425 ± 0.0309 | 0.2874 ± 0.0135 | 0.2912 ± 0.0089 | **0.2754** ± 0.0127 |
| diabetes (P) | 309 | 10 | 0.7373 ± 0.0408 | **0.7081** ± 0.0236 | 0.7941 ± 0.0152 | 0.7780 ± 0.0093 | 0.7630 ± 0.0124 |
| auto\_mpg (P) | 274 | 9 | **0.3515** ± 0.0567 | 0.3685 ± 0.0700 | 0.3672 ± 0.0637 | 0.3627 ± 0.0719 | 0.3624 ± 0.0611 |
| carseats | 280 | 14 | 0.4128 ± 0.0143 | **0.4004** ± 0.0054 | 0.5106 ± 0.0572 | 0.4933 ± 0.0329 | 0.5459 ± 0.0499 |
| college | 543 | 18 | 0.4308 ± 0.0105 | **0.4191** ± 0.0053 | 0.4235 ± 0.0106 | 0.4228 ± 0.0106 | 0.4256 ± 0.0112 |
| credit | 280 | 15 | **0.1159** ± 0.0280 | 0.1475 ± 0.0144 | 0.1901 ± 0.0304 | 0.1981 ± 0.0200 | 0.2302 ± 0.0294 |
| hitters | 184 | 22 | 0.5050 ± 0.0239 | 0.5567 ± 0.0502 | **0.4693** ± 0.0535 | 0.5444 ± 0.0329 | 0.4834 ± 0.0527 |
| wage | 1400 | 22 | 0.8163 ± 0.0373 | **0.7965** ± 0.0538 | 0.8572 ± 0.0187 | 0.8342 ± 0.0225 | 0.8808 ± 0.0303 |
| bikeshare | 1400 | 25 | **0.2641** ± 0.0071 | 0.6735 ± 0.0436 | 0.2765 ± 0.0109 | 0.2774 ± 0.0066 | 0.3294 ± 0.0210 |

### 11.2 Phân loại (tỉ lệ lỗi)

| Bộ dữ liệu | n train | d | CCK | SVM | XGBoost | LightGBM | Random Forest |
|---|---:|---:|---:|---:|---:|---:|---:|
| checkerboard (P) | 1050 | 8 | **0.0919** ± 0.0013 | 0.5000 ± 0.0156 | 0.1526 ± 0.0318 | 0.1674 ± 0.0495 | 0.3756 ± 0.0097 |
| breast\_cancer | 398 | 30 | 0.0409 ± 0.0058 | **0.0312** ± 0.0068 | 0.0370 ± 0.0089 | 0.0429 ± 0.0089 | 0.0390 ± 0.0089 |
| wine (P) | 124 | 13 | 0.0247 ± 0.0283 | 0.0062 ± 0.0107 | 0.0123 ± 0.0107 | 0.0062 ± 0.0107 | **0.0000** ± 0.0000 |
| digits | 1257 | 64 | 0.0222 ± 0.0032 | **0.0191** ± 0.0047 | 0.0302 ± 0.0039 | 0.0259 ± 0.0081 | 0.0290 ± 0.0043 |
| orange\_juice | 749 | 18 | **0.1693** ± 0.0188 | 0.1724 ± 0.0177 | 0.1994 ± 0.0112 | 0.1931 ± 0.0054 | 0.2077 ± 0.0118 |
| phishing (P) | 875 | 9 | **0.0738** ± 0.0067 | 0.0809 ± 0.0031 | 0.0836 ± 0.0041 | 0.0889 ± 0.0041 | 0.0800 ± 0.0092 |
| segment | 1400 | 18 | 0.0267 ± 0.0050 | 0.0372 ± 0.0079 | **0.0261** ± 0.0136 | 0.0267 ± 0.0101 | 0.0289 ± 0.0082 |
| banana | 1400 | 2 | 0.0944 ± 0.0170 | **0.0833** ± 0.0126 | 0.1106 ± 0.0121 | 0.1056 ± 0.0067 | 0.1044 ± 0.0200 |

### 11.3 Tổng hợp

**Hạng trung bình** (1 là tốt nhất, xếp theo điểm trung bình trên từng bộ dữ liệu):

| Nhóm | Số bộ | CCK | SVM | XGBoost | LightGBM | Random Forest |
|---|---:|---:|---:|---:|---:|---:|
| Cả 20 bộ | 20 | 2.08 | 2.83 | 3.25 | 3.40 | 3.45 |
| 7 bộ phát triển | 7 | 1.86 | 3.64 | 3.57 | 3.36 | 2.57 |
| 13 bộ giữ lại | 13 | 2.19 | 2.38 | 3.08 | 3.42 | 3.92 |

**CCK so với từng baseline** (số bộ dữ liệu mà điểm trung bình của CCK tốt hơn / bằng / kém hơn):

| Nhóm | SVM | XGBoost | LightGBM | Random Forest |
|---|---:|---:|---:|---:|
| Cả 20 bộ | 11 / 0 / 9 | 15 / 0 / 5 | 17 / 1 / 2 | 15 / 0 / 5 |
| 7 bộ phát triển | 5 / 0 / 2 | 6 / 0 / 1 | 6 / 0 / 1 | 5 / 0 / 2 |
| 13 bộ giữ lại | 6 / 0 / 7 | 9 / 0 / 4 | 11 / 1 / 1 | 10 / 0 / 3 |

**CCK so với baseline tốt nhất trên từng bộ dữ liệu.** Tỉ số lớn hơn 1 nghĩa là CCK kém hơn. Cột cuối là hiệu số tính theo độ lệch chuẩn giữa các seed (lấy giá trị lớn hơn trong hai phương pháp), để thấy khác biệt nào nằm trong mức nhiễu.

| Bộ dữ liệu | Baseline tốt nhất | Điểm của nó | CCK | Tỉ số | Hiệu số / độ lệch chuẩn |
|---|---|---:|---:|---:|---:|
| checkerboard (P) | XGBoost | 0.1526 | 0.0919 | 0.60 | -1.9 |
| credit | SVM | 0.1475 | 0.1159 | 0.79 | -1.1 |
| friedman1 (P) | LightGBM | 0.2517 | 0.2262 | 0.90 | -1.8 |
| friedman3 | XGBoost | 0.3562 | 0.3252 | 0.91 | -3.1 |
| phishing (P) | Random Forest | 0.0800 | 0.0738 | 0.92 | -0.7 |
| bikeshare | XGBoost | 0.2765 | 0.2641 | 0.96 | -1.1 |
| auto\_mpg (P) | Random Forest | 0.3624 | 0.3515 | 0.97 | -0.2 |
| orange\_juice | SVM | 0.1724 | 0.1693 | 0.98 | -0.2 |
| friedman2 | SVM | 0.2979 | 0.3006 | 1.01 | +0.7 |
| steps (P) | Random Forest | 0.2754 | 0.2807 | 1.02 | +0.4 |
| segment | XGBoost | 0.0261 | 0.0267 | 1.02 | +0.0 |
| wage | SVM | 0.7965 | 0.8163 | 1.02 | +0.4 |
| college | SVM | 0.4191 | 0.4308 | 1.03 | +1.1 |
| carseats | SVM | 0.4004 | 0.4128 | 1.03 | +0.9 |
| diabetes (P) | SVM | 0.7081 | 0.7373 | 1.04 | +0.7 |
| hitters | XGBoost | 0.4693 | 0.5050 | 1.08 | +0.7 |
| banana | SVM | 0.0833 | 0.0944 | 1.13 | +0.7 |
| digits | SVM | 0.0191 | 0.0222 | 1.16 | +0.7 |
| breast\_cancer | SVM | 0.0312 | 0.0409 | 1.31 | +1.4 |
| wine (P) | Random Forest | 0.0000 | 0.0247 | không xác định | +0.9 |

CCK có điểm trung bình tốt hơn mọi baseline trên 8 trong 20 bộ dữ liệu, và kém baseline tốt nhất trên 12 bộ còn lại.

Trung bình nhân của tỉ số trên 19 bộ có tỉ số xác định: 0.983.

**Cấu hình booster được chọn** bằng cross-validation trong train (số lần trên 60 lần khớp): XGBoost: `default` 12, `slow_shallow` 48; LightGBM: `default` 18, `slow_small` 42.

### 11.4 Thời gian

Giây, trung bình trên 3 seed, 4 nhân CPU. Thời gian huấn luyện gồm cả phần chọn siêu tham số của từng phương pháp (leave-one-out của CCK, lưới của SVM, hai cấu hình của booster).

| Bộ dữ liệu | n train | CCK huấn luyện | dự đoán | SVM huấn luyện | dự đoán | XGBoost huấn luyện | dự đoán | LightGBM huấn luyện | dự đoán | Random Forest huấn luyện | dự đoán |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| friedman1 | 1050 | 2.35 | 0.009 | 1.15 | 0.009 | 0.69 | 0.001 | 0.58 | 0.004 | 0.60 | 0.085 |
| friedman2 | 1050 | 1.91 | 0.003 | 0.93 | 0.009 | 0.52 | 0.001 | 0.45 | 0.001 | 0.49 | 0.089 |
| friedman3 | 1050 | 1.86 | 0.005 | 1.07 | 0.008 | 0.48 | 0.002 | 0.49 | 0.003 | 0.48 | 0.089 |
| steps | 1050 | 1.81 | 0.007 | 0.66 | 0.009 | 0.60 | 0.001 | 0.50 | 0.002 | 0.60 | 0.089 |
| diabetes | 309 | 0.21 | 0.001 | 0.14 | 0.001 | 0.46 | 0.001 | 0.30 | 0.001 | 0.41 | 0.082 |
| auto\_mpg | 274 | 0.08 | 0.001 | 0.15 | 0.001 | 0.41 | 0.001 | 0.30 | 0.002 | 0.41 | 0.078 |
| carseats | 280 | 0.16 | 0.001 | 0.13 | 0.001 | 0.40 | 0.001 | 0.34 | 0.002 | 0.42 | 0.086 |
| college | 543 | 0.39 | 0.002 | 0.22 | 0.004 | 0.71 | 0.001 | 0.60 | 0.002 | 0.50 | 0.085 |
| credit | 280 | 0.08 | 0.001 | 0.13 | 0.001 | 0.44 | 0.001 | 0.37 | 0.002 | 0.42 | 0.093 |
| hitters | 184 | 0.16 | 0.001 | 0.13 | 0.001 | 0.55 | 0.002 | 0.24 | 0.001 | 0.44 | 0.093 |
| wage | 1400 | 2.67 | 0.013 | 0.71 | 0.026 | 0.44 | 0.003 | 0.58 | 0.004 | 0.52 | 0.092 |
| bikeshare | 1400 | 3.06 | 0.011 | 0.81 | 0.028 | 0.56 | 0.002 | 0.65 | 0.004 | 0.68 | 0.104 |
| checkerboard | 1050 | 2.39 | 0.004 | 0.36 | 0.010 | 0.52 | 0.001 | 0.56 | 0.003 | 0.79 | 0.096 |
| breast\_cancer | 398 | 0.27 | 0.002 | 0.13 | 0.001 | 0.37 | 0.001 | 0.51 | 0.002 | 0.57 | 0.075 |
| wine | 124 | 0.14 | 0.001 | 0.10 | 0.000 | 0.43 | 0.001 | 0.51 | 0.002 | 0.61 | 0.079 |
| digits | 1257 | 3.61 | 0.023 | 0.35 | 0.013 | 3.41 | 0.007 | 4.94 | 0.036 | 0.89 | 0.110 |
| orange\_juice | 749 | 1.43 | 0.003 | 0.17 | 0.004 | 0.42 | 0.001 | 0.57 | 0.003 | 0.72 | 0.085 |
| phishing | 875 | 1.51 | 0.004 | 0.17 | 0.003 | 0.45 | 0.002 | 0.46 | 0.002 | 0.83 | 0.106 |
| segment | 1400 | 3.19 | 0.013 | 0.24 | 0.007 | 2.54 | 0.003 | 3.76 | 0.022 | 0.88 | 0.099 |
| banana | 1400 | 3.08 | 0.008 | 0.21 | 0.005 | 0.40 | 0.001 | 0.60 | 0.003 | 0.82 | 0.096 |

### 11.5 Ablation

Bảy biến thể của CCK trên cùng các phép chia. `cut` là mặc định (một trọng số cho mỗi ô hạng), `feature` học một trọng số cho mỗi đặc trưng, `uniform` không học metric, `auto` chọn một trong ba bằng cross-validation, `undamped` bỏ giảm chấn, `one_round` chỉ lặp một vòng, `random_pairs` dùng cặp ngẫu nhiên thay cho cặp gần nhau.

| Bộ dữ liệu | `cut` | `feature` | `uniform` | `auto` | `undamped` | `one_round` | `random_pairs` |
|---|---:|---:|---:|---:|---:|---:|---:|
| friedman1 | 0.2262 | **0.2160** | 0.2538 | **0.2160** | 0.2526 | 0.2425 | 0.3075 |
| friedman2 | 0.3006 | **0.2982** | 0.3090 | **0.2982** | 0.3007 | 0.3017 | 0.3232 |
| friedman3 | **0.3252** | 0.3368 | 0.3551 | 0.3272 | 0.3278 | 0.3392 | 0.4147 |
| steps | **0.2807** | 0.3092 | 0.3648 | **0.2807** | 0.2817 | 0.2826 | 0.3035 |
| diabetes | 0.7373 | 0.7258 | **0.7058** | 0.7269 | 0.7409 | 0.7297 | 0.7255 |
| auto\_mpg | **0.3515** | 0.3684 | 0.3535 | 0.3665 | 0.3616 | 0.3598 | 0.3874 |
| carseats | **0.4128** | 0.4151 | 0.4184 | 0.4151 | 0.5073 | 0.4568 | 0.4860 |
| college | 0.4308 | **0.4113** | 0.4181 | 0.4152 | 0.4452 | 0.4257 | 0.4462 |
| credit | 0.1159 | **0.0964** | 0.1421 | 0.0966 | 0.2589 | 0.4144 | 0.4157 |
| hitters | **0.5050** | 0.5607 | 0.5079 | 0.5079 | 0.5587 | 0.5141 | 0.5192 |
| wage | 0.8163 | 0.8084 | **0.7898** | **0.7898** | 0.8704 | 0.8232 | 0.8127 |
| bikeshare | **0.2641** | 0.2719 | 0.3069 | 0.2675 | 0.3376 | 0.3816 | 0.5257 |
| checkerboard | 0.0919 | 0.0919 | 0.4185 | 0.0919 | **0.0874** | 0.2178 | 0.4704 |
| breast\_cancer | **0.0409** | 0.0487 | **0.0409** | 0.0468 | **0.0409** | **0.0409** | 0.0507 |
| wine | 0.0247 | 0.0185 | **0.0000** | 0.0185 | 0.0247 | 0.0062 | 0.0123 |
| digits | 0.0222 | 0.0222 | **0.0142** | 0.0222 | 0.0654 | 0.0512 | 0.0167 |
| orange\_juice | 0.1693 | 0.1734 | **0.1672** | 0.1734 | 0.1724 | 0.1713 | 0.1724 |
| phishing | 0.0738 | 0.0729 | 0.0738 | 0.0729 | **0.0676** | 0.0782 | 0.0756 |
| segment | 0.0267 | **0.0233** | 0.0250 | **0.0233** | 0.0350 | 0.0278 | 0.0300 |
| banana | 0.0944 | **0.0861** | 0.0894 | **0.0861** | 0.0956 | 0.0972 | 0.1022 |
| **Hạng trung bình** | 3.10 | 3.45 | 3.45 | 2.83 | 4.83 | 4.67 | 5.67 |
| **Giây huấn luyện trung bình** | 1.22 | 1.16 | 1.00 | 4.18 | 1.21 | 0.99 | 1.02 |

Mặc định `cut` so với từng biến thể (số bộ dữ liệu `cut` tốt hơn / bằng / kém hơn), và trung bình nhân của tỉ số điểm biến thể chia cho `cut` (lớn hơn 1 nghĩa là biến thể kém hơn; bỏ các bộ có điểm 0):

| | `feature` | `uniform` | `auto` | `undamped` | `one_round` | `random_pairs` |
|---|---:|---:|---:|---:|---:|---:|
| `cut` tốt hơn / bằng / kém hơn | 8 / 2 / 10 | 10 / 2 / 8 | 7 / 3 / 10 | 16 / 2 / 2 | 16 / 1 / 3 | 16 / 0 / 4 |
| Trung bình nhân của tỉ số | 0.984 | 1.094 | 0.970 | 1.153 | 1.124 | 1.226 |

Biến thể `auto` chọn: `cut` 14 lần, `feature` 35 lần, `uniform` 11 lần trên 60 lần khớp.

**Từng biến thể đặt cạnh bốn baseline của smoke test** (cùng phép chia). Hạng trung bình của biến thể khi xếp chung với bốn baseline (1 tới 5), và số bộ dữ liệu biến thể tốt hơn / bằng / kém hơn từng baseline. Dòng `uniform` cho biết các thành phần đã biết (tọa độ hạng, kernel mũ trên khoảng cách $`\ell_1`$, kriging thường, leave-one-out) tự chúng đạt được gì khi không có bước học metric.

| Biến thể | Hạng trung bình | so với SVM | so với XGBoost | so với LightGBM | so với Random Forest |
|---|---:|---:|---:|---:|---:|
| `cut` | 2.08 | 11 / 0 / 9 | 15 / 0 / 5 | 17 / 1 / 2 | 15 / 0 / 5 |
| `feature` | 2.25 | 10 / 0 / 10 | 15 / 0 / 5 | 15 / 0 / 5 | 15 / 0 / 5 |
| `uniform` | 1.88 | 16 / 0 / 4 | 15 / 0 / 5 | 16 / 0 / 4 | 15 / 1 / 4 |
| `auto` | 1.95 | 12 / 0 / 8 | 17 / 0 / 3 | 17 / 0 / 3 | 15 / 0 / 5 |
| `undamped` | 2.98 | 8 / 1 / 11 | 11 / 0 / 9 | 10 / 0 / 10 | 11 / 0 / 9 |
| `one_round` | 2.60 | 10 / 1 / 9 | 12 / 0 / 8 | 13 / 1 / 6 | 12 / 0 / 8 |
| `random_pairs` | 3.35 | 7 / 1 / 12 | 8 / 1 / 11 | 9 / 0 / 11 | 8 / 0 / 12 |

### 11.6 Mốc tham chiếu Gaussian process ARD

nRMSE trên 12 bộ hồi quy, cùng phép chia và seed. Cột CCK lấy từ smoke test. Cột giây là thời gian huấn luyện trung bình.

| Bộ dữ liệu | n train | d | CCK | giây | GP ARD Matérn 1/2 | giây | GP ARD Matérn 5/2 | giây |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| friedman1 | 1050 | 10 | 0.2262 ± 0.0104 | 2.4 | 0.2219 ± 0.0081 | 31.6 | **0.2000** ± 0.0068 | 13.2 |
| friedman2 | 1050 | 4 | 0.3006 ± 0.0029 | 1.9 | 0.2991 ± 0.0052 | 6.2 | **0.2910** ± 0.0046 | 6.1 |
| friedman3 | 1050 | 4 | 0.3252 ± 0.0100 | 1.9 | 0.3344 ± 0.0080 | 7.5 | **0.3230** ± 0.0061 | 6.7 |
| steps | 1050 | 8 | **0.2807** ± 0.0049 | 1.8 | 0.3657 ± 0.0062 | 19.1 | 0.3682 ± 0.0033 | 23.2 |
| diabetes | 309 | 10 | 0.7373 ± 0.0408 | 0.2 | 0.7207 ± 0.0064 | 1.2 | **0.7066** ± 0.0118 | 1.5 |
| auto\_mpg | 274 | 9 | **0.3515** ± 0.0567 | 0.1 | 0.3598 ± 0.0552 | 1.1 | 0.3653 ± 0.0495 | 1.0 |
| carseats | 280 | 14 | 0.4128 ± 0.0143 | 0.2 | 0.4127 ± 0.0170 | 2.0 | **0.3671** ± 0.0211 | 0.7 |
| college | 543 | 18 | 0.4308 ± 0.0105 | 0.4 | 0.4137 ± 0.0169 | 8.6 | **0.4128** ± 0.0110 | 13.0 |
| credit | 280 | 15 | 0.1159 ± 0.0280 | 0.1 | 0.0609 ± 0.0074 | 0.9 | **0.0351** ± 0.0055 | 1.2 |
| hitters | 184 | 22 | 0.5050 ± 0.0239 | 0.2 | **0.4475** ± 0.0330 | 2.3 | 0.5571 ± 0.0221 | 1.4 |
| wage | 1400 | 22 | 0.8163 ± 0.0373 | 2.7 | 0.7904 ± 0.0371 | 118.9 | **0.7902** ± 0.0344 | 86.8 |
| bikeshare | 1400 | 25 | **0.2641** ± 0.0071 | 3.1 | 0.2725 ± 0.0067 | 152.6 | 0.2734 ± 0.0089 | 202.7 |

Số bộ dữ liệu mà mỗi phương pháp có điểm trung bình tốt nhất: CCK 3, GP ARD Matérn 1/2 1, GP ARD Matérn 5/2 8.

CCK so với GP ARD Matérn 1/2: tốt hơn trên 4 bộ, kém hơn trên 8 bộ, trung bình nhân của tỉ số điểm CCK chia cho điểm của nó là 1.046.

CCK so với GP ARD Matérn 5/2: tốt hơn trên 4 bộ, kém hơn trên 8 bộ, trung bình nhân của tỉ số điểm CCK chia cho điểm của nó là 1.101.

Hạng trung bình khi xếp chung cả bảy phương pháp trên 12 bộ hồi quy (1 là tốt nhất):

| CCK | SVM | XGBoost | LightGBM | Random Forest | GP ARD Matérn 1/2 | GP ARD Matérn 5/2 |
|---:|---:|---:|---:|---:|---:|---:|
| 3.25 | 4.67 | 4.92 | 5.00 | 5.25 | 2.50 | 2.42 |

Tổng thời gian huấn luyện trên 36 lần khớp: CCK 44 giây, GP ARD Matérn 1/2 1056 giây, GP ARD Matérn 5/2 1073 giây.

## 12. Phân tích kết quả

### 12.1 CCK so với bốn baseline

* **Hạng trung bình.** CCK có hạng trung bình tốt nhất trong năm phương pháp: 2.08 trên cả 20 bộ và 2.19 trên 13 bộ giữ lại. Trên nhóm giữ lại, SVM đứng sát ngay sau (2.38) và có điểm tốt hơn CCK trên 7 trong 13 bộ. So với XGBoost, LightGBM và Random Forest, CCK tốt hơn trên 9, 11 và 10 trong 13 bộ giữ lại.
* **Phần lớn khác biệt nằm trong mức nhiễu.** Trên 13 trong 20 bộ, khoảng cách giữa CCK và baseline tốt nhất nhỏ hơn một độ lệch chuẩn giữa các seed. Trong 7 bộ còn lại, CCK hơn rõ trên 5 bộ (checkerboard, friedman1, friedman3, credit, bikeshare) và kém rõ trên 2 bộ (college, breast\_cancer). Trung bình nhân của tỉ số so với baseline tốt nhất là 0.983, tức gần như ngang.
* **Nơi CCK hơn rõ** đều là các bài toán có cấu trúc mà cơ chế nhắm tới: nhiều đặc trưng thừa, tương tác, ngưỡng. Ba trong năm bộ đó là dữ liệu tổng hợp, và hai trong ba (checkerboard, friedman1) thuộc nhóm phát triển.
* **SVM thất bại ở ba bộ** (checkerboard 0.50, steps 0.54, bikeshare 0.67), một phần vì lưới của SVM được giữ nhỏ. Điều này làm thứ hạng của SVM xấu đi và làm CCK trông tốt hơn so với SVM. Một lưới rộng hơn có thể thu hẹp khoảng cách ở bikeshare.

### 12.2 Nơi CCK thua

* CCK kém baseline tốt nhất trên 12 trong 20 bộ: breast\_cancer (0.0409 so với 0.0312 của SVM), digits (0.0222 so với 0.0191), banana (0.0944 so với 0.0833), hitters (0.5050 so với 0.4693 của XGBoost), wine (0.0247 so với 0 của Random Forest), diabetes, carseats, college, wage, steps, segment và friedman2.
* Quy luật: SVM với kernel RBF thắng trên dữ liệu thật mà hầu hết đặc trưng đều mang tín hiệu và hàm mục tiêu trơn (college, wage, diabetes, carseats, breast\_cancer, digits, banana). Ở đó việc học một metric thưa không giúp gì, và kernel mũ thô hơn kernel RBF.
* Trên steps, là bộ dữ liệu được dựng ra cho hàm có ngưỡng, Random Forest vẫn nhỉnh hơn CCK (0.2754 so với 0.2807).

### 12.3 Thành phần nào tạo ra kết quả

Đây là phần quan trọng nhất của phân tích, và nó không hoàn toàn thuận lợi cho cơ chế mới.

1. **Ba thành phần mà lý thuyết nói là cần thì đúng là cần.** Bỏ giảm chấn làm kết quả xấu đi trên 16 trong 20 bộ (trung bình nhân của tỉ số 1.153), chỉ lặp một vòng xấu đi trên 16 bộ (1.124), dùng cặp ngẫu nhiên xấu đi trên 16 bộ (1.226). Ví dụ: credit từ 0.1159 lên 0.4144 khi chỉ lặp một vòng; bikeshare từ 0.2641 lên 0.5257 và checkerboard từ 0.0919 lên 0.4704 (gần mức đoán mò) khi dùng cặp ngẫu nhiên. Điều này khớp với Mệnh đề 8.6 và 8.7.
2. **Học metric giúp nhiều ở một số bộ và làm hại nhẹ ở nhiều bộ khác.** So với `uniform` (không học), mặc định `cut` tốt hơn trên 10 bộ, bằng trên 2, kém trên 8; trung bình nhân của tỉ số là 1.094 có lợi cho `cut`. Mức lợi lớn ở checkerboard (0.4185 xuống 0.0919), steps (0.3648 xuống 0.2807), bikeshare (0.3069 xuống 0.2641), credit, friedman1, friedman3. Mức hại ở digits (0.0142 lên 0.0222), wine (0 lên 0.0247), diabetes, wage, college, banana.
3. **Ưu thế về hạng so với bốn baseline không đến từ cơ chế mới.** Biến thể `uniform`, chỉ gồm các thành phần đã biết (tọa độ hạng, kernel mũ trên khoảng cách $`\ell_1`$, kriging thường, leave-one-out), có hạng trung bình 1.88 khi xếp chung với bốn baseline, tốt hơn mặc định `cut` (2.08). Cái mà cơ chế mới thêm vào là năm trường hợp hơn rõ ở mục 12.1: không có bước học metric thì checkerboard và bikeshare thành thua (0.4185 so với 0.1526 và 0.3069 so với 0.2765 của XGBoost), friedman1 và friedman3 thành ngang. Đổi lại, nó làm mất các trường hợp mà `uniform` lẽ ra tốt nhất (digits, wine, diabetes, wage).
4. **Độ phân giải theo ngưỡng không hơn một trọng số cho mỗi đặc trưng.** `cut` tốt hơn `feature` trên 8 bộ, bằng trên 2, kém trên 10; trung bình nhân của tỉ số 0.984 hơi có lợi cho `feature`. `cut` hơn ở steps (0.2807 so với 0.3092), hitters, auto\_mpg, friedman3, bikeshare và kém ở credit (0.1159 so với 0.0964), college, friedman1, banana, segment. Giả thuyết C chỉ được ủng hộ trên bộ dữ liệu được dựng ra cho nó. Đây là phần mới nhất của ý tưởng và cũng là phần có ít bằng chứng thực nghiệm nhất.
5. **Chọn họ metric bằng cross-validation (`auto`)** có hạng tốt nhất trong các biến thể (2.83, và 1.95 khi xếp với bốn baseline) nhưng tốn khoảng 3.4 lần thời gian, và vẫn chọn sai ở digits và wine, nơi `uniform` tốt nhất nhưng không được chọn.

### 12.4 So với Gaussian process ARD

* Trên 12 bộ hồi quy, GP ARD Matérn 5/2 có điểm trung bình tốt nhất trên 8 bộ, CCK trên 3 bộ (steps, auto\_mpg, bikeshare), GP ARD Matérn 1/2 trên 1 bộ. Khi xếp chung bảy phương pháp, hai bản GP có hạng trung bình 2.42 và 2.50, CCK 3.25, bốn baseline từ 4.67 tới 5.25.
* Trung bình nhân của tỉ số điểm CCK chia cho GP là 1.101 (Matérn 5/2) và 1.046 (Matérn 1/2). Bản GP cùng độ trơn với CCK (Matérn 1/2) cũng tốt hơn CCK trên 8 trong 12 bộ, nên khoảng cách không chỉ do độ trơn của kernel.
* CCK thua xa nhất ở credit (0.1159 so với 0.0351), carseats (0.4128 so với 0.3671) và friedman1 (0.2262 so với 0.2000). Một giải thích hợp lý, chưa được kiểm tra riêng: ở credit hàm mục tiêu gần tuyến tính theo vài đặc trưng ở thang gốc, và phép đổi sang hạng phá tính tuyến tính đó. Đây là cái giá của tính bất biến với biến đổi đơn điệu.
* CCK hơn xa nhất ở steps (0.2807 so với 0.3682), là hàm có ngưỡng mà kernel trơn không biểu diễn tốt.
* Về thời gian, CCK nhanh hơn nhiều: tổng 44 giây cho 36 lần khớp so với 1056 và 1073 giây, tức khoảng 24 lần. Ở $`n = 1400`$, $`d = 25`$ là khoảng 3 giây so với 150 tới 200 giây. Các lần chạy GP dùng 2 luồng BLAS và một phần chạy song song với việc khác, nên thời gian của GP chỉ đúng về bậc độ lớn.
* **Kết luận thẳng:** trong cùng họ mô hình, phương pháp tiêu chuẩn chính xác hơn CCK trên phần lớn các bài hồi quy nhỏ này. Lý do để dùng CCK không phải là độ chính xác mà là tốc độ, tính lồi và tất định của bước học metric, tính bất biến với biến đổi đơn điệu, và các hàm mục tiêu có ngưỡng.

### 12.5 Lý thuyết đối chiếu mô phỏng

Kết quả của `experiments/theory_checks.py` (lưu ở `experiments/results/theory_checks.json`):

| Kết quả | Kiểm tra | Lý thuyết | Mô phỏng |
|---|---|---|---|
| Định lý 8.1 | trị riêng nhỏ nhất trên 600 kernel ngẫu nhiên | không âm | $`-3.3 \times 10^{-15}`$ (sai số làm tròn) |
| Định lý 8.2 | sai lệch lớn nhất giữa xác suất cùng ô và $`e^{-D/\ell}`$ trên 66 cặp | 0 | 0.0033 (sai số Monte Carlo cỡ 0.0025) |
| Mệnh đề 8.6 | hệ số góc với XOR, bán kính 0.05, 0.2, 0.5, 1.0 | 1.949, 1.789, 1.427, 0.664 | 1.944, 1.791, 1.432, 0.666 |
| Mệnh đề 8.6 | hệ số góc với cặp ngẫu nhiên | 0 | 0.000 |
| Mệnh đề 8.7 | hệ số góc có hệ số chặn, 4 đặc trưng | 1.3714, 0.1714, 0.1714, 0 | 1.3702, 0.1690, 0.1716, 0.0038 |
| Mệnh đề 8.7 | hệ số góc không có hệ số chặn | 0.8933, −0.7848, 1.3038, −0.3600 | 0.8908, −0.7817, 1.3035, −0.3590 |
| Mệnh đề 8.7 | điểm bất động của phép lặp giảm chấn, $`n = 4000`$ | 1, 0.5, 0.25, 0 | 1, 0.495, 0.256, 0.009 |
| Mệnh đề 8.5 | phần khối lượng cắt rơi vào 4 đặc trưng thừa | tiến về 0 | 4.9% ở $`n = 500`$, 2.7% ở $`n = 2000`$ |
| Định lý 8.9 | sai phân hỗn hợp bậc hai khi $`\ell = 10^2, 10^3, 10^4, 10^5`$ | giảm như $`1/\ell`$ | 0.137, 0.0168, 0.00172, 0.000172 |
| Mệnh đề 8.10 | thay đổi của dự đoán sau biến đổi tăng, giảm, và sau $`y \mapsto -3y + 7`$ | 0 | 0, $`3.4 \times 10^{-14}`$, $`7.1 \times 10^{-14}`$ |

Các mô phỏng khớp với công thức trong sai số Monte Carlo. Chúng xác nhận phần toán của cơ chế. Chúng không cho thấy đây là cách tốt nhất để học một metric: mục 12.4 cho thấy về độ chính xác thì không phải.

### 12.6 Thời gian

* Với $`n`$ train từ 1050 tới 1400, CCK huấn luyện mất 1.8 tới 3.6 giây. SVM mất 0.2 tới 1.2 giây, Random Forest 0.5 tới 0.9 giây, hai booster 0.4 tới 0.7 giây trên hầu hết các bộ và 2.5 tới 4.9 giây trên hai bộ nhiều lớp (digits, segment).
* Với $`n`$ train không quá 543, CCK mất 0.08 tới 0.39 giây, cùng bậc với các baseline. Ở hai bộ cỡ giữa (749 và 875 điểm) CCK mất khoảng 1.5 giây.
* Dự đoán của CCK mất vài mili giây tới vài chục mili giây cho cả phần test, cùng bậc với SVM và các booster.
* Chi phí của CCK tăng bậc ba theo $`n`$, nên khoảng cách về thời gian huấn luyện so với cây sẽ rộng nhanh khi dữ liệu lớn hơn.

### 12.7 Những điều không được kết luận từ các con số này

* Không kết luận CCK ngang hay hơn XGBoost, LightGBM, SVM hay Random Forest nói chung. Dữ liệu nhỏ là chế độ thuận lợi cho phương pháp kernel, baseline chỉ được chỉnh nhẹ, chỉ có 3 seed và không có kiểm định thống kê.
* Không kết luận bước học độ đo cắt là nguyên nhân của thứ hạng tốt: mục 12.3 cho thấy các thành phần đã biết tự chúng đã đạt thứ hạng đó.
* Không kết luận gì về dữ liệu lớn, dữ liệu số chiều cao, hay dữ liệu có nhiều đặc trưng phân loại.

## 13. Hạn chế hiện tại

**Về lý thuyết.**

* Tính vững chỉ được chứng minh cho trọng số chọn cặp cố định (Định lý 8.4). Thủ tục thật chọn láng giềng theo metric đang học, và phần đó mới chỉ có phân tích tuyến tính cục bộ cùng bằng chứng số.
* Chưa có tốc độ hội tụ, chưa có chặn sai số dự đoán, chưa có kết quả tối ưu trên một lớp hàm.
* Các kết quả "tự chứng minh" đều sơ cấp. Đóng góp nằm ở chỗ ghép chúng thành một thủ tục, không ở độ sâu của từng kết quả.

**Về phương pháp.**

* Chi phí bậc ba theo $`n`$ và bộ nhớ bậc hai. Trên vài nghìn điểm, bản hiện tại chỉ dùng một tập con.
* Nhát cắt theo trục không biểu diễn được cấu trúc xiên hay dữ liệu bị quay.
* Kernel mũ (độ trơn 1/2) thô. Trên hàm mục tiêu trơn, kernel trơn hơn cho kết quả tốt hơn.
* Bình phương hiệu nhãn nhạy với ngoại lai.
* Bước học metric có thể làm hại: trên 8 trong 20 bộ dữ liệu, metric đều trên hạng (không học) tốt hơn metric học được, và biến thể `auto` không phải lúc nào cũng nhận ra điều đó.
* Trong cùng họ mô hình, Gaussian process ARD khớp bằng hợp lý biên chính xác hơn CCK trên 8 trong 12 bộ hồi quy. Lợi thế đã đo được của CCK so với nó chỉ là tốc độ và các hàm có ngưỡng.
* Độ phân giải theo ngưỡng (`cut`) chưa cho thấy lợi ích so với một trọng số cho mỗi đặc trưng (`feature`).
* Phép đổi sang hạng làm mất thông tin về thang đo. Khi hàm mục tiêu gần tuyến tính ở thang gốc, đây là bất lợi.
* Xác suất lớp không được hiệu chỉnh. Đặc trưng phân loại nhiều mức và giá trị thiếu chưa được xử lý trực tiếp.

**Về thực nghiệm.**

* Dữ liệu nhỏ, là chế độ thuận lợi cho phương pháp kernel. Không có kết luận nào về dữ liệu lớn.
* Chỉ 3 seed, không kiểm định thống kê. Nhiều khác biệt nằm trong khoảng một độ lệch chuẩn giữa các seed.
* Lưới của SVM và hai cấu hình của booster được giữ nhỏ có chủ ý. Baseline được chỉnh kỹ hơn có thể cho kết quả khác.
* Bảy bộ dữ liệu được dùng khi thiết kế. Chỉ kết quả trên 13 bộ giữ lại mới là ước lượng trung thực hơn, và 13 là con số nhỏ.
* Thứ hạng tốt so với bốn baseline chủ yếu đến từ các thành phần đã biết (mục 12.3), không phải từ bước học độ đo cắt.
* Dữ liệu lấy từ các gói Python thay vì tải từ OpenML hay UCI, nên không có bộ benchmark chuẩn như OpenML-CC18.
* Không chạy CatBoost.
* Danh mục tài liệu tham khảo được lập từ một đợt tra cứu có giới hạn. Có thể còn công trình gần hơn mà tôi chưa tìm thấy.

## 14. Hướng nghiên cứu tiếp theo

1. **Chứng minh Giả thuyết A.** Tính vững và tốc độ của phép lặp điểm bất động với láng giềng thích nghi, ít nhất cho họ một trọng số mỗi đặc trưng. Hướng tiếp cận: xem phép lặp giảm chấn như một phép lặp Krasnosel'skii–Mann và tìm điều kiện để ánh xạ quần thể là không giãn trong tọa độ $`\log g`$ (Mệnh đề 8.7 cho thấy trong tọa độ này ánh xạ là phép phản xạ qua điểm bất động).
2. **Kernel trơn hơn trên cùng metric.** Thay $`e^{-D/\ell}`$ bằng tích các kernel Matérn 3/2 hoặc 5/2 theo tọa độ đã bóp méo. Tính xác định dương vẫn giữ. Cần kiểm tra bước học metric có còn phù hợp không, vì variogram gần gốc khi đó không còn tuyến tính.
3. **Quy mô.** Xấp xỉ Nyström hoặc đặc trưng phân hoạch ngẫu nhiên (Định lý 8.2 cho sẵn một bản đồ đặc trưng ngẫu nhiên không chệch), hoặc kriging cục bộ theo láng giềng trong metric đã học.
4. **Nhát cắt xiên.** Thêm vào từ điển các nhát cắt theo vài hướng chiếu (ngẫu nhiên hoặc học được), vẫn giữ bài toán NNLS lồi.
5. **Chọn họ metric tốt hơn.** Dùng chính sai số leave-one-out để chọn giữa `uniform`, `feature` và `cut`, hoặc co trọng số về độ đo đều, để tránh các trường hợp học metric làm hại.
6. **Loss vững và phân loại đúng nghĩa.** Thay bình phương hiệu nhãn bằng loss vững; thay kriging trên one-hot bằng mô hình có liên kết logistic.
7. **Benchmark nghiêm túc.** OpenML-CC18 và bộ dữ liệu của Grinsztajn và cộng sự (2022), có CatBoost, baseline được dò siêu tham số đầy đủ, nhiều seed và kiểm định thống kê.

## 15. Kết luận nghiên cứu

Phần này trả lời thẳng năm câu hỏi của đề bài.

### 15.1 Thuật toán có thực sự mới không?

**Mới một phần, và không mới về nền tảng.**

* Không mới: dạng kernel (kernel mũ trên một metric cắt, tức kernel của phân hoạch ngẫu nhiên theo trục), không gian hàm, kriging thường, công thức leave-one-out, và ý tưởng chung "học trọng số hay metric từ hiệu nhãn của các điểm gần nhau" (Relief và các biến thể, Gamma test, Delta test, NPDR, SDPP, MLKR).
* Theo đợt tra cứu của tôi thì chưa thấy ở đâu: (i) ước lượng một độ đo cắt phi tham số, một trọng số cho mỗi ô hạng của mỗi đặc trưng, bằng một bài toán NNLS hồi quy variogram trên các cặp gần nhau, rồi dùng làm kernel kriging; (ii) phân tích điểm bất động của thủ tục đó: ánh xạ quần thể là một phép đối hợp, phép lặp trần dao động chu kỳ 2, lấy trung bình chính là phép lặp Heron.
* Vì vậy cách gọi trung thực là: **một tổ hợp mới trong họ phương pháp kernel và Gaussian process, không phải một mô hình tính toán mới.** Đề bài yêu cầu một thuật toán mới về nền tảng, và kết quả này chưa đạt mức đó.
* Kết luận về tính mới cũng chỉ ở mức "chưa tìm thấy". Đợt tra cứu có giới hạn thời gian, và các công trình về hồi quy khoảng cách chiếu theo láng giềng (NPDR) và về ước lượng variogram bằng bình phương tối thiểu không âm (Shapiro và Botha 1991) nằm rất gần. Một người bình duyệt hiểu rõ hai mảng này có thể xem CCK là hệ quả tự nhiên của chúng.

### 15.2 Đóng góp toán học quan trọng nhất là gì?

* **Mệnh đề 8.7** là kết quả đáng giá nhất: trong chế độ tuyến tính cục bộ, ánh xạ từ metric dùng để chọn láng giềng sang metric ước lượng được có dạng đóng $`\hat g_j \propto a_j^2/g_j`$, nên phép lặp trần là một phép đối hợp và không hội tụ, còn phép lặp có giảm chấn hội tụ về metric tỉ lệ với độ nhạy $`|a_j|`$ của hàm theo từng trục. Kết quả này giải thích vì sao cần giảm chấn và cho biết thủ tục đang ước lượng đại lượng nào. Ablation xác nhận nó: bỏ giảm chấn làm kết quả xấu đi trên 16 trong 20 bộ.
* Đi kèm là **Định lý 8.4 và Mệnh đề 8.5** (bài toán lồi, nghiệm duy nhất, ước lượng vững với trọng số chọn cặp cố định, đặc trưng thừa nhận trọng số 0) và **Mệnh đề 8.6** (với hàm kiểu XOR, cặp ngẫu nhiên không mang thông tin, cặp gần nhau thì có).
* Tất cả đều là kết quả sơ cấp, chứng minh bằng kỹ thuật chuẩn. Không có kết quả nào là một định lý sâu. Định lý thật sự cần có, tức tính vững và tốc độ của thủ tục đầy đủ với láng giềng thích nghi (Giả thuyết A và B), chưa được chứng minh.

### 15.3 Kết quả thực nghiệm có triển vọng không?

**Có tín hiệu, nhưng yếu hơn con số tổng hợp cho thấy.**

* Thuận lợi: với cấu hình mặc định, CCK có hạng trung bình tốt nhất trong năm phương pháp (2.08 trên 20 bộ, 2.19 trên 13 bộ giữ lại), và hơn rõ các baseline trên các bài có đặc trưng thừa, tương tác và ngưỡng (checkerboard 0.092 so với 0.153 của XGBoost, friedman3 0.325 so với 0.356, credit 0.116 so với 0.148 của SVM).
* Không thuận lợi, thứ nhất: biến thể không học metric, chỉ gồm các thành phần đã biết, đạt hạng trung bình 1.88 so với cùng bốn baseline. Thứ hạng tốt vì vậy chủ yếu nói rằng kriging với kernel mũ trên tọa độ hạng là một baseline mạnh trên dữ liệu nhỏ, không nói rằng cơ chế mới tốt.
* Không thuận lợi, thứ hai: Gaussian process ARD, phương pháp tiêu chuẩn trong cùng họ, chính xác hơn CCK trên 8 trong 12 bộ hồi quy. CCK chỉ hơn rõ trên hàm có ngưỡng và nhanh hơn khoảng 24 lần.
* Không thuận lợi, thứ ba: độ phân giải theo ngưỡng, phần mới nhất của ý tưởng, không hơn một trọng số cho mỗi đặc trưng (8 bộ tốt hơn, 10 bộ kém hơn).
* Không thuận lợi, thứ tư: trên nhóm giữ lại, SVM với một lưới nhỏ thắng CCK trên 7 trong 13 bộ, và phần lớn khác biệt nằm trong một độ lệch chuẩn giữa các seed.
* Tóm lại: cơ chế hoạt động đúng như lý thuyết mô tả và có ích ở một chế độ hẹp (ít đặc trưng có ích, có ngưỡng và tương tác, dữ liệu nhỏ, cần huấn luyện nhanh và tất định). Chưa có bằng chứng rằng nó cạnh tranh được với XGBoost, LightGBM hay CatBoost nói chung.

### 15.4 Đã đủ cơ sở để phát triển thành bài báo chưa?

**Chưa đủ cho hội nghị hạng đầu.** Ở trạng thái hiện tại, đây là một ghi chú kỹ thuật hoặc tối đa là một bài workshop. Để thành một bài báo nghiêm túc cần ít nhất:

1. Một định lý thật: chứng minh Giả thuyết A, ít nhất cho họ một trọng số mỗi đặc trưng, kèm tốc độ hội tụ.
2. Một lợi thế rõ so với họ hàng gần nhất (GP ARD, RFM và xRFM, MLKR, NPDR), không chỉ so với cây và SVM. Hiện tại lợi thế duy nhất đã đo được so với GP ARD là tốc độ và hàm có ngưỡng.
3. Benchmark chuẩn (OpenML-CC18, bộ của Grinsztajn và cộng sự), có CatBoost, baseline được chỉnh đầy đủ, nhiều seed và kiểm định thống kê.
4. Một lời giải cho việc học metric làm hại trên dữ liệu mà mọi đặc trưng đều có ích.
5. Một lời giải cho quy mô.

### 15.5 Nên làm gì tiếp theo?

Theo thứ tự ưu tiên:

1. **Quyết định có nên tiếp tục hay không bằng một thí nghiệm rẻ.** So CCK với GP ARD và RFM trên khoảng 30 bộ dữ liệu chuẩn, đo cả độ chính xác lẫn thời gian. Nếu CCK không có vùng nào hơn rõ ngoài hàm có ngưỡng thì nên dừng hướng này hoặc thu hẹp nó thành "một cách khởi tạo nhanh và lồi cho thang ARD".
2. **Sửa điểm yếu đã thấy:** co độ đo học được về độ đo đều theo sai số leave-one-out (để không thua `uniform`), và thay kernel mũ bằng kernel trơn hơn trên cùng metric (để thu hẹp khoảng cách với GP ARD Matérn 5/2).
3. **Chứng minh Giả thuyết A** cho họ `feature`, vì đây là điều kiện để phần lý thuyết có giá trị công bố.
4. **Nếu ba bước trên cho kết quả tốt** thì mới đầu tư vào quy mô (Nyström, đặc trưng phân hoạch ngẫu nhiên) và benchmark đầy đủ.

Mỗi thuật toán tiếp theo, nếu có, sẽ nằm trên một branch riêng mang tên thuật toán đó, theo yêu cầu của chủ repository.

## 16. Tài liệu tham khảo

Danh mục được lập từ một đợt tra cứu có giới hạn thời gian và từ hiểu biết sẵn có. Trước khi dùng cho một bản thảo gửi hội nghị, cần đối chiếu lại từng mục với bản gốc.

**Kernel từ phân hoạch ngẫu nhiên và từ cây**

* Rahimi, A. & Recht, B. (2007). Random features for large-scale kernel machines. NeurIPS.
* Balog, M., Lakshminarayanan, B., Ghahramani, Z., Roy, D. M. & Teh, Y. W. (2016). The Mondrian kernel. UAI.
* Lin, H.-T. & Li, L. (2008). Support vector machinery for infinite ensemble learning. JMLR 9.
* Breiman, L. (2000). Some infinity theory for predictor ensembles. Technical Report 577, UC Berkeley.
* Davies, A. & Ghahramani, Z. (2014). The random forest kernel and other kernels for big data from random partitions. arXiv:1402.4293.
* Scornet, E. (2016). Random forests and kernel methods. IEEE Transactions on Information Theory 62.
* Linero, A. R. (2017). A review of tree-based Bayesian methods. Communications for Statistical Applications and Methods 24.
* Schwab, K., Schlather, M. & Potthoff, J. (2018). A general class of mosaic random fields. arXiv:1709.01441.

**Địa thống kê, kriging, variogram**

* Matheron, G. (1963). Principles of geostatistics. Economic Geology 58.
* Cressie, N. (1993). Statistics for Spatial Data. Wiley.
* Chilès, J.-P. & Delfiner, P. (2012). Geostatistics: Modeling Spatial Uncertainty, 2nd ed. Wiley.
* Stein, M. L. (1999). Interpolation of Spatial Data: Some Theory for Kriging. Springer.
* Dubrule, O. (1983). Cross validation of kriging in a unique neighborhood. Mathematical Geology 15.
* Shapiro, A. & Botha, J. D. (1991). Variogram fitting with a general class of conditionally nonnegative definite functions. Computational Statistics & Data Analysis 11.
* Sampson, P. D. & Guttorp, P. (1992). Nonparametric estimation of nonstationary spatial covariance structure. JASA 87.
* Ying, Z. (1993). Maximum likelihood estimation of parameters under a spatial sampling scheme. Annals of Statistics 21.
* Zhang, H. (2004). Inconsistent estimation and asymptotically equal interpolations in model-based geostatistics. JASA 99.
* Rasmussen, C. E. & Williams, C. K. I. (2006). Gaussian Processes for Machine Learning. MIT Press.

**Học trọng số đặc trưng và metric từ hiệu nhãn của láng giềng**

* Kira, K. & Rendell, L. A. (1992). A practical approach to feature selection. ICML.
* Kononenko, I. (1994). Estimating attributes: analysis and extensions of RELIEF. ECML.
* Robnik-Šikonja, M. & Kononenko, I. (2003). Theoretical and empirical analysis of ReliefF and RReliefF. Machine Learning 53.
* Pi, H. & Peterson, C. (1994). Finding the embedding dimension and variable dependencies in time series. Neural Computation 6.
* Stefánsson, A., Končar, N. & Jones, A. J. (1997). A note on the Gamma test. Neural Computing & Applications 5.
* Evans, D. & Jones, A. J. (2002). A proof of the Gamma test. Proceedings of the Royal Society A 458.
* Le, T. T., Dawkins, B. A. & McKinney, B. A. (2020). Nearest-neighbor projected-distance regression (NPDR) for detecting network interactions with adjustments for multiple tests and confounding. Bioinformatics 36.
* Zhu, Z., Similä, T. & Corona, F. (2013). Supervised distance preserving projections. Neural Processing Letters 38.
* Sun, Y. (2007). Iterative RELIEF for feature weighting: algorithms, theories, and applications. IEEE TPAMI 29.
* Sun, Y., Todorovic, S. & Goodison, S. (2010). Local-learning-based feature selection for high-dimensional data analysis. IEEE TPAMI 32.
* Weinberger, K. Q. & Tesauro, G. (2007). Metric learning for kernel regression. AISTATS.
* Shakhnarovich, G., Viola, P. & Darrell, T. (2003). Fast pose estimation with parameter-sensitive hashing. ICCV.
* Shakhnarovich, G. (2005). Learning task-specific similarity. PhD thesis, MIT.

**Học kernel, học đặc trưng, input warping**

* Cortes, C., Mohri, M. & Rostamizadeh, A. (2012). Algorithms for learning kernels based on centered alignment. JMLR 13.
* Srebro, N. & Ben-David, S. (2006). Learning bounds for support vector machines with learned kernels. COLT.
* Radhakrishnan, A., Beaglehole, D., Pandit, P. & Belkin, M. (2024). Mechanism for feature learning in neural networks and backpropagation-free machine learning models. Science 383.
* Beaglehole, D., Holzmüller, D., Radhakrishnan, A. & Belkin, M. (2025). xRFM: accurate, scalable, and interpretable feature learning models for tabular data. arXiv.
* Trivedi, S., Wang, J., Kpotufe, S. & Shakhnarovich, G. (2014). A consistent estimator of the expected gradient outerproduct. UAI.
* Kpotufe, S. & Boularias, A. (2012). Gradient weights help nonparametric regressors. NeurIPS.
* Snoek, J., Swersky, K., Zemel, R. & Adams, R. P. (2014). Input warping for Bayesian optimization of non-stationary functions. ICML.
* Xiong, Y., Chen, W., Apley, D. & Ding, X. (2007). A non-stationary covariance-based Kriging method for metamodelling in engineering design. International Journal for Numerical Methods in Engineering 71.

**Không gian hàm, mô hình cộng tính, giới hạn phẳng**

* Benkeser, D. & van der Laan, M. (2016). The highly adaptive lasso estimator. IEEE DSAA.
* Schuler, A., Li, Y. & van der Laan, M. (2024). Highly adaptive ridge. arXiv.
* Duvenaud, D., Nickisch, H. & Rasmussen, C. E. (2011). Additive Gaussian processes. NeurIPS.
* Durrande, N., Ginsbourger, D. & Roustant, O. (2012). Additive covariance kernels for high-dimensional Gaussian process modeling. Annales de la Faculté des Sciences de Toulouse 21.
* Lu, X., Boukouvalas, A. & Hensman, J. (2022). Additive Gaussian processes revisited. ICML.
* Barthelmé, S., Amblard, P.-O., Tremblay, N. & Usevich, K. (2023). Gaussian process regression in the flat limit. Annals of Statistics 51.

**Công cụ toán học**

* Schoenberg, I. J. (1938). Metric spaces and positive definite functions. Transactions of the AMS 44.
* Deza, M. M. & Laurent, M. (1997). Geometry of Cuts and Metrics. Springer.
* Hoeffding, W. (1961). The strong law of large numbers for U-statistics. Institute of Statistics Mimeo Series 302, University of North Carolina.
* Slawski, M. & Hein, M. (2013). Non-negative least squares for high-dimensional linear models: consistency and sparse recovery without regularization. Electronic Journal of Statistics 7.
* Lawson, C. L. & Hanson, R. J. (1974). Solving Least Squares Problems. Prentice-Hall.

**Baseline và benchmark**

* Cortes, C. & Vapnik, V. (1995). Support-vector networks. Machine Learning 20.
* Breiman, L. (2001). Random forests. Machine Learning 45.
* Chen, T. & Guestrin, C. (2016). XGBoost: a scalable tree boosting system. KDD.
* Ke, G. và cộng sự (2017). LightGBM: a highly efficient gradient boosting decision tree. NeurIPS.
* Prokhorenkova, L. và cộng sự (2018). CatBoost: unbiased boosting with categorical features. NeurIPS.
* Grinsztajn, L., Oyallon, E. & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? NeurIPS Datasets and Benchmarks.
* James, G., Witten, D., Hastie, T., Tibshirani, R. & Taylor, J. (2023). An Introduction to Statistical Learning with Applications in Python. Springer (nguồn của các bộ dữ liệu ISLP).
