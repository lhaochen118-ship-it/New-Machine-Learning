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

