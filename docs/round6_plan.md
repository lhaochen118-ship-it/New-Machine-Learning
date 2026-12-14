# Vòng 6: tìm một thuật toán mới hoàn toàn. Chẩn đoán, ứng viên, và kế hoạch Wave 0 (đăng ký trước)

*Viết và đẩy lên **trước** khi chạy Wave 0. Loại trừ theo yêu cầu: CSAK, QSA, Evidence Trees, SEB,
PST, EGA, MCX, WOS, SMO; mọi mở rộng của EGA (kể cả bản bậc hai dùng Hessian) thuộc luồng EGA.*

## 1. Bài học từ EGA và CBX

- EGA thắng lớn (pol −20%, elevators −17%) vì sửa một giới hạn **biểu diễn** (cây theo trục trên hàm
  xiên), và có một đại lượng đo được (EGOP) cho biết khi nào điều đó quan trọng. Các hướng chỉ chỉnh
  phương sai của lá (SEB, PST) đều cho hiệu ứng nhỏ và trượt.
- CBX: lợi thế của CatBoost chủ yếu nằm ở độ phân giải ngưỡng chia; Ordered boosting không giúp.

## 2. Chẩn đoán mới: phần dư sau CatBoost còn cấu trúc gì

`experiments/round6_residual_scan.py`, seed 0–1, 14 bộ. CatBoost (lr 0.1, depth 6, l2 3) fit trên
train+val; một họ mô hình khác (kNN, ExtraTrees, MLP) học phần dư out-of-fold trên train rồi đoán phần
dư trên test. R1 = R² của dự đoán đó (dương = có cấu trúc CatBoost bỏ sót mà họ kia thấy).
R2 = tương quan Spearman giữa mô hình log phương sai và log r² trên test (chỉ hồi quy).
R3 = Spearman(|phần dư|, khoảng cách tới 15 láng giềng).

| bộ | R1 kNN | R1 ET | R1 MLP | R3 | R2 ρ | sd q90/q10 |
|---|---:|---:|---:|---:|---:|---:|
| electricity | −0.039 | +0.032 | −0.015 | −0.00 | | |
| MagicTelescope | −0.044 | +0.020 | −0.014 | −0.28 | | |
| house_16H | −0.050 | −0.002 | −0.087 | +0.11 | | |
| pol | −0.102 | −0.039 | −0.617 | −0.03 | | |
| credit | −0.062 | −0.019 | −0.038 | −0.19 | | |
| eye_movements | −0.055 | +0.053 | −0.055 | −0.13 | | |
| california | −0.046 | +0.003 | −0.026 | +0.01 | | |
| cpu_act | +0.014 | +0.092 | +0.023 | +0.12 | 0.33 | 2.5 |
| elevators | −0.040 | +0.035 | −0.052 | +0.09 | 0.22 | 1.7 |
| Ailerons | −0.026 | −0.001 | −1.516 | +0.14 | 0.36 | 2.6 |
| houses | −0.034 | +0.004 | −0.021 | +0.17 | 0.30 | 2.1 |
| wine_quality | −0.032 | +0.074 | −0.011 | +0.09 | 0.21 | 1.6 |
| Bike_Sharing_Demand | −0.029 | −0.000 | −0.001 | −0.17 | 0.65 | 8.2 |
| diamonds | −0.057 | −0.012 | −0.008 | −0.02 | 0.17 | 1.7 |

Đọc kết quả:
1. Phần dư gần như không đoán được bằng họ khác (R1 ≤ 0.09). Riêng ExtraTrees thấy chút ít ở cpu_act,
   wine_quality, eye_movements, electricity, đúng các bộ đang có nghi vấn trùng lặp ở luồng benchmark.
2. **Chẩn đoán này đánh giá thấp dư địa**: elevators có R1 MLP ≈ 0 nhưng EGA giảm sai số 17% ở đó.
   Lợi ích của EGA đến từ *fit lại với biểu diễn mới*, không phải từ học phần dư. Vậy "xếp chồng" lên
   CatBoost không phải hướng tốt; hướng tốt là thay đổi *cách một cây biểu diễn hay ước lượng*.
3. Phương sai nhiễu thay đổi theo x rõ nhất ở Bike (độ lệch chuẩn q90/q10 ≈ 8).

## 3. Ứng viên và prior art

| ứng viên | ý tưởng | prior art tìm được | quyết định |
|---|---|---|---|
| FGLS boosting | trọng số 1/σ̂²(x) từ mô hình phương sai cross-fit | Sandwich boosting (arXiv 2307.11401), Gradient Boosted Mixed Models (arXiv 2511.00217), heteroscedastic BART | không đủ mới, không làm |
| Ngưỡng theo hàm (mật độ Bennett ∝ (p·f′²)^{1/3}) | đặt ngưỡng dày ở chỗ hàm thay đổi nhanh | k-means binning cho GBDT (arXiv 2505.12460), supervised discretisation | là chỉnh kỹ thuật, không phải thuật toán mới; ghi lại làm câu hỏi phụ |
| **WPL: lá với prior Walsh** | xem dưới | gần nhất: Hierarchical Shrinkage (Agarwal và cộng sự, ICML 2022), phụ thuộc thứ tự split và cho cây CART; không tìm thấy bản cho cây đối xứng theo bậc tương tác | **chạy Wave 0** |

## 4. WPL: oblivious boosting với prior Walsh trên giá trị lá

**Ý tưởng.** Cây đối xứng (oblivious) độ sâu d là một hàm v trên khối lập phương {0,1}^d (mỗi lá là
một bộ d bit split). Khai triển Walsh: v(s) = Σ_S a_S χ_S(s), χ_S(s) = (−1)^{|S∩s|}. Hệ số a_S với
|S| = k chính là tương tác bậc k giữa các split của cây. Phạt l2 thông thường λΣ_s v_s² = λ2^d Σ_S a_S²
coi mọi bậc như nhau. WPL thay bằng λ2^d Σ_S ρ^{−|S|} a_S², tức prior a_S ~ N(0, τ²ρ^{|S|}).

**Mệnh đề 1 (dạng kernel).** Prior trên tương đương v ~ N(0, K) với
K(s, s′) = τ² (1+ρ)^{d−h} (1−ρ)^{h}, h = khoảng cách Hamming. ρ = 1: K ∝ I (phạt l2 thường, đúng
leaf của engine); ρ → 0: chỉ còn hằng số. Chứng minh: Σ_S ρ^{|S|} χ_S(s)χ_S(s′) = Π_i (1 + ρ(−1)^{s_i⊕s′_i}).

**Mệnh đề 2 (bất biến thứ tự).** Phạt không phụ thuộc thứ tự các split trong cây (hoán vị bit giữ
|S|), khác với Hierarchical Shrinkage.

**Mệnh đề 3 (rủi ro khi thiết kế cân bằng).** Với tổn thất bình phương và mọi lá có m hàng (H = mI),
ma trận phạt chéo trong cơ sở Walsh nên mỗi hệ số co độc lập: â_S = ā_S · m / (m + λρ^{−|S|}), với ā_S
là hệ số Walsh của trung bình lá (phương sai σ²/(m2^d)). Rủi ro của hệ số bậc k là
c_k² a_S² · (…) + (1−c_k)²... cụ thể E(â_S − a_S)² = (1−c)² a_S² + c² σ²/(m2^d), c = m/(m+λρ^{−k}).
Vậy so với ρ = 1, WPL giảm rủi ro ở bậc k khi năng lượng tương tác bậc k (Σ_{|S|=k} a_S²) nhỏ so với
nhiễu C(d,k)σ²/(m2^d), và tăng rủi ro khi tương tác bậc cao mạnh. Đây là dự đoán kiểm được: WPL có
ích khi lá mỏng (m nhỏ: cây sâu, ít dữ liệu) và hàm chủ yếu bậc thấp theo các split của từng cây.

**Kiểm tra tổng hợp (đã chạy khi viết mã, 600 hàng, 8 biến, nhiễu 0.5, depth 6):** hàm cộng tính:
MSE 0.0585 (ρ=1) → 0.0488 (ρ=0.5) → 0.0441 (ρ=0.25). Hàm parity bậc 3: 0.423 → 0.479 → 0.895. ρ=1
khớp tuyệt đối PST-oblivious. Đúng hướng mệnh đề 3, kể cả chiều gây hại.

**Lưu ý trung thực.** (i) Đây là thay đổi ở bước ước lượng lá; các hướng ước lượng lá trước đó (SEB)
cho hiệu ứng nhỏ. Kỳ vọng nói trước: lợi ích ≤ 1–2%, có thể bằng 0 vì boosting với learning rate 0.1
đã trung bình hoá nhiễu lá qua nhiều cây. (ii) Engine numpy (PST-oblivious) yếu hơn CatBoost
+0.3% đến +12%; Wave 0 chỉ kiểm cơ chế so với đối chứng cùng engine.

## 5. Wave 0 (cố định trước khi chạy)

`experiments/round6_walsh_wave0.py`: 6 bộ (MagicTelescope, cpu_act, elevators, eye_movements, pol,
wine_quality) × seed 0–2, split v1.0, fit trên train (early stopping 15% bên trong), một cấu hình
(lr 0.1, l2 3, 128 bin). Biến thể: depth 6 với ρ ∈ {1, 0.5, 0.25}; depth 8 với ρ ∈ {1, 0.5}. ρ = 1 là
đối chứng khớp. Sai số chính: 1 − accuracy / 1 − R²; phụ: log loss / RMSE. r_d = trung bình theo seed
của sai số biến thể / sai số đối chứng − 1.

- **G1 (hiệu ứng):** ρ = 0.5 so với ρ = 1 ở depth 6: trung bình r ≤ −1% **và** tốt hơn ≥ 5/6 bộ.
- **G2 (cơ chế):** lợi ích ở depth 8 lớn hơn ở depth 6 trên ≥ 4/6 bộ (lá mỏng hơn ⇒ có ích hơn).
- ρ = 0.25 chỉ báo cáo.
- **Quyết định:** G1 trượt ⇒ dừng WPL, ghi kết quả âm. G1 đạt ⇒ Wave 1: chọn ρ theo marginal
  likelihood từng cây, áp vào lá của chính cây CatBoost (refit lá sau khi CatBoost dựng cây), chạy
  benchmark đủ 14 bộ.
