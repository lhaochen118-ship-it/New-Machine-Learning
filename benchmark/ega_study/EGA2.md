# EGA-2: sửa điểm yếu của EGA từ lý thuyết

Viết 2026-12-14, trước khi chạy EGA-2 trên dữ liệu thật. Ngưỡng ở cuối file là đăng ký trước.

## Điểm yếu của EGA (từ benchmark và nghiên cứu EGA)
1. **Novelty**: EGOP/OPG/AGOP đã biết (OPG 2002, RFM, xRFM). EGA chỉ "lấy EGOP của mô hình mồi rồi thêm cột".
2. **Không có lý thuyết cho mô hình mồi là cây**: gradient của cây bằng 0 hầu khắp nơi; EGA dùng sai phân bước h mà không
   có bảo đảm gì. Ablation A3 cho thấy kết quả đổi khoảng 1,1% khi đổi mô hình mồi.
3. **Có hại trên 5/14 bộ** (electricity +2,8%, california +1,6%, Bike +0,9%, credit +0,8%, house_16H +0,8%): luôn thêm
   3 cột, kể cả khi hướng gần trùng trục (bộ ít đặc trưng, p = 6–10).
4. **k cố định = 3**.

## Định lý 1 (làm trơn Gauss giữ đúng cấu trúc đa chỉ số, không cần khả vi)
Cho f(x) = g(Wᵀx) với W ∈ ℝ^{p×k}, WᵀW = I, g chỉ cần đo được và bị chặn. Với φ_h là mật độ N(0, h²I_p),
f_h := f * φ_h thoả f_h(x) = g_h(Wᵀx), trong đó g_h = g * N(0, h²I_k). Do đó f_h trơn và
M_h := E[∇f_h ∇f_hᵀ] = W H_h Wᵀ, H_h = E[∇g_h ∇g_hᵀ]: ảnh của M_h nằm trong span(W) với MỌI h > 0.

Chứng minh. Lấy Q = [W, W⊥] trực giao. Với δ ~ N(0, h²I), Qᵀδ ~ N(0, h²I) nên Wᵀδ và W⊥ᵀδ độc lập, và
f_h(x) = E g(Wᵀx + Wᵀδ) chỉ phụ thuộc Wᵀx, bằng g_h(Wᵀx). g_h trơn vì là tích chập với Gauss. Phần còn lại như Mệnh đề 2
của THEORY.md. ∎

Ý nghĩa: hàm hằng từng mảnh (cây) có gradient vô nghĩa, nhưng bản làm trơn của nó có gradient đúng nghĩa và vẫn "nhìn
thấy" đúng không gian chỉ số. Đây là cầu nối còn thiếu giữa EGOP (cho mô hình khả vi, như RFM/xRFM) và cây.

## Định lý 2 (công thức đóng cho cây oblivious, chính xác, không lấy mẫu)
Với cây oblivious độ sâu d (CatBoost): lá được xác định bởi d bit 1{x_{f_i} > b_i}. Với δ ~ N(0, diag(σ²)), các bit theo
những đặc trưng khác nhau độc lập; các bit cùng một đặc trưng f được xác định bởi khoảng (c_k, c_{k+1}] chứa x_f + σ_f δ_f,
với xác suất Φ((c_{k+1} − x_f)/σ_f) − Φ((c_k − x_f)/σ_f). Vậy
E[F(x + δ)] = Σ_lá v_lá Π_f P_f(mẫu bit của f | x_f),
và ∂/∂x_f thay P_f bằng đạo hàm của nó: (φ((c_k − x_f)/σ_f) − φ((c_{k+1} − x_f)/σ_f))/σ_f. Chi phí mỗi cây O(n · 2^d · số
đặc trưng khác nhau trong cây). Cài đặt: `benchmark/plugins/ega2.py`, `smoothed_value_and_grad`; kiểm tra: khớp đầu ra
CatBoost khi σ → 0 (sai số 0), khớp đạo hàm số (sai số 1e-8) và khớp Monte Carlo 4000 mẫu.

## Định lý 3 (mô hình mồi hội tụ thì hướng hội tụ)
Theo bổ đề Stein, ∇f_h(x) = E[f(x + hδ) δ]/h với δ ~ N(0, I). Với mọi mô hình mồi f̂ (kể cả cây):
‖∇f̂_h(x) − ∇f_h(x)‖ ≤ (1/h) E[|f̂ − f|(x + hδ) ‖δ‖] ≤ (√p/h) (E[(f̂ − f)²(x + hδ)])^{1/2}.
Lấy kỳ vọng theo x ~ μ: ε_h := ‖∇f̂_h − ∇f_h‖_{L²(μ)} ≤ (√p/h) ‖f̂ − f‖_{L²(μ * φ_h)}. Kết hợp Mệnh đề 3 của THEORY.md
(Davis–Kahan, λ_{k+1}(M_h) = 0 theo Định lý 1):
sin Θ(V̂_k, W) ≤ ε_h (2‖∇f_h‖ + ε_h) / λ_k(H_h).
Hệ quả: nếu mô hình mồi nhất quán trong L² (sai số → 0 khi n → ∞) thì hướng của EGA-2 hội tụ về span(W), với h cố định.
EGA (sai phân) không có bảo đảm này. Đánh đổi theo h: h lớn làm λ_k(H_h) nhỏ (làm phẳng g), h nhỏ làm hằng số √p/h lớn.

## Mệnh đề 4 (không gây hại, nhờ lưới có lựa chọn "không thêm")
Lưới 8 cấu hình = 4 cấu hình CatBoost × {không thêm cột, thêm cột}. Với hàm mất mát trong [0, 1] (sai số phân loại),
Hoeffding và chặn hợp cho: với xác suất ≥ 1 − η, rủi ro của cấu hình được chọn trên n_val điểm ≤ min trong 8 cấu hình
+ 2√(log(16/η)/(2 n_val)). Vậy EGA-2 không thể kém xa hơn CatBoost (4 cấu hình) quá mức này. Lưu ý trung thực: với
n_val = 2500 mức này khoảng 0,06, lỏng hơn nhiều so với chênh lệch 1–3% thực tế; giá trị thật phải đo.

## Chọn k và bỏ hướng gần trục
k̂ = argmax_{k ≤ 5} λ_k/λ_{k+1} (Định lý 1 nói M_h có đúng k trị riêng khác 0 nên khoảng cách lớn nhất nằm ở k thật).
Bỏ hướng v có 1 − max_i v_i² ≤ 0,1, vì theo Mệnh đề 1 của THEORY.md hướng gần trục không cho cây theo trục điều gì mới.

## Giả thuyết còn để ngỏ (chưa chứng minh)
- **Tách biệt mẫu**: với f = 1{wᵀx > 0} xiên trong d chiều, cây theo trục cần N ≳ 1/ε lá cho sai số ε (Mệnh đề 1), nên với
  n mẫu tốc độ tốt nhất cỡ n^{-1/2}; EGA-2 đạt c·sin²Θ + Õ(1/n). Cần chứng minh chặt cả hai vế.
- **Lặp có co**: fit lại mô hình mồi trên đặc trưng đã thêm làm ‖f̂ − f‖ nhỏ hơn, nên theo Định lý 3 hướng tốt hơn; lặp lại
  như RFM. Chưa chứng minh được tính co.

## Đăng ký trước cho EGA-2 (chạy trên 35 bộ, giao thức v1.0, 175 lần chạy mới)
- **F1**: EGA-2 thắng CatBoost ở ≥ 10/14 bộ cố định và Wilcoxon một phía p < 0,05.
- **F2** (không gây hại): EGA-2 kém CatBoost quá 1% ở tối đa 1/14 bộ cố định (EGA: 2/14).
- **F3**: trên 35 bộ, EGA-2 thắng CatBoost ở ≥ 60% và p < 0,01.
- **F4**: trên 35 bộ, EGA-2 thắng EGA ở ≥ 50% bộ (chỉ mô tả nếu không đạt).
