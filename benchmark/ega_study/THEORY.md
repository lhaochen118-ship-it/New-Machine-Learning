# Vì sao và khi nào EGA có ích: ba mệnh đề nhỏ

Ký hiệu: f là hàm mục tiêu, cây "theo trục" là cây mà mỗi nút chia theo một đặc trưng gốc (CatBoost, LightGBM, XGBoost).
EGA thêm k cột u_j = v_jᵀ z (z là x đã chuẩn hoá, v_j là vector riêng của EGOP của một mô hình mồi) rồi fit lại cây.

## Mệnh đề 1 (chi phí của cây theo trục trên biên xiên)
Cho x đều trên [0,1]², f(x) = 1{x₁ + x₂ > 1}. Mọi hàm hằng từng mảnh trên một phân hoạch [0,1]² thành N hình chữ nhật
song song trục (đặc biệt mọi cây theo trục có N lá) có sai số ‖f̂ − f‖²_{L²} ≥ 1/(4N).
Ngược lại, khi có thêm đặc trưng u = (x₁ + x₂)/√2, một lần chia (2 lá) cho sai số 0.

Chứng minh. Chỉ các hình chữ nhật R bị đường x₁ + x₂ = 1 cắt mới có sai số. Nếu dây cung của đường trong R có hình chiếu
lên trục x₁ dài ℓ_R, thì R (lồi, song song trục) chứa hình vuông cạnh ℓ_R nhận dây cung làm đường chéo; đường chéo chia
hình vuông thành hai tam giác diện tích ℓ_R²/2 mà f bằng 0 và 1. Với mọi hằng số c trên R, sai số trên R ≥
(ℓ_R²/2)(c² + (1 − c)²) ≥ ℓ_R²/4. Các hình chiếu phủ đoạn [0,1] nên Σ ℓ_R ≥ 1, có tối đa N hạng tử, và theo
Cauchy–Schwarz Σ ℓ_R² ≥ 1/N. ∎

Ghi chú. Lập luận giống hệt cho mọi biên siêu phẳng có ít nhất hai hệ số khác 0 trong d chiều (hằng số phụ thuộc góc),
và cho hàm trơn g(wᵀx) với |g′| bị chặn dưới trên một vùng. Boosting cộng nhiều cây nhưng tổng vẫn hằng trên các ô của
phân hoạch chung, nên cận vẫn áp dụng với N = số ô của phân hoạch chung. Khi biên theo trục (w = e₁), không có chi phí này,
nên dự đoán EGA không có lợi ở trường hợp đó.

## Mệnh đề 2 (EGOP nằm trong không gian chỉ số)
Nếu f(x) = g(Wᵀx) với W ∈ ℝ^{p×k}, WᵀW = I và g khả vi, thì ∇f(x) = W ∇g(Wᵀx), nên
M = E[∇f ∇fᵀ] = W H Wᵀ với H = E[∇g ∇gᵀ] ∈ ℝ^{k×k}. Do đó ảnh của M nằm trong span(W), bằng span(W) khi H khả nghịch,
và M có đúng k trị riêng khác 0. Đây là kết quả cổ điển (outer product of gradients, Xia và cộng sự 2002; EGOP trong
học đa chỉ số; AGOP trong RFM). EGA không đóng góp điều này; nó dùng điều này cho cây.

## Mệnh đề 3 (sai số của mô hình mồi)
Gọi ĝ(x) là ước lượng gradient từ mô hình mồi (EGA dùng sai phân trung tâm bước h = 0,25 sd trên đầu ra thô), và giả sử
E‖ĝ − ∇f‖² ≤ ε². Khi đó với M̂ = E[ĝ ĝᵀ]:
‖M̂ − M‖_op ≤ ε (2‖∇f‖_{L²} + ε), và theo Davis–Kahan, với V̂_k là k vector riêng đầu của M̂,
sin Θ(V̂_k, W) ≤ ε (2‖∇f‖_{L²} + ε) / λ_k(H).
(Bất đẳng thức đầu: ‖E[ĝĝᵀ − ∇f∇fᵀ]‖ ≤ E[‖ĝ − ∇f‖(‖ĝ‖ + ‖∇f‖)] và Cauchy–Schwarz; λ_{k+1}(M) = 0.)

Lưu ý trung thực: gradient đúng của một cây bằng 0 hầu khắp nơi, nên ε ở đây là sai số của gradient đã làm trơn bởi
bước h, không phải của đạo hàm của cây. Mệnh đề nói EGA khôi phục đúng hướng khi mô hình mồi đã xấp xỉ f "đủ tốt ở
thang h" so với khoảng cách phổ λ_k(H); nó không chứng minh điều đó xảy ra với CatBoost.

## Dự đoán kiểm được (đăng ký ở PREREG.md, phần S và D1)
1. Trên dữ liệu multi-index xiên, EGA giảm mạnh sai số so với cây theo trục và tiến gần ORACLE (dùng W thật).
2. Khi W theo trục, EGA ≈ CatBoost: thêm cột không gây hại đáng kể.
3. Hướng ngẫu nhiên (RAND) không giúp, vì chúng không trùng span(W).
4. Trên dữ liệu thật, lợi ích lớn khi hướng EGOP quan trọng nhất là xiên (không trùng một trục gốc).
