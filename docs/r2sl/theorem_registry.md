# R2SL v1.0 — sổ định lý (theorem registry)

Trạng thái theo đặc tả (docs/r2sl/spec_v1.0/RESEARCH_EXECUTION_SPECIFICATION.md, mục 4). Thực nghiệm không biến một
định lý OPEN thành PROVED. Cột "Test" ghi trạng thái Wave 0 trong `results/r2sl/wave0/test_results.jsonl`.
Ký hiệu: r = t − b(X) là phần dư trên thang đã chuẩn hoá theo B0; φ là ánh xạ đặc trưng của một nhóm, đóng băng
trên B0; W = (Σ_B0 + λI)⁻¹, λ = 0,1.

| ID | Phát biểu (rút gọn) | Trạng thái | Test |
|:--|:--|:--|:--|
| T01 | R(b+h) − R(b) = ‖h−g‖² − ‖g‖², g = f* − b | PROVED | U01, S01 |
| T02 | w* = Σ⁻¹m, lợi ích tối ưu mᵀΣ⁻¹m; ridge: G(w_λ) = E_λ + λ‖w_λ‖² | PROVED | U02, U03 |
| T03 | E[aᵀWb \| B0] = mᵀWm; E[aᵀWa \| B0] = mᵀWm + tr(W Cov a) | PROVED | U04, U05, S09 |
| T04 | Var(aᵀWb) = mᵀWC_AWm + mᵀWC_BWm + tr(WC_BWC_A) | PROVED | U06, S07 |
| T05 | Cổng vô hướng γ = clip(A_L/B_U, 0, 1) tối đa cận dưới bậc hai | PROVED | U07 |
| T06 | Không gây hại rủi ro bị chặn với xác suất ≥ 1−δ (Maurer–Pontil + Bonferroni) | STANDARD | U08, U09, S01, S12 |
| T07 | Bất đẳng thức oracle thư viện hữu hạn: G_sel ≥ max(0, max G_m − 2r) | PROVED (không mới) | U10 |
| T08 | Phân rã rủi ro cục bộ theo phân hoạch cố định | PROVED | U11 (S06 bỏ qua: nhánh HG chưa làm) |
| T09 | Xấp xỉ phân hoạch ngẫu nhiên thưa | STANDARD | U12, S11, L02 bỏ qua: nhánh SG chưa làm |
| T10 | Phân rã trực giao hiệu chuẩn/cấu trúc | PROVED (tổng thể) | U13 (S08 bỏ qua: nhánh ORL chưa làm) |
| T11 | Toán tử truy đuổi: giảm đúng ⟨g,h⟩²/‖h‖² mỗi bước | PROVED (oracle tổng thể) | U14 |
| T12 | Chọn không gian con nhất quán đều | OPEN | S02–S05, S09, S10 chỉ là bằng chứng |
| T13 | Rủi ro theo chiều hiệu dụng và oracle chọn | OPEN | S10, L01 chỉ là bằng chứng |
| T14 | Ổn định khi trực giao hoá đặc trưng và khớp lại nền | OPEN | U15 chỉ kiểm tường lửa |
| T15 | Chứng nhận cho mất mát không bị chặn, biên phát hiện | OPEN | S07, S12 chỉ là bằng chứng |
| T16 | Chọn toán tử theo chi phí | OPEN | U17 chỉ là phản ví dụ của tham lam |

## Chứng minh (các định lý dùng trong nhánh lõi)

**T01.** Với Y = f*(X) + ε, E[ε | X] = 0, b và h cố định: (Y − b − h)² − (Y − b)² = h² − 2h(Y − b)
= h² − 2hg − 2hε. Lấy kỳ vọng, E[hε] = E[h E[ε|X]] = 0, nên R(b+h) − R(b) = E[h² − 2hg] = ‖h − g‖² − ‖g‖².
Hệ quả: lợi ích tối đa là ‖g‖² (khi h = g), và g = 0 thì mọi h ≠ 0 đều làm MSE kỳ vọng tăng. Bản thực nghiệm (U01)
giữ thêm số hạng −2·mean(εh), là đồng nhất thức đại số chính xác trên mẫu.

**T02.** G(w) = 2wᵀm − wᵀΣw lõm khi Σ ⪰ 0. ∇G = 2m − 2Σw = 0 cho w* = Σ⁻¹m (Σ ≻ 0) và G(w*) = mᵀΣ⁻¹m. Khi Σ suy biến,
mọi hướng v ∈ ker Σ có E[(vᵀφ)²] = 0 nên vᵀφ = 0 h.c.c. và vᵀm = E[r vᵀφ] = 0, tức m ∈ range Σ; nghiệm là Σ⁺m.
Với ridge w_λ = (Σ+λI)⁻¹m: E_λ := mᵀw_λ, và G(w_λ) = 2mᵀw_λ − w_λᵀΣw_λ = 2E_λ − w_λᵀ(Σ+λI)w_λ + λ‖w_λ‖²
= E_λ + λ‖w_λ‖² ≥ E_λ. Đẳng thức này cần Σ tổng thể; với W ước lượng từ B0 nó chỉ là xấp xỉ.

**T03.** Có điều kiện theo B0 (W, φ, b cố định), a và b là trung bình trên A và B độc lập với cùng kỳ vọng m.
E[aᵀWb] = E[a]ᵀW E[b] = mᵀWm. Với cùng một mẫu: E[aᵀWa] = mᵀWm + tr(W Cov a) ≥ mᵀWm khi W ⪰ 0 (độ lệch dương
của điểm NS).

**T04.** a = m + u, b = m + v, u ⟂ v, kỳ vọng 0. aᵀWb − mᵀWm = mᵀWv + uᵀWm + uᵀWv. Ba số hạng không tương quan
(mỗi tích chéo chứa một biến tâm 0 độc lập không ghép cặp). Var(mᵀWv) = mᵀWC_BWm, Var(uᵀWm) = mᵀWC_AWm,
Var(uᵀWv) = E[tr(Wvvᵀ W uuᵀ)] = tr(WC_BWC_A).

**T05.** G(γ) = 2γA − γ²B ≥ 2γA_L − γ²B_U =: Ĝ(γ) với γ ≥ 0. Ĝ lõm, đạt cực đại tại A_L/B_U; cắt về [0, 1] cho
nghiệm tối ưu trên đoạn; Ĝ(0) = 0 nên Ĝ(γ*) ≥ 0. Nếu B = 0 thì h = 0 h.c.c., trả γ = 0.

**T06 (áp dụng chuẩn).** Có điều kiện theo mọi dữ liệu dựng (B0, A, B), M ứng viên cố định trước C. Với mất mát bị
chặn ℓ ∈ [0, L], D_i = ℓ(base) − ℓ(cand) ∈ [−L, L]; (D + L)/(2L) ∈ [0, 1]. Bất đẳng thức Bernstein thực nghiệm
một phía của Maurer–Pontil (2009) cho biến trong [0, 1]: với xác suất ≥ 1 − δ', E X ≥ X̄ − sqrt(2V_n log(2/δ')/n)
− 7log(2/δ')/(3(n−1)). Đổi thang ×2L cho bán kính sqrt(2s² log(2/δ')/n) + 14L log(2/δ')/(3(n−1)); đặt δ' = δ/M
(Bonferroni) cho đúng công thức mục 2.4. Trên biến cố phủ đồng thời, LCB > 0 kéo theo lợi ích rủi ro bị chặn tổng
thể dương; nếu không có LCB > 0 thì trả nền (lợi ích 0). Vậy P(R_cap(chọn) ≤ R_cap(b) | dựng) ≥ 1 − δ. Không có
khẳng định cho MSE không chặn hay cho mô hình nền khớp trên toàn bộ tập huấn luyện.

**T07.** Trên biến cố |Ĝ_m − G_m| ≤ r với mọi m: nếu chọn m̂ = argmax(Ĝ − r) > 0 thì G_m̂ ≥ Ĝ_m̂ − r ≥ Ĝ_m* − r ≥
G_m* − 2r; nếu không chọn (lợi ích 0) thì mọi Ĝ_m − r ≤ 0 nên G_m ≤ Ĝ_m + r ≤ 2r, tức max(0, max G − 2r) = 0.

**T08, T10, T11** là các đồng nhất thức tổng thể (tổng có trọng số theo vùng; định lý Pythagoras với kỳ vọng có
điều kiện; giảm chính xác của bước tối ưu một chiều). U11, U13, U14 kiểm chúng bằng phép tính đóng. Các nhánh mở
rộng tương ứng (HG, ORL, CROP) không được hiện thực ở vòng này.

## Giới hạn quan trọng phát hiện ở Wave 0

Bán kính Bernstein có số hạng tất định 14L·log(2M/δ)/(3(n_C − 1)). Với L = 16, δ = 0,05, M = 12 (top-3 × 4 biên độ)
và n_C = 800 (n = 4000) số hạng này đã là ≈ 0,577 trên thang chuẩn hoá theo B0; với n_C ≈ 1000 (Wave 1, n_train =
5000) là ≈ 0,46. Một ứng viên chỉ được chứng nhận nếu mức giảm rủi ro bị chặn trung bình vượt mức này, trong khi mức
giảm tối đa có thể là ‖g‖²/σ² (phần phương sai mục tiêu nền B0 chưa giải thích được). Ví dụ S12 với a = 1:
‖g‖²/σ² ≈ (1/3)/2,04 ≈ 0,16 < 0,577, nên chế độ S không thể chứng nhận ở bất kỳ biên độ nào trong lưới S12. Đây là
hệ quả số học của hằng số đã khoá (L = 16 trên thang chuẩn hoá), không phải lỗi cài đặt; đặc tả cấm hạ ngưỡng sau
khi thấy kết quả, nên mọi thay đổi (ví dụ L lấy từ thang phần dư trên B0) phải là một phiên bản mới.
