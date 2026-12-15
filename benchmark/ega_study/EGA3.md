# EGA-3: kiểm giả thuyết "phá thế hòa" (đăng ký trước, 2026-12-15, trước khi chạy)

Giả thuyết (RESULTS.md, mục 3): trên pol, pol_reg, Brazilian_houses, hướng EGOP gần trùng một đặc trưng rời rạc. Phần
trộn nhỏ từ các đặc trưng khác sắp thứ tự các hàng BÊN TRONG mỗi mức của đặc trưng trội theo hướng gradient, nên một lần
chia trên cột mới cắt được một "bậc thang" {x_j < a} ∪ {x_j = a, s > t} mà cây theo trục cần hai tầng.

## Biến thể (đều dùng 3 hướng EGOP của EGA, mồi CatBoost, nền CatBoost, 8 cấu hình CatBoost)
- **EGA_DOM**: chỉ thành phần trội của mỗi hướng (không trộn). Không phá thế hòa.
- **EGA_RMIX**: thành phần trội + phần trộn NGẪU NHIÊN cùng độ lớn. Phá thế hòa, nhưng thứ tự trong mức là ngẫu nhiên.
- **EGA3** (thuật toán đề xuất): với hướng gần trục (≥ 80% năng lượng ở một đặc trưng), thay bằng cột thứ tự từ điển
  e_j + τ·(phần trộn EGOP), τ chọn để phần trộn chỉ sắp thứ tự trong mức (độ trải ≤ 0,9 khoảng cách nhỏ nhất giữa hai mức,
  trong ±3 sd); hướng xiên giữ nguyên như EGA.

Dữ liệu: 14 bộ cố định + pol_reg + Brazilian_houses (16 bộ, 5 seed, giao thức v1.0). EGA và CatBoost dùng kết quả đã lưu.
"Bộ lợi lớn" = pol, pol_reg, Brazilian_houses, elevators, cpu_act.

## Ngưỡng
- **M1** (thứ tự theo gradient quan trọng): EGA thắng EGA_RMIX ở ≥ 4/5 bộ lợi lớn.
- **M2** (phá thế hòa là cơ chế): trên pol, pol_reg, Brazilian_houses, EGA_DOM lấy lại < 30% mức lợi của EGA, còn EGA3 lấy
  lại ≥ 70%.
- **M3**: trên 16 bộ, lợi ích của EGA so với EGA_DOM tương quan dương với tỉ lệ thế hòa (n_train / số giá trị khác nhau
  của đặc trưng trội của hướng EGOP đầu tiên, seed 0): Spearman > 0, p < 0,05.
- **G1** (thuật toán): EGA3 thắng CatBoost ≥ 11/16 bộ, Wilcoxon một phía p < 0,05.
- **G2**: trung vị sai số tương đối EGA3 so với EGA ≤ 0 (không kém EGA).
- Nếu G1 và G2 đạt: chạy EGA3 trên 19 bộ còn lại. **G3**: trên 35 bộ thắng CatBoost ≥ 60% và p < 0,01.
