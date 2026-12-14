# MCX+: năm hướng nâng cấp MCX, kế hoạch và ngưỡng đạt (ghi trước khi chạy)

Ngày 2026-12-14. Code: `mcxplus/` (thư mục riêng). Giao thức: benchmark v1.0 (14 bộ, 5 seed, 8 cấu hình, chọn
trên validation). Không chạy lại baseline, EGA hay MCX đã lưu: so với `benchmark/results/baselines_v1.0.jsonl` và
`benchmark/results/new_algorithms/{MCX,EGA}.jsonl`.

## 0. Nguyên nhân chính khiến MCX bị loại (tìm thấy trước khi chạy)

MCX lưu sẵn có ứng viên ở mọi bộ, nhưng fit có ràng buộc làm loss trong tăng 1–20% (houses 16–21%, pol 11–34%),
nên 56/70 lần quay về CatBoost.

**[Kiểm tra số]** CatBoost 1.2.10 tự đặt `model_shrink_rate = 0.01` khi `monotone_constraints` có phần tử khác 0
(xem bằng `get_all_params()`; truyền toàn số 0 thì không đổi gì). Riêng phép co này, không có ràng buộc nào, làm loss
trong của mô hình tự do tăng 10.9% trên houses và 4.4% trên diamonds (seed 0, cấu hình 0); california −0.7%.
Tắt nó đi (`model_shrink_rate = 0`), một ràng buộc đơn lẻ trên houses chỉ còn làm loss thay đổi −1% đến +6%.
Vậy phần lớn thất bại của MCX là do mặc định ẩn của CatBoost, không phải do ý tưởng.

Mọi biến thể dưới đây tắt phép co này. Thêm một đối chứng **MCX-F** = MCX gốc y hệt, chỉ tắt phép co, để tách
phần lợi đến từ sửa lỗi với phần đến từ từng hướng.

Một quan sát thứ hai: trên houses, ràng buộc sai dấu đôi khi cho loss trong thấp hơn dấu đúng. Split early-stopping
trong chỉ ~750 hàng, nên kiểm tra loss trong rất nhiễu. Đây là giới hạn chung của mọi biến thể dùng nó.

## 1. Năm biến thể

Phần dùng chung (trừ MCX-F): cross-fit tham chiếu 3 fold trên 85% hàng fit, cấu hình (lr 0.1, depth 6, l2 3), làm
một lần cho mỗi (bộ, seed) rồi lưu đệm; đường ICE trên ≤300 hàng giữ lại mỗi fold, lưới 20 phân vị 2.5%..97.5%.
Chi phí đệm được cộng vào thời gian train như EGA.

| Tên | Hướng | Thay đổi so với MCX | Prior art gần nhất |
|---|---|---|---|
| MCX-G | 1. chọn tham lam | ứng viên theo luật (a) của MCX; thêm từng cái (mạnh nhất trước, tối đa 6), mỗi cái phải giữ loss trong ≤ +0.2% so với cả mức hiện tại lẫn mô hình tự do | chọn đặc trưng kiểu wrapper (Kohavi & John 1997); dò ràng buộc tự động bằng chỉ số không đơn điệu cho XGBoost (Ovchinnik, Otero & Freitas 2019) |
| MCX-S | 2. ràng buộc mềm | điểm ảo: cặp (x_j = u < v) trên 400 hàng mỗi ứng viên; cặp vi phạm dưới mô hình tự do nhận đích = trung bình hai dự đoán (một bước MM của phạt bình phương vi phạm), trọng số λ·n/(2·số cặp); lưới 8 = 2 cấu hình CatBoost hay được chọn nhất (#2, #6) × λ ∈ {0, 0.1, 0.5, 2} | "Monotonicity hints" (Sill & Abu-Mostafa, NIPS 1996), cùng ý điểm ảo; cho mạng nơ-ron, không cho boosting |
| MCX-P | 3. đơn điệu từng phần / một đỉnh | ưu tiên: đơn điệu toàn lưới; một đỉnh/đáy (luật (a) hai phía mode, mode 3 fold lệch ≤ 2 điểm lưới); đơn điệu trên khoảng phân vị dài nhất ≥ 8 điểm. Thực hiện chính xác bằng tham số hoá lại: x → clip(x, lo, hi) (ràng buộc), min(x, lo), max(x, hi) (tự do); một đỉnh dùng hai đoạn clip trái dấu. Chọn tham lam như MCX-G. Lồi/lõm **không làm**: CatBoost không có ràng buộc lồi cho cây | hồi quy ràng buộc hình dạng (unimodal/isotonic) kinh điển; chưa thấy cách clip cho GBDT trong tài liệu đã đọc |
| MCX-T | 4. kiểm định có p-value | thay Spearman 0.9 bằng kiểm định trên ICE cross-fit gộp 3 fold (hàng là đơn vị mẫu): xu hướng s·(ICE cuối − ICE đầu) > 0 với p < 0.01; mỗi đoạn lưới, H0 "s·E[gia số] ≥ 0", Holm, không đoạn nào bị bác ở 0.05. Giữ cơ chế ràng buộc cùng lúc + ngưỡng 0.2% của MCX | kiểm định đơn điệu (Ghosal, Sen & van der Vaart 2000; Chetverikov 2019); kiểm định này chỉ là heuristic: không tính nhiễu ước lượng mô hình ngoài cross-fit |
| MCX-E | 5. EGA + MCX | đặc trưng như EGA (thêm 3 cột X·V_k); chỉ 3 cột EGOP là ứng viên (luật (a)), chọn tham lam. Không ràng buộc thì trùng EGA đã lưu | ràng buộc đơn điệu theo chỉ số (single-index isotonic, ví dụ Balabdaoui et al.); ràng buộc trên cột z không làm f đơn điệu theo hướng v trong không gian x gốc vì các cột x vẫn tự do |

## 2. Kiểm tra rẻ

Bộ: houses, diamonds, california, Bike_Sharing_Demand, wine_quality (đúng bộ trong spec MCX), seed 0, 1, 2.
Đối chứng: CatBoost đã lưu cho F, G, S, P, T; EGA đã lưu cho E. Trung bình metric chính (accuracy / R²) trên 3 seed.

- **C1 (giữ đúng cổng trong spec MCX):** tốt hơn đối chứng trên ≥ 4/5 bộ và không bộ nào tệ hơn quá 0.2% (tương đối).
- **C2 (cơ chế):** ràng buộc thật sự được dùng ở ≥ 50% trong 15 lần chạy (MCX-S: λ > 0 được chọn ≥ 50%).
- Qua C1 và C2 → chạy đủ 14 bộ × 5 seed. Trượt → dừng, báo cáo con số.

## 3. Cổng cho lần chạy đầy đủ (giống EGA)

- G1: thắng đối chứng ≥ 9/14 bộ và Wilcoxon một phía p < 0.05 trên trung bình từng bộ.
- G2: ràng buộc được dùng ≥ 50% lần chạy.
- G3: thắng ≥ 7/12 khi bỏ eye_movements và wine_quality (hai bộ có vấn đề dữ liệu).
