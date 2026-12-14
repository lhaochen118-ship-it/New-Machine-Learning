# MCX+: kết quả năm hướng nâng cấp MCX

Kế hoạch và ngưỡng: `docs/mcx_upgrade_plan.md` (đẩy lên trước khi chạy, commit dab3ca1). Code: `mcxplus/`.
Số liệu: `benchmark/results/mcx_upgrade/` (`cheap_*.jsonl`, `MCX-E.jsonl`, `cheap_gates.md`, `full_gates.md`,
`compare_MCX-E.{md,xlsx}`). Benchmark v1.0; baseline, EGA và MCX đã lưu không chạy lại.

## Phát hiện chính: lỗi nền của MCX

CatBoost 1.2.10 tự bật `model_shrink_rate = 0.01` khi có ràng buộc đơn điệu. Riêng phép co này làm loss trong của mô
hình tự do tăng 10.9% (houses) và 4.4% (diamonds). Đây là lý do chính khiến MCX gốc loại ràng buộc. Nhưng sửa riêng
lỗi này chưa đủ: đối chứng MCX-F (MCX gốc + sửa lỗi) vẫn chỉ dùng ràng buộc ở 20% số lần chạy và không thắng bộ nào.
Lý do còn lại: kiểm tra loss trên split early-stopping ~750 hàng rất nhiễu (ràng buộc sai dấu đôi khi thắng).

## Kiểm tra rẻ (5 bộ × seed 0–2)

| Biến thể | Hướng | Thắng đối chứng | Tệ nhất | Ràng buộc dùng | C1 | C2 |
|---|---|---:|---:|---:|---|---|
| MCX-F | đối chứng: chỉ sửa lỗi co | 0/5 | −0.08% | 20% | trượt | trượt |
| MCX-G | 1. chọn tham lam | 2/5 | −0.10% | 60% | trượt | đạt |
| MCX-S | 2. ràng buộc mềm (hints) | 0/5 | −0.82% | 73% | trượt | đạt |
| MCX-P | 3. từng phần / một đỉnh | 2/5 | −0.53% | 80% | trượt | đạt |
| MCX-T | 4. kiểm định p-value trên ICE | 1/5 | −0.02% | 13% | trượt | trượt |
| MCX-E | 5. EGA + MCX (so với EGA) | **5/5** | +0.02% | 67% | **đạt** | **đạt** |

Ghi chú: MCX-S bị lẫn yếu tố vì lưới 8 cấu hình chỉ còn 2 cấu hình CatBoost. MCX-P hầu như chỉ chọn đơn điệu (một lần
có hình một đáy); ràng buộc trên khoảng phân vị con làm houses tệ đi 0.53%. MCX-T: kiểm định trên ICE nghiêm hơn nhiều
(houses chỉ còn 1 ứng viên), nên ít ràng buộc được dùng.

## Chạy đầy đủ MCX-E (14 bộ × 5 seed)

- So với EGA (cổng đã ghi trước): thắng 10/14, Wilcoxon một phía p = 0.045 → G1 đạt; ràng buộc dùng 53% → G2 đạt;
  bỏ eye_movements và wine_quality còn 9/12 → G3 đạt.
- Mức lợi nhỏ: từ −0.73% (eye_movements) đến +0.28% (california) theo metric chính, đa số dưới 0.2%.
- So với CatBoost: thắng 11/14, sai số tương đối trung bình −3.62% (EGA: −3.2%), Wilcoxon của benchmark p = 0.091.
  Hạng trung bình 2.14 trong 11 thuật toán, hạng 1 ở 7 bộ.
- Kiểm tra đúng đắn: 31/33 lần không dùng ràng buộc cho kết quả trùng EGA đã lưu; 2 lần khác do chọn cấu hình.
- Thời gian train trung vị ×1.22 so với EGA.

## Đánh giá

Chỉ hướng 5 qua cổng. Bốn hướng còn lại trên đặc trưng gốc không thắng CatBoost ở n = 5000, khớp giả thuyết của spec
rằng lợi ích của ràng buộc đúng gần 0 khi dữ liệu nhiều. Hướng 5 có lợi nhất quán nhưng rất nhỏ và p sát 0.05; với
14 bộ, đó chưa phải bằng chứng mạnh. Hướng tiếp theo đáng làm: thay kiểm tra loss nhiễu bằng một quy tắc có cơ sở
(đánh đổi giữa khoảng cách tới nón đơn điệu và lợi về phương sai), và thử ở n nhỏ.
