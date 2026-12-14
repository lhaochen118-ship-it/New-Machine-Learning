# Vòng 6: kết quả Wave 0 của WPL (lá với prior Walsh)

Kế hoạch: `docs/round6_plan.md`, đẩy lên ở commit 98f2c08 **trước** khi chạy. 90 lần chạy (6 bộ × 3
seed × 5 biến thể), không lỗi. Phân tích đúng theo kế hoạch (`experiments/round6_walsh_stats.py`).
(Sau commit đó tôi chỉ sửa một dòng công thức bị viết lộn xộn trong mệnh đề 3; cổng không đổi.)

**Kết luận theo quy tắc đăng ký trước: G1 và G2 cùng trượt, dừng WPL. Xếp loại: Failed.**

## Cổng

| cổng | kết quả | số liệu |
|---|---|---|
| G1: ρ 0.5 vs 1, depth 6, r ≤ −1% và tốt hơn ≥ 5/6 | **TRƯỢT** | r TB −1.18%, nhưng chỉ tốt hơn 3/6, p một phía 0.34; chỉ số phụ +1.7% |
| G2: lợi ích lớn hơn ở depth 8 trên ≥ 4/6 | **TRƯỢT** | 2/6 |

## Theo bộ (sai số chính, r so với ρ = 1 cùng engine, trung bình 3 seed)

| bộ | ρ 0.5, d6 | ρ 0.25, d6 | ρ 0.5, d8 | số cây d6 (ρ 1 → 0.5 → 0.25) |
|---|---:|---:|---:|---|
| MagicTelescope | +0.41% | +1.18% | −1.11% | 239 → 408 → 895 |
| cpu_act | **−6.82%** | **−11.62%** | −9.60% | 348 → 635 → 955 |
| elevators | **−4.77%** | −1.82% | −4.19% | 470 → 868 → 1000 |
| eye_movements | −1.26% | +1.56% | +2.27% | 143 → 302 → 283 |
| pol | +3.41% | +53.30% | +7.71% | 656 → 993 → 1000 |
| wine_quality | +1.96% | +7.18% | +2.56% | 305 → 434 → 387 |

## Đọc kết quả

- Hướng của hiệu ứng khớp mệnh đề 3 ở cả hai chiều: có ích trên hai bộ hồi quy trơn (cpu_act,
  elevators), có hại trên pol, bộ mà các tương tác bậc cao của split quan trọng. Ở cpu_act, ρ 0.25 trên
  engine numpy (sai số 0.0165) còn tốt hơn CatBoost đã lưu (0.0178) và ngang ExtraTrees. Nhưng hiệu ứng
  đổi dấu theo bộ, nên một ρ cố định không qua cổng.
- **Nhiễu đo lường cần nói rõ:** ρ < 1 thu nhỏ mỗi bước, nên cần nhiều cây hơn; ở pol và elevators
  nhiều lần chạy chạm trần 1000 vòng. Một phần tác hại ở pol (nhất là ρ 0.25: +53%) có thể là do trần
  vòng, không phải do prior. Wave 0 không tách được hai thứ này.
- G2 trượt: lá mỏng hơn (depth 8) không làm lợi ích lớn hơn một cách nhất quán, nên cơ chế "giảm nhiễu
  lá mỏng" không được ủng hộ như dự đoán.

## Nếu muốn đi tiếp (cần một wave mới, đăng ký lại)

Chỗ yếu là ρ cố định. Biến thể tự nhiên là chọn ρ cho từng cây bằng marginal likelihood (empirical
Bayes, một chiều, dạng đóng), kèm trần vòng cao hơn để bỏ nhiễu đo lường ở trên. Đây là giả thuyết sau
khi thấy kết quả, nên phải đăng ký cổng mới trước khi chạy. Kỳ vọng thực tế: giữ được lợi ích ở bộ hồi
quy trơn, và chỉ bớt được tác hại ở pol nếu marginal likelihood nhận ra tương tác bậc cao.

## Tóm tắt vòng 6

Chẩn đoán phần dư cho thấy sau CatBoost gần như không còn cấu trúc mà họ mô hình khác đoán được, và
chẩn đoán này còn đánh giá thấp dư địa (EGA thắng ở chỗ chẩn đoán nói không còn gì). Trong ba ứng viên,
hai cái có prior art; cái còn lại (WPL) mới nhưng trượt Wave 0. Vòng này **không** tìm ra một thuật toán
mới hoàn toàn có cơ sở vững để khẳng định sẽ hoạt động tốt.
