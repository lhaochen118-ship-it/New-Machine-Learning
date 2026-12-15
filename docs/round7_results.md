# Vòng 7 — Kết quả: RFA (tăng cường bằng cột phần dư có điều kiện) — ÂM TÍNH, dừng theo luật đăng ký trước

Kế hoạch: `docs/round7_plan.md` (đẩy ở 4a2640b trước khi chạy; phụ lục 1 đẩy ở 7df2230 trước khi chạy S0b).
Dữ liệu thô: `results/round7_rfa/synth.jsonl`, `stats.json`, `stats_output.txt`. Benchmark 14 bộ **không chạy**.

## 1. Số liệu (dữ liệu tổng hợp, 3 seed, sai số = MSE so với f thật / var(y))

| Bộ | CB | RFA | LIN | PRED | RFA vs CB | Tầm quan trọng cột mới (RFA) |
|---|---|---|---|---|---|---|
| S1 (tín hiệu nằm ở phần dư e) | 0.0605 | 0.0224 | 0.0517 | 0.0453 | **−63.0%** | 0.73–0.83 |
| S0 (tín hiệu nằm ở w, nhiễu 0.2) | 0.0024 | 0.0031 | 0.0029 | 0.0033 | **+39.9%** | 0.13–0.19 |
| S0b (như S0, nhiễu 1.0) | 0.0222 | 0.0261 | 0.0289 | 0.0251 | **+17.4%** | 0.21–0.22 |

- **G3 (gốc): TRƯỢT.** S1 đạt (≤ −30%), S0 trượt (cần ≤ +2%).
- **G3b (phụ lục 1, S0b ≤ +2%): TRƯỢT.** Nên theo luật đã đăng ký: dừng RFA, không chạy benchmark.

## 2. Điều đã xác nhận (cơ chế)

- Khi tín hiệu nằm trong "đổi mới" e = w − m(z), cột phần dư phi tuyến giúp rất mạnh (−63%), hơn hẳn
  phần dư tuyến tính (−15%) và cột dự báo m̂ (−25%). Đúng như mệnh đề 1–3: biên cong w = m(z) + c trở
  thành ngưỡng trục trên r = w − m̂(z), và cây trục cần ít ô hơn nhiều.

## 3. Điều đã bác bỏ (lời hứa "không hại")

- Mệnh đề 4 (lớp hàm chỉ rộng ra, không rò rỉ nhờ cross-fit) là đúng về mặt biểu diễn, nhưng **không**
  suy ra "không hại" với cây tăng cường tham lam. Khi tín hiệu nằm ở w, cây vẫn dùng cột mới 13–22% tầm
  quan trọng (cột thay thế tương quan, có nhiễu ước lượng m̂), và sai số tăng 17–40%. Cả ba nhánh thêm cột
  (RFA, LIN, PRED) đều bị, nên đây là rủi ro chung của việc thêm cột không có chọn lọc.
- Hệ quả thực tế: trên dữ liệu thật, không biết trước tín hiệu nằm ở đâu, nên RFA thuần có thể hại trên
  các bộ "giống S0". Muốn dùng được cần một bước chọn cột hoặc chọn CB/RFA trên validation — đó là ý mới
  cần kế hoạch mới, không được sửa sau khi thấy kết quả.
- Bài học cho luồng EGA: thêm cột (kể cả cột "đúng hình học") có thể làm hại khi cây tham lam chọn nhầm
  cột thay thế; lưới chọn trên validation của EGA là cần thiết, không chỉ là tinh chỉnh.

## 4. Sai sót của tôi trong thiết kế

- Cổng S0 dùng ngưỡng tương đối trên một mẫu số gần 0 (CB gần hoàn hảo), nên quá nhạy. Tôi đã thêm S0b
  (có ghi là sửa sau khi thấy kết quả) để kiểm tra công bằng hơn; S0b vẫn trượt, nên kết luận không đổi.

## 5. Ước lượng thật về NeurIPS

- RFA như hiện tại: gần 0%. Có cơ chế đẹp trên dữ liệu tổng hợp nhưng thất bại ở tính chất "không hại",
  chưa có kết quả benchmark, và có công trình liên quan (Rotation Forest, EGA, phần dư có điều kiện trong
  knockoffs / decorrelation importance).
- Một biến thể có bước chọn được cross-fit có thể đáng thử, nhưng kỳ vọng tốt nhất là lợi nhỏ trên vài bộ
  (elevators, Ailerons, cpu_act, houses), khả năng thành bài NeurIPS độc lập vẫn thấp (ước chừng < 10%).
