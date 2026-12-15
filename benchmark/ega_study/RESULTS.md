# Nghiên cứu EGA: tóm tắt kết quả (2026-12-14)

Số liệu đầy đủ, tự sinh: `results/RESULTS_raw.md`. Ngưỡng đăng ký trước: `PREREG.md`, `EGA2.md`. Lý thuyết: `THEORY.md`, `EGA2.md`.

| phần | ngưỡng | kết quả |
|---|---|---|
| S tổng hợp | S1 EGA < CB ở ≥80% ô xiên, giảm ≥10% | ĐẠT: 100% ô, giảm trung vị 66% |
| | S2 hướng theo trục: thay đổi trong ±2% | TRƯỢT: EGA vẫn giảm 3,8% (tốt hơn, không phải gây hại) |
| | S3 EGA < RAND, S4 khôi phục hướng (sin ≤ 0,3), S5 xiên > trục | ĐẠT cả ba (sin trung bình 0,064) |
| A ablation 14 bộ | A1 k = 1, 5 an toàn | ĐẠT (k=1: 10/14, p=0,034; k=5: 9/14) |
| | A2 EGOP thắng PCA | ĐẠT: 10/14, p = 0,015 (PCA kém CatBoost) |
| | A3 mồi LightGBM tương đương | TRƯỢT sát: thắng CatBoost 10/14, nhưng lệch EGA trung vị 1,14% |
| | A4 EGA trên LightGBM thắng LightGBM | TRƯỢT sát: 10/14, TB −4,0%, p = 0,097 |
| E 35 bộ | E1 EGA thắng CatBoost ≥60%, p<0,05 | ĐẠT sát: 22/35, TB −3,5%, p = 0,048 (21 bộ mới riêng: 13/21, p = 0,20) |
| | E2 EGA thắng RAND | ĐẠT: 23/35, p = 0,010 |
| | E3 hạng trong {CatBoost, LightGBM, XGBoost, EGA} | EGA 1,80; CatBoost 1,91; LightGBM 2,89; XGBoost 3,40 |
| D1 | độ xiên dự đoán lợi ích (Spearman < 0) | TRƯỢT, NGƯỢC dấu: +0,36, p = 0,035 |
| F EGA-2 | F1 14 bộ ≥10/14, p<0,05 | TRƯỢT: 8/14, p = 0,086 |
| | F2 không gây hại (>1% kém tối đa 1 bộ) | ĐẠT: 0 bộ (EGA: 2) |
| | F3 35 bộ p<0,01; F4 thắng EGA ≥50% | TRƯỢT cả hai: 21/35, p = 0,042; thắng EGA 15/35 |
| DUP (khám phá) | nhân bản 3 đặc trưng quan trọng đạt ≥70% lợi ích EGA | TRƯỢT: chỉ khoảng 10% (pol −1,8% so với −19,7%) |

Lưu ý: pol/pol_reg và house_16H/house_16H_reg dùng cùng đặc trưng (khác biến mục tiêu), nên 35 bộ không hoàn toàn độc lập.

## Điều học được
1. Trên dữ liệu tổng hợp, câu chuyện lý thuyết đúng: hướng xiên làm cây theo trục trả giá lớn, EGA khôi phục đúng hướng
   (sin góc 0,03–0,09 ở n = 5000) và gần bằng ORACLE.
2. Trên dữ liệu thật, các bộ EGA thắng lớn (pol, pol_reg, Brazilian_houses, cpu_act) có hướng EGOP GẦN TRÙNG TRỤC
   (95–99% năng lượng trên một đặc trưng), nên lợi ích không đến từ "hướng xiên". Bản sao đặc trưng (DUP) không tái tạo
   được lợi ích, nên cũng không phải do nhân bản.
3. Giả thuyết mới (chưa kiểm định): phần trộn nhỏ (0,4–14% năng lượng) từ các đặc trưng khác biến một đặc trưng rời rạc
   (pol: 95–174 giá trị) thành cột gần liên tục (~5000 giá trị) sắp thứ tự các hàng BÊN TRONG mỗi mức của đặc trưng chính,
   theo hướng gradient. Một lần chia trên cột đó cắt được tương tác mà cây theo trục cần hai tầng. EGA-2 bỏ đúng các hướng
   này vì bộ lọc "gần trục", nên mất lợi ích.
4. EGA-2 (làm trơn Gauss tính đúng dạng đóng, chọn k theo khoảng cách trị riêng, lưới không gây hại) loại bỏ phần gây hại
   nhưng không cải thiện tổng thể. Định lý 1–3 của EGA2.md vẫn đúng và đã kiểm tra bằng số; điều sai là giả định rằng
   lợi ích thật đến từ hướng xiên.

## Không làm được từ môi trường này
TabPFN v2 (huggingface.co bị chặn), bộ dữ liệu OpenML/TabArena/TALENT mới (openml.org bị chặn), TabM/RealMLP/xRFM (cần
PyTorch, chưa cài).

## EGA-3 (2026-12-15, ngưỡng ở EGA3.md, số liệu ở results/EGA3_results.md)
Trượt 4/5 ngưỡng (chỉ M1 đạt), nên KHÔNG chạy tiếp trên 19 bộ còn lại.
- Giả thuyết "phá thế hòa theo thứ tự từ điển" bị bác: cột từ điển (EGA3) mất gần hết lợi ích trên pol (+4,1% so với −19,7%
  của EGA) và pol_reg (−3,6% so với −34,8%).
- Trộn ngẫu nhiên (RMIX) cũng mất lợi ích trên pol, pol_reg, elevators (EGA thắng RMIX 4/5 bộ lợi lớn), nên hướng EGOP
  cụ thể là quan trọng, không phải bất kỳ cách trộn nào. Riêng Brazilian_houses thì trộn ngẫu nhiên còn tốt hơn (−49%).
- Chỉ giữ thành phần trội (DOM) lấy lại 5–17% lợi ích, khớp với DUP.
- Kết luận: lợi ích của EGA trên pol, pol_reg cần chính hướng EGOP ở đúng độ lớn của nó, kể cả khi góc lệch khỏi trục nhỏ.
  Cả hai câu chuyện "hướng xiên" (theo độ xiên) và "phá thế hòa" đều không giải thích được. Cơ chế vẫn chưa xác định.
