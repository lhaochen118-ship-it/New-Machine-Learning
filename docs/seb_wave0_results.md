# Vòng 4 — SEB, Wave 0: kết quả

Kế hoạch: `docs/seb_wave0_plan.md`, đẩy lên ở commit af270e4 **trước** khi chạy. Phân tích làm
đúng theo kế hoạch, không có thay đổi sau khi xem kết quả. 144 job (8 phương pháp × 6 bộ × 3
seed) chạy xong, không có lỗi.

**Kết luận theo quy tắc đăng ký trước: G1 và G2 cùng trượt, nên dừng SEB. Xếp loại: Failed.**

## Cổng

| cổng | kết quả | số liệu |
|---|---|---|
| G1, cơ chế trên LightGBM | **TRƯỢT** | SEB-LGBM thắng 5/6 bộ, nhưng trung bình r = −0.64% (cần ≤ −1%). HG-LGBM: 4/6, r = +0.18% |
| G2, cơ chế trên CatBoost | **TRƯỢT** | HG-CatBoost thua cả 6/6 bộ, r = +3.8% |
| G3, chi phí so với engine | LGBM đạt (2.4×, 2.8×); CatBoost trượt (10×, 13×) | |
| G3′, chi phí so với control cùng vòng lặp | đạt (0.89×–1.11×) | |
| G4, đúng đắn | **ĐẠT** | LGB-check khớp LightGBM, sai lệch lớn nhất 5e−9 |

## Điểm test trung bình theo bộ (log loss hoặc RMSE, thấp hơn là tốt hơn)

| bộ | LightGBM | HG-LGBM | SEB-LGBM | CatBoost | CB-loop | HG-CatBoost | SEB-CatBoost |
|---|---|---|---|---|---|---|---|
| MagicTelescope | 0.3413 | 0.3411 | 0.3401 | **0.3313** | 0.3328 | 0.3317 | 0.3326 |
| pol | 0.0447 | 0.0450 | 0.0450 | **0.0364** | 0.0375 | 0.0408 | 0.0411 |
| eye_movements | 0.6517 | 0.6468 | **0.6418** | 0.6468 | 0.6533 | 0.6531 | 0.6529 |
| cpu_act | 2.542 | 2.588 | 2.524 | **2.330** | 2.384 | 2.377 | 2.454 |
| elevators | 0.00241 | 0.00240 | 0.00237 | 0.00222 | **0.00220** | 0.00233 | 0.00231 |
| wine_quality | 0.6728 | 0.6718 | 0.6691 | **0.6610** | 0.6629 | 0.6757 | 0.6725 |

Điểm của LightGBM và CatBoost trùng với vòng 3b.

## Kiểm định (Wilcoxon một phía, H1: biến thể tốt hơn)

| so sánh | r trung bình | trung vị r [CI 95%] | thắng/thua (6 bộ) | p (6 bộ) | thắng (18 cặp) | p (18 cặp) |
|---|---|---|---|---|---|---|
| HG-LGBM vs LightGBM | +0.18% | −0.11% [−0.59%, +1.24%] | 4/2 | 0.50 | 10 | 0.50 |
| SEB-LGBM vs LightGBM | −0.64% | −0.64% [−1.47%, +0.19%] | 5/1 | 0.11 | 11 | 0.037 |
| HG-CatBoost vs CatBoost | +3.8% | +2.1% [+0.5%, +8.8%] | 0/6 | 1.00 | 2 | 1.00 |
| SEB-CatBoost vs CatBoost | +4.3% | +3.0% [+0.7%, +9.3%] | 0/6 | 1.00 | 0 | 1.00 |
| HG-CatBoost vs CB-loop | +2.7% | +1.0% [−0.3%, +7.4%] | 3/3 | 0.84 | 6 | 0.99 |
| CB-loop vs CatBoost | +1.1% | +0.7% [−0.2%, +2.8%] | 1/5 | 0.95 | 4 | 1.00 |

## Đọc kết quả

1. **Trên LightGBM, tín hiệu nhỏ và không đạt ngưỡng.** Phiên bản đầy đủ (gradient trung thực
   cộng co lá) tốt hơn LightGBM trên 5/6 bộ, khoảng 0.6%. p = 0.037 trên 18 cặp, nhưng không đạt
   ngưỡng −1% đã đặt. Riêng gradient trung thực thì không có tác dụng (r = +0.18%). Phần lớn lợi
   ích đến từ co lá, mà co lá thì gần với các công trình đã có (JSRT, hierarchical shrinkage).
2. **Trên cây đối xứng của CatBoost, gradient trung thực làm hại rõ.** HG-CatBoost tệ hơn chính
   control CB-loop của nó: pol +8.9%, elevators +6.0%. **[Giả thuyết, chưa kiểm]** Lá của cây đối
   xứng độ sâu 6–8 trên ~4250 dòng thường rất nhỏ. Ở đó giá trị lá tự loại trừ dao động mạnh, và
   F̃ lệch xa mô hình F thực sự được dùng để dự đoán. Booster vì thế đuổi theo những mục tiêu không
   khớp với mô hình của chính nó.
3. **Ngay cả SEB-LGBM cũng vẫn thua CatBoost trên 5/6 bộ.** Ngoại lệ là eye_movements: 0.6418 so
   với 0.6468. SEB không thu hẹp được khoảng cách đến CatBoost, đúng như rủi ro đã nêu trong
   `next_directions.md`: lợi thế của CatBoost nằm ở cây đối xứng, không ở gradient.
4. **Đây là bằng chứng chống lại mệnh đề "bỏ lạc quan tự dùng lại thì giảm lỗi test"** khi λ,
   min_child và learning rate đã được tune. Mệnh đề 1 vẫn đúng về toán (F̃ không tương quan với
   nhiễu của chính mẫu ở bậc một), nhưng điều đó không chuyển thành lỗi test thấp hơn.

## Quyết định

Theo kế hoạch: **dừng SEB**, không chạy Wave 1. Hướng tiếp theo trong `next_directions.md` là PST
(cây chia sẻ điểm cắt một phần), do một luồng khác chạy song song.

Dữ liệu thô: `results/round4_seb/wave0.jsonl`. Bảng: `wave0_means.csv`. Cổng: `wave0_gates.txt`.
