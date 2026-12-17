# Đánh giá lại GRAFT sau vòng 10 và 11 (bản nháp 16/12/2026, cập nhật 17/12/2026)

Nguồn số liệu: `benchmark/results/round11/round11_eval_output.txt`, `benchmark/results/round10/round10_eval_output.txt`
(tóm tắt trong `docs/batch_20261216_results.md`). Luật đánh giá: mức nới lỏng của Long (05:27, 16/12).

## Kết luận ngắn

GRAFT cho lợi ích **nhỏ nhưng ổn định** so với CatBoost lưới 8 cấu hình trên 38 bộ mới chưa từng dùng
(Strong Success theo luật đã khoá trước). Nhưng ba kiểm tra của vòng 10 cho thấy lợi ích đó **chưa chứng minh được
đến từ ý tưởng cốt lõi** (nhân rừng + hiệu chỉnh GP), nên mức đánh giá trung thực là **Promising, chưa đủ cho bài báo
hội nghị top** nếu chưa có thêm bằng chứng.

## Điểm mạnh

- Vòng 11, GRAFT_C64 so với CatBoost: 22 thắng / 7 hoà / 9 thua trên 38 bộ, trung bình −0,65%, trung vị −0,04%,
  Holm p = 0,033. Tệ nhất chỉ +6,7%. Mạnh nhất ở bộ mất cân bằng (−2,4%, 4/0/2).
- GRAFT_XGB_FIX so với XGBoost (vòng 10, 20 bộ): −0,93%, 15/2/3, Holm p = 0,013. Phần hiệu chỉnh GP giúp được cả
  với mô hình nền khác.

## Điểm yếu (cần nói thẳng trong bài)

1. **Hiệu ứng rất nhỏ**: trung vị −0,04% nghĩa là trên bộ điển hình gần như bằng CatBoost; trung bình bị kéo bởi vài bộ.
2. **Ngân sách tinh chỉnh không cân bằng** (0a): CatBoost tìm ngẫu nhiên 100 cấu hình đã tốt hơn CatBoost 8 cấu hình
   −0,89%, và GRAFT so với nó chỉ còn 10/0/10 (−0,22%, không ý nghĩa). Vòng 11 so với CatBoost 8 cấu hình nên có thể
   một phần lợi ích là do GRAFT dùng nhiều tính toán hơn.
3. **Nhân rừng chưa hơn nhân thường** (0d): GRAFT so với cùng khung nhưng nhân RBF −0,70% (8/3/9), nhân Laplace ARD
   −0,25% (7/3/10), Holm p = 1,0. Điểm mới lạ chính của GRAFT chưa có bằng chứng.
4. **Một baseline xếp chồng đơn giản thắng GRAFT** (0e): STACK_GP tốt hơn GRAFT trên 17/20 bộ cũ; vòng 11 STACK_GP_C64
   so với GRAFT_C64 22/0/16, trung bình −4,3% nhưng dao động rất mạnh (từ −95% đến +24%), Holm p = 0,41.
5. **Chậm**: cả GRAFT_C64 và STACK_GP_C64 chậm hơn CatBoost khoảng 100 lần (trung vị).

## Mức đánh giá đề xuất

| Thuật toán | Mức | Lý do |
|---|---|---|
| GRAFT (C64) | Promising | Strong so với CatBoost 8 cấu hình, nhưng hoà khi CatBoost được tinh chỉnh ngang ngân sách; nhân rừng chưa hơn RBF |
| STACK_GP (C64) | Promising | Thắng nhiều nhưng không ổn định; về bản chất là xếp chồng, ít mới lạ |
| GRAFT_XGB_FIX | Strong (so với XGBoost) | Cần thêm vòng 11 trước khi kết luận |
| GRAFT_LAPLACE2 | Âm nhẹ | Theo luật 05:27: rà code, thử một biến thể nữa |
| GRAFT_FAST2 | Failed | +7,1% và chậm hơn GRAFT, không đạt cả mục tiêu tốc độ |

## Việc cần để quyết định có viết bài hay không

1. Xong `ref-r11-1`, `ref-r11-2`, rồi chạy lại `round11_eval.py` để so GRAFT với baseline tốt nhất của từng bộ.
2. So GRAFT_C64 với CatBoost_RS100 trên 38 bộ vòng 11 (cùng ngân sách thời gian), đặt tiêu chí trước khi chạy.
3. Nếu (2) vẫn hoà: chuyển trọng tâm sang STACK_GP và tìm cách làm nó ổn định (ví dụ chọn trọng số xếp chồng bằng
   kiểm định chéo lồng nhau), vì đó là hướng có lợi ích lớn nhất hiện có.

## Tiêu chí so ngang ngân sách (ghi 17/12/2026 08:40 UTC, trước khi đọc bất kỳ kết quả `r11-rs100-*` nào)

- Dữ liệu: `r11-rs100-1..4` (CatBoost_RS100: 8 cấu hình lưới + 92 cấu hình ngẫu nhiên cố định, chọn trên validation),
  38 bộ vòng 11, seed 0–2, chỉ số 1−AUC / 1−R² như vòng 11.
- Hai phép so: GRAFT_C64 so với CatBoost_RS100 và STACK_GP_C64 so với CatBoost_RS100; Wilcoxon một phía trên hiệu
  trung bình theo seed, Holm trên 2 phép so; bậc như vòng 11 (Strong Success: Holm p < 0,05 và rel trung bình < 0;
  Promising: rel < 0 và (p < 0,10 hoặc thắng > thua); Inconclusive: |rel| ≤ 0,5%; Failed: rel > +1% và thua > thắng).
- Chỉ kết luận khi đủ 38 bộ × 3 seed. Thêm vào `experiments/round11_eval.py`, mục "Equal budget".
- Mô tả kèm: CatBoost_RS100 so với CatBoost, tỉ lệ thời gian tinh chỉnh.

### Kết quả so ngang ngân sách (17/12/2026, đủ 38 bộ × 3 seed; `round11_eval_output.txt`, mục "Equal budget")

| So sánh | W/T/L | rel trung bình | trung vị | Holm p | Bậc |
|---|---|---|---|---|---|
| GRAFT_C64 so với CatBoost_RS100 | 18/0/20 | +0,62% | +0,05% | 0,98 | không đạt (âm nhẹ: rel ∈ (0, +1%]) |
| STACK_GP_C64 so với CatBoost_RS100 | 19/0/19 | −4,32% | +0,11% | 0,98 | không đạt (thắng = thua; trung bình bị kéo bởi vài bộ) |

- CatBoost_RS100 so với CatBoost 8 cấu hình: 22/0/16, +0,01% trung bình, p = 0,18: trên 38 bộ này, 100 cấu hình gần
  như không hơn 8 cấu hình. Thời gian tinh chỉnh RS100 ≈ 97× CatBoost, tức ngang GRAFT_C64 (96,6×) và STACK_GP_C64 (102,9×).
- Vậy ở cùng ngân sách thời gian, **GRAFT_C64 hoà CatBoost_RS100** (giống kết quả 0a của vòng 10 trên 20 bộ EXTRA):
  mức Strong Success so với CatBoost 8 cấu hình (Holm p = 0,033) không giữ được khi đối thủ được tinh chỉnh ngang
  ngân sách, dù chính RS100 không tốt hơn CatBoost 8 cấu hình một cách có ý nghĩa. Nhiều cặp chênh lớn theo cả hai
  hướng (aps_failure +16%, santander_customer_satisfaction +12%, visualizing_soil +32%; video_game_fps −10%,
  polish_companies −9%).
- STACK_GP_C64: lợi thế trung bình đến từ vài bộ rất lớn (video_game_fps −96%, visualizing_soil −65%, rossmann −29%,
  airfoil −21%), còn trung vị +0,11% và số bộ thắng bằng số bộ thua. Đúng như mục 3 ở trên: nếu tiếp tục thì cần làm
  STACK_GP ổn định hơn.

## Cập nhật 17/12/2026: phép so ngang ngân sách trên 38 bộ vòng 11

Nguồn: phần "Equal budget" trong `benchmark/results/round11/round11_eval_output.txt` (114/114 job CatBoost_RS100,
tiêu chí khoá trong commit 39411e7 trước khi đọc kết quả). Tôi chạy lại `experiments/round11_eval.py` và ra đúng
các số này.

| So sánh | W/T/L | trung bình | trung vị | Holm p | Mức |
|---|---|---|---|---|---|
| GRAFT_C64 so với CatBoost_RS100 | 18/0/20 | +0,62% | +0,05% | 0,98 | âm nhẹ |
| STACK_GP_C64 so với CatBoost_RS100 | 19/0/19 | −4,32% | +0,11% | 0,98 | âm nhẹ |
| CatBoost_RS100 so với CatBoost 8 cấu hình (thông tin) | 22/0/16 | +0,01% | −0,23% | 0,18 | |

**Điểm lạ: 100 cấu hình gần như không hơn 8 cấu hình.** Nguyên nhân là chọn cấu hình bị khớp quá vào tập kiểm định:
trên tập kiểm định, cấu hình tốt nhất trong 100 cấu hình tốt hơn cấu hình tốt nhất trong 8 trên cả 38/38 bộ
(trung bình −6,4% sai số), nhưng trên tập kiểm tra chỉ tốt hơn ở 22/38 bộ. Tệ nhất là các bộ nhỏ hoặc gần như hoàn hảo
(video_game_fps +24%, video_transcoding +15%, heart_disease +7%, sat11 +7%, credit_g +5%). Vậy CatBoost_RS100 không
mạnh hơn đều tay mà nhiễu hơn, và lợi thế nhỏ của GRAFT (trung vị −0,04% so với CatBoost 8 cấu hình) bị nhiễu đó che.

**Hai kết quả không mâu thuẫn:** GRAFT tốt hơn CatBoost 8 cấu hình một cách ổn định nhưng rất ít, và mức tốt hơn đó
không đủ lớn để còn ý nghĩa khi đối thủ được tinh chỉnh khác đi. Bỏ 1 bộ có sai số tương đối lệch quá 20%
(visualizing_soil), GRAFT so với CatBoost_RS100 là −0,23% trung bình.

**Mức cập nhật:** GRAFT và STACK_GP đều "âm nhẹ" khi so ngang ngân sách. Theo luật của Long (05:27, 16/12) chưa xếp
Failed; hướng tiếp theo là biến thể, không phải bỏ.

## Hướng biến thể đề xuất

1. **GRAFT trên nền đã tinh chỉnh kỹ**: dùng chính cấu hình CatBoost_RS100 làm nền rồi hiệu chỉnh GP; nếu hiệu chỉnh
   vẫn giúp thì đó là bằng chứng sạch cho phần GP, tách khỏi ngân sách tinh chỉnh.
2. **Chọn cấu hình bằng kiểm định chéo** cho cả CatBoost và GRAFT, để bớt khớp quá vào tập kiểm định (vấn đề vừa thấy).
3. **Xếp chồng nhiều nền** (CatBoost + ExtraTrees + GP): ExtraTrees và RandomForest tốt nhất ở 13/38 bộ vòng 11, nơi
   GRAFT bám theo CatBoost nên thua.
