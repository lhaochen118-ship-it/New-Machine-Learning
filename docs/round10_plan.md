# Vòng 10: kế hoạch thí nghiệm cho cả 6 hướng (viết và commit trước khi chạy)

*2026-12-16. Hướng và lập luận: `docs/next_directions_round10.md`. Code: `graft/variants.py` (một estimator
`GRAFTX` có công tắc cho từng hướng; khi mọi công tắc ở mặc định nó cho lại đúng GRAFT vòng 9, sai khác 0 trên dữ
liệu thử), `benchmark/plugins/round10_plugin.py`, `experiments/round10_catboost_rs.py`,
`experiments/round10_eval.py`. Mọi ngưỡng dưới đây cố định trước khi có kết quả; nếu phải đổi thì ghi thành sửa đổi
có ngày, không xoá bản cũ.*

## Quy ước chung

* Benchmark v1.0 (trừ kiểm tra 0f), split, seed, lưới 8 cấu hình, chọn trên validation: như vòng 9.
* Sai số = 1 − accuracy hoặc 1 − R². `rel` của A so với B trên một dataset = trung bình theo seed của
  (err_A − err_B) / err_B. Kiểm định Wilcoxon theo dataset trên chênh lệch sai số tuyệt đối trung bình theo seed, bỏ
  các dataset chênh bằng 0, như `experiments/round9_confirm.py`.
* **Wave 0** (hướng 1–5): 6 dataset của vòng 9 (MagicTelescope, pol, eye_movements, cpu_act, elevators,
  wine_quality) × seed 0–2, so với kết quả GRAFT đã lưu (`benchmark/results/round9/explore14_graft.jsonl`). Hướng 5
  chỉ có nghĩa với phân loại nên Wave 0 của nó dùng 7 dataset phân loại của bộ 14 × seed 0–2.
* **Xác nhận** (chỉ khi qua Wave 0): 20 dataset Bổ sung 2 của vòng 9, bỏ Bioresponse vì chi phí (≈ 30 phút mỗi seed
  với 419 đặc trưng), × seed 0–2 (giảm từ 5 seed để vừa thời gian tính; ghi rõ khi báo cáo). So với GRAFT đã lưu
  (`confirm21_graft.jsonl`, cùng seed) và với CatBoost/LightGBM/XGBoost (`ega_study/results/extended.jsonl`).
* **Cảnh báo cần ghi trong báo cáo:** 21 dataset Bổ sung 2 đã được dùng một lần để xác nhận GRAFT ở vòng 9. Với các
  so sánh "biến thể so với GRAFT" ở vòng này chúng vẫn là dữ liệu chưa dùng để *thiết kế* biến thể, nhưng không còn
  hoàn toàn mới.
* Holm cho các kiểm định xác nhận của hướng 2, 3, 5 (cùng câu hỏi "tốt hơn GRAFT") và cho 2 mô hình nền của hướng 4.

## Hướng 0 — kiểm chứng độ bền

| Mã | Thí nghiệm | Dữ liệu | Tiêu chí (cố định trước) |
|---|---|---|---|
| 0a | **CatBoost_RS100**: 8 cấu hình lưới + 92 cấu hình ngẫu nhiên cố định (lr, depth, l2, random_strength, bagging_temperature), chọn trên validation | 21 dataset Bổ sung 2 × 5 seed | **ĐẠT** nếu GRAFT (8 cấu hình, đã lưu) tốt hơn CatBoost_RS100: Wilcoxon một phía p < 0.05 và rel trung bình < 0 |
| 0b | CatBoost với `border_count` 1024 và 4096 (cùng lưới 8 cấu hình) | nyc-taxi, MiniBooNE, elevators, house_sales × 5 seed | Mô tả. Trên nyc-taxi: nếu CatBoost tốt hơn của hai mức lấy lại ≥ 50% lợi ích của GRAFT so với CatBoost 254 ngưỡng, kết luận "lợi ích ở nyc-taxi chủ yếu là độ phân giải" |
| 0c | **GPBoost** 1.8 (Sigrist 2022): cây LightGBM + GP nhân mũ (Matérn-1/2) đẳng hướng trên không gian hạng, Vecchia 20 láng giềng, dừng sớm trên cùng phần tách nội bộ; 8 cấu hình lưới LightGBM | 6 dataset Wave 0 × seed 0 | Mô tả (1 seed, không kiểm định). Nhân ARD bị loại vì một cấu hình, 100 vòng, mất > 10 phút trên elevators |
| 0d | **Cắt bỏ nhân**: GRAFT giữ nguyên, thay nhân rừng bằng Gauss-ARD (`GRAFT_RBF`) và Laplace-ARD (`GRAFT_LAPARD`), siêu tham số bằng ML-II của sklearn trên cùng mẫu con 1000 dòng | 20 dataset × seed 0–2 | **Nhân rừng có đóng góp** nếu GRAFT tốt hơn *cả hai*: Wilcoxon một phía p < 0.05 sau Holm (2 so sánh) |
| 0e | **STACK_GP**: CatBoost + ROF-GP (nhân rừng, ML-II trên y), trộn tuyến tính trên dự báo ngoài mẫu (OOF CatBoost, LOO của GP) bằng bình phương tối thiểu hoặc hồi quy logistic | 20 dataset × seed 0–2 | **Phần dư chéo + cổng có đóng góp** nếu GRAFT tốt hơn STACK_GP: Wilcoxon một phía p < 0.05 |
| 0f | Benchmark **v1.1** (đã sửa rò rỉ eye_movements, chia theo thời gian cho electricity, bỏ dòng trùng train) cho CatBoost và GRAFT | eye_movements, electricity × 5 seed | Mô tả: rel của GRAFT so với CatBoost dưới v1.1 |

## Hướng 1 — GRAFT-Fast (`GRAFT_FAST`)

Phần dư chéo chỉ của cấu hình 0 (8 × 5 → 5 lần fit cho phần dư), ML-II trên 500 dòng thay vì 1000, và Nyström
m = 2000 khi trung bình phần tử ngoài đường chéo của nhân đã chuẩn hoá (trên 500 dòng) ≥ 0.5, ngược lại nhân chính
xác. Không dùng rừng ngẫu nhiên hữu hạn (kiểm tra vòng 10 cho thấy nó chỉ tốt khi nhân gồ ghề, lúc đó nhân chính xác
cũng rẻ).

* Wave 0 **ĐẠT** nếu cả ba: (i) trung vị theo dataset của |rel so với GRAFT| ≤ 0.2%; (ii) rel trung bình so với
  GRAFT ≤ +0.3%; (iii) trung vị theo job của (thời gian tinh chỉnh + thiết lập) / thời gian tinh chỉnh CatBoost ≤ 4.
* Xác nhận **ĐẠT** nếu cùng ba điều kiện trên 20 dataset.

## Hướng 2 — hình học nhân chọn bằng LOO (`GRAFT_LOOGEO`)

Bắt đầu từ ML-II trên y như GRAFT. Trên phần dư chéo của cấu hình 0, chia một mẫu con 2000 dòng làm hai nửa A, B.
Trên A, với mỗi hệ số co giãn c ∈ {0.5, 1, 2} của α, tối ưu s²_r (9 giá trị) và λ theo rủi ro LOO dạng đóng (L-BFGS,
40 vòng); giữ c tốt nhất. Chấp nhận bộ mới chỉ khi rủi ro LOO trên nửa B cũng thấp hơn bộ ML-II.

* Wave 0 **ĐẠT** nếu cả ba: rel trung bình so với GRAFT ≤ −0.5%; thắng GRAFT ≥ 4/6 dataset (hoà không tính là
  thắng); không dataset nào tệ hơn GRAFT quá +1%.
* Xác nhận **ĐẠT** nếu tốt hơn GRAFT với Wilcoxon một phía p < 0.05 sau Holm (họ hướng 2, 3, 5) và rel trung bình < 0.

## Hướng 3 — GRAFT-BF (`GRAFT_BF`)

Sau GRAFT (vòng 1), nếu γ > 0: fit lại mô hình nền với offset γ·μ₋ᵢ (giá trị bỏ-một của GP, dạng đóng), lấy phần dư
chéo của mô hình mới (offset cũng cố định trên mọi fold), fit lại GP và cổng. Giữ vòng 2 chỉ khi rủi ro LOO trên tập
huấn luyện giảm. Một vòng duy nhất.

* Wave 0 và xác nhận: cùng tiêu chí với hướng 2.

## Hướng 4 — GRAFT trên mô hình nền khác (`GRAFT_LGBM`, `GRAFT_XGB`)

Mọi thứ như GRAFT, chỉ thay CatBoost bằng LightGBM hoặc XGBoost (cùng 8 cấu hình lưới và cách dừng sớm như baseline
của benchmark).

* Wave 0 **ĐẠT** (riêng từng mô hình nền) nếu cả ba: rel trung bình so với chính mô hình nền ≤ −1%; thắng ≥ 4/6; không
  dataset nào tệ hơn mô hình nền quá +2%.
* Xác nhận **ĐẠT** nếu tốt hơn mô hình nền với Wilcoxon một phía p < 0.05 sau Holm (2 mô hình nền) và rel trung bình
  ≤ −1%. Báo cáo thêm (mô tả) so với GRAFT-CatBoost.

## Hướng 5 — phân loại với mode Laplace (`GRAFT_LAPLACE`)

Giữ đúng prior mà GRAFT ngầm dùng (f ~ GP(0, (mean d / λ) K), với d = 1/w của bước IRLS tại biên CatBoost), thay một
bước IRLS bằng Newton đến mode (Rasmussen & Williams 2006, thuật toán 3.1, có giảm bước), rồi cổng LOO trên tuyến
tính hoá tại mode.

* Wave 0 (7 dataset phân loại × seed 0–2) **ĐẠT** nếu cả ba: rel trung bình so với GRAFT ≤ −0.3%; thắng ≥ 4/7; không
  dataset nào tệ hơn GRAFT quá +1%.
* Xác nhận trên 8 dataset phân loại của Bổ sung 2 (bỏ Bioresponse): tiêu chí như hướng 2.

## Xếp hạng cuối mỗi hướng

* **Strong Success**: qua xác nhận và (với hướng 2, 3, 5) tốt hơn cả CatBoost với Wilcoxon p < 0.05.
* **Promising**: qua xác nhận.
* **Inconclusive**: qua Wave 0, trượt xác nhận.
* **Failed**: trượt Wave 0.
* Hướng 0 không xếp hạng; mỗi kiểm tra báo ĐẠT/TRƯỢT hoặc kết quả mô tả.

## Thứ tự chạy

0b → 0a (song song) → Wave 0 của 1, 2, 3, 4, 5 → 0d, 0e, 0f → 0c → xác nhận của các hướng qua Wave 0. Máy có 4 lõi; mỗi
job chạy 1 luồng.

## Sửa đổi 2026-12-16 04:33 UTC (trước khi có bất kỳ kết quả nào của 0a)

* **0a bỏ Bioresponse**, giống phần xác nhận: sau 9 phút chưa xong job Bioresponse nào (100 cấu hình × 419 đặc trưng),
  ước tính riêng Bioresponse mất nhiều giờ. 0a chạy trên 20 dataset × 5 seed; tiêu chí giữ nguyên.
* **Thứ tự**: 0f, 0d/0e, 0c chạy trước, 0a chạy sau cùng. Nếu 0a không kịp xong, báo cáo ghi rõ số cặp (dataset, seed)
  đã xong và chỉ kiểm định trên các dataset đủ 5 seed, ghi là kết quả một phần.

## Sửa đổi 2026-12-16 05:15 UTC: lỗi cài đặt trong GRAFT_XGB (phát hiện sau Wave 0, trước khi chạy lại)

`raw_base` của XGBoost dự báo bằng mọi cây đã fit, kể cả 30 vòng sau điểm dừng sớm tốt nhất, trong khi baseline
XGBoost (`XGBRegressor.predict`) chỉ dùng các cây đến `best_iteration`. Hệ quả: ngay cả khi cổng γ = 0, GRAFT_XGB
khác XGBoost (ví dụ pol +2.15%, đúng là dataset làm hướng 4/XGBoost trượt ngưỡng "tệ nhất ≤ +2%"). LightGBM và
CatBoost không bị (cả hai mặc định dùng mô hình tốt nhất).

* Kết quả Wave 0 đã chạy của GRAFT_XGB giữ nguyên trong báo cáo và vẫn tính là **TRƯỢT như đã chạy**.
* Chạy lại Wave 0 với code đã sửa dưới tên `GRAFT_XGB_FIX`, **cùng tiêu chí** của hướng 4. Nếu đạt, chạy xác nhận
  trên 20 dataset × seed 0–2 với cùng tiêu chí xác nhận của hướng 4 (chỉ một mô hình nền nên Holm không áp dụng).
  Mọi kết luận về GRAFT_XGB_FIX ghi rõ là "sau khi sửa lỗi phát hiện từ kết quả", và xếp hạng tối đa là Promising.

## Sửa đổi 2026-12-16 05:40 UTC: quy tắc đánh giá mới của Long (ghi trước mọi kết quả chạy sau thời điểm này)

Long yêu cầu: chỉ đánh Failed khi một hướng cho kết quả thật sự tiêu cực; rà code kỹ trước khi kết luận; với kết quả âm
nhẹ thì thử thêm biến thể hoặc cách thiết lập khác. Áp dụng như sau. Kết quả cũ và nhãn theo ngưỡng cũ vẫn giữ trong
báo cáo để người đọc thấy cả hai.

**Wave 0 (nới lỏng): đi tiếp sang xác nhận** nếu rel trung bình so với mốc ≤ 0 và không dataset nào tệ hơn mốc quá
+5%. (Mốc: GRAFT cho hướng 2, 3, 5; mô hình nền cho hướng 4.) Hướng 1 (mục tiêu là tốc độ): đi tiếp nếu rel trung bình
so với GRAFT ≤ +0.5%, không dataset nào tệ hơn +5% và thời gian ≤ ½ thời gian của GRAFT.

**Ba mức cho một hướng chưa qua Wave 0 nới lỏng:**
* *Âm nhẹ / trung tính* (rel trung bình trong (0, +1%] hoặc thắng/thua lẫn lộn): rà code, thử ít nhất một biến thể
  có lý do rõ, chạy lại Wave 0.
* *Âm rõ nhưng có nguyên nhân thiết lập nhận ra được* (ví dụ R2SL chỉ học mô hình nền trên 55% dữ liệu): sửa thiết
  lập đó thành một biến thể, chạy lại.
* *Failed*: sau khi rà code và thử biến thể hợp lý, bản tốt nhất vẫn tệ hơn mốc > +1% trung bình và thua nhiều bộ hơn
  thắng.

**Xác nhận (20 dataset × seed 0–2), dữ liệu chưa dùng để chọn biến thể:**
* Strong Success: tốt hơn mốc với Wilcoxon một phía p < 0.05 sau Holm (họ = mọi biến thể được xác nhận ở vòng này
  so với cùng mốc), rel trung bình < 0.
* Promising: rel trung bình < 0 và (p < 0.10 hoặc số bộ thắng > số bộ thua).
* Inconclusive: |rel trung bình| ≤ 0.5% và không đạt mức trên.
* Failed: rel trung bình > +1% và thua nhiều bộ hơn thắng.

**Chống "thử đến khi đúng":** biến thể chỉ được chọn trên 6 dataset Wave 0; mỗi biến thể chạy xác nhận một lần trên
20 dataset; báo cáo liệt kê mọi biến thể đã thử, kể cả biến thể không qua.

**Áp dụng ngay với kết quả đã có:** GRAFT_LOOGEO (−1.45%, tệ nhất +0.12%), GRAFT_BF (−1.16%, +0.19%), GRAFT_LGBM
(−4.42%, 0.00%) qua Wave 0 nới lỏng → chạy xác nhận. GRAFT_XGB_FIX: theo kết quả chạy lại. GRAFT_LAPLACE (+0.12%)
và GRAFT_FAST (+8.05%, thời gian 8.4× so với 16.2× của GRAFT) → biến thể. R2SL → biến thể học lại mô hình nền trên
toàn bộ tập train (ghi ở `docs/r2sl/` trên nhánh r2sl).

Biến thể dự kiến (lý do ở `docs/round10_results.md`):
* `GRAFT_FAST2`: phần dư chéo của chính cấu hình (không dùng cấu hình 0, vì đó là nguyên nhân hỏng eye_movements),
  3 fold thay vì 5, ML-II 500 dòng, Nyström khi nhân trơn.
* `GRAFT_LAPLACE2`: Wave 0 cho thấy mode Laplace gần như trùng một bước IRLS (cổng mở hay đóng giống GRAFT ở 20/21 job), nên
  đổi chỗ có thể tạo khác biệt: độ lớn prior. Nhân prior Kf với s ∈ {0.25, 0.5, 1, 2, 4}, chọn s bằng log-evidence
  Laplace (Rasmussen & Williams 2006, công thức 3.32) trên tập train, rồi cổng LOO như hướng 5.

### Bổ sung 16/12/2026 06:40 — hướng S (sau kết quả 0e), viết trước khi chạy

Kết quả 0e: baseline STACK_GP (ghép tuyến tính CatBoost ngoài mẫu với GP nhân rừng trên y, dự báo LOO) tốt hơn GRAFT
trên 17/20 bộ EXTRA (trung bình +5,23% sai số của GRAFT so với STACK_GP). Hệ số ghép của STACK_GP cho GP trọng số
lớn (trung vị 1,48), trong khi cổng γ của GRAFT bị chặn ở [0, 1]. Hai giả thuyết, hai biến thể:

- **GRAFT_G3**: GRAFT với cổng LOO cho phép γ ∈ [0, 3] (cùng rủi ro LOO, chỉ nới khoảng). Kiểm tra giả thuyết "chặn
  γ ≤ 1 là nguyên nhân". Với γ ≤ 1 dự báo trùng GRAFT.
- **STACK_GP3**: ghép bốn số hạng: hằng số, CatBoost ngoài mẫu, GP trên y (LOO) và hiệu chỉnh GP trên phần dư của
  GRAFT (LOO, chưa nhân γ); hệ số bằng bình phương tối thiểu (hồi quy) hoặc hợp lý logistic (phân loại).

Wave 0: 14 bộ phát triển × seed 0–2, so với tham chiếu (GRAFT_G3 so với GRAFT; STACK_GP3 so với STACK_GP; STACK_GP so
với GRAFT và CatBoost để mô tả). Cổng nới (luật 05:40): qua sang xác nhận nếu trung bình ≤ 0 và tệ nhất ≤ +5%.
Xác nhận chính: các bộ Hugging Face chưa chạm tới khi Long gửi, so với CatBoost, Holm trên các biến thể còn lại, bậc như
luật 05:40. 20 bộ EXTRA đã được xem cho STACK_GP nên chỉ dùng làm phụ cho các biến thể mới và ghi rõ như vậy.
