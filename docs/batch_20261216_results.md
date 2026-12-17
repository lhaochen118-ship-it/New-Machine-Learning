# Lượt chạy 16/12/2026 (từ `ref-extra21-1` trở đi, cộng `ref-r11-3`, `ref-r11-4`)

Chạy bằng `benchmark/kaggle_batch.py` trên Kaggle (kernel CPU 4 lõi, mỗi tài khoản tối đa 5 phiên song song) và máy
4 lõi của khung chat. Mỗi kernel lấy repo ở một commit cố định, cài đúng phiên bản thư viện của các kết quả cũ
(Python 3.13.18, numpy 2.5.3, scikit-learn 1.10.0, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10) và chạy trước một
job canary (HistGB trên electricity và pol, seed 0). **Mọi canary trùng từng bit với `reference/dev14.jsonl`.**
Kết quả gộp vào file của từng chunk bằng `python -m benchmark.kaggle_batch merge`, bỏ bản ghi trùng.
Không có job nào ở trạng thái lỗi.

## Phần đã xong

| Chunk | Job | Nơi chạy |
|---|---|---|
| `ref-extra21-1..3` | 945/945 | Kaggle |
| `ref-dev14` | 140/140 | máy khung chat |
| `ref-mc6` | 216/216 | Kaggle |
| `ref-r11-3`, `ref-r11-4` | 330/330, 264/264 | Kaggle (máy cũ bàn giao lúc 10:16) |
| `r11-main-1..4` | 228/228 | Kaggle |
| `r10-fast2`, `r10-laplace2` | 18/18, 21/21 | Kaggle, máy khung chat |
| `r10-confirm-lgbm/loogeo/bf/xgbfix` | 60/60 mỗi chunk | Kaggle |
| `r10-rs100` | 100/100 | Kaggle |
| `r10-gpboost` | 3/6 | dừng ở giới hạn 4 giờ của kế hoạch (cpu_act, elevators, wine_quality) |
| `r10-ablation` | 180/180 | Kaggle (8,1 giờ) |

`ref-r11-1` (330/330) và `ref-r11-2` (330/330): máy cũ chạy 105 và 30 job, phần còn lại chạy trên Kaggle ngày 17/12
(6 kernel, 0,1–0,4 giờ mỗi kernel). Không có bản ghi trùng giữa các file của vòng 11.

## Vòng 11 (`docs/round11_plan.md`; đầy đủ: `benchmark/results/round11/round11_eval_output.txt`)

So với CatBoost trên 38 bộ mới, chỉ số 1−AUC / 1−R², seed 0–2, Holm trên 3 phép so:

| | W/T/L | rel trung bình | trung vị | Holm p | Mức |
|---|---|---|---|---|---|
| GRAFT_C64 | 22/7/9 | −0,65% | −0,04% | 0,033 | **Strong Success** |
| STACK_GP_C64 | 25/0/13 | −5,07% | −0,39% | 0,40 | Promising |
| STACK_GP_C64 so với GRAFT_C64 | 22/0/16 | −4,34% | −0,29% | 0,41 | Promising |

- STACK_GP_C64 dao động rất mạnh: −95% (video_game_fps), −73% (visualizing_soil), nhưng +25% (video_transcoding),
  +18% (sat11). GRAFT_C64 ổn định hơn: tệ nhất +6,7% (santander_customer_satisfaction).
- Cả hai chậm hơn CatBoost khoảng 100 lần (trung vị thời gian).
- So với từng baseline (đủ 38 bộ, mô tả): GRAFT_C64 thắng LightGBM 28/38 (−5,70%), XGBoost 27/38 (−6,56%),
  RandomForest 25/38, ExtraTrees 27/38; STACK_GP_C64 thắng LightGBM 30/38 (−8,57%), XGBoost 24/38 (−8,59%).
- So với baseline tốt nhất của từng bộ: STACK_GP_C64 thắng 14/38 (trung bình +3,37%), GRAFT_C64 thắng 13/38
  (+16,56%, kéo lên bởi visualizing_soil +413% so với ExtraTrees, nơi 1−R² của ExtraTrees rất nhỏ; musk +74% so với
  SVM; SGEMM +46%, rossmann +40% so với ExtraTrees).

## Vòng 10 (`docs/round10_plan.md`; đầy đủ: `benchmark/results/round10/round10_eval_output.txt`)

**Wave 0 nới lỏng (biến thể mới):**
- GRAFT_LAPLACE2 so với GRAFT: −0,27% trung bình (3/3/1) nhưng eye_movements +5,27% > +5% ⇒ **không qua**. Theo luật
  05:40 đây là mức "âm nhẹ": cần rà code và một biến thể nữa trước khi đánh Failed.
- GRAFT_FAST2 so với GRAFT: +7,10% (3/0/3), eye_movements +41,6%, thời gian 22,2× CatBoost (GRAFT 16,2×) ⇒ **không qua**,
  và không đạt mục tiêu tốc độ.

**Xác nhận (20 bộ EXTRA × seed 0–2, Holm):**

| Biến thể | Mốc | W/T/L | rel trung bình | Holm p | Mức |
|---|---|---|---|---|---|
| GRAFT_XGB_FIX | XGBoost | 15/2/3 | −0,93% | 0,013 | **Strong Success** |
| GRAFT_BF | GRAFT | 8/5/7 | −0,02% | 0,90 | Promising (thắng > thua, chênh rất nhỏ) |
| GRAFT_LOOGEO | GRAFT | 7/5/8 | +0,26% | 0,90 | Inconclusive |
| GRAFT_LGBM | LightGBM | 9/4/7 | +0,34% | 0,90 | Inconclusive |

**Hướng 0:**
- 0a: CatBoost tìm ngẫu nhiên 100 cấu hình tốt hơn CatBoost 8 cấu hình −0,89% (14/0/6, p = 0,027). GRAFT so với
  CatBoost_RS100: −0,22%, 10/0/10 ⇒ tiêu chí 0a **không đạt**: lợi thế của GRAFT so với CatBoost trên 20 bộ EXTRA
  không còn rõ khi CatBoost được tinh chỉnh kỹ hơn (thời gian tinh chỉnh RS100 = 59× CatBoost, GRAFT = 19×).
- 0d (nhân rừng của GRAFT so với nhân RBF / Laplace ARD, 20 bộ × seed 0–2): GRAFT so với GRAFT_RBF −0,70% (8/3/9),
  so với GRAFT_LAPARD −0,25% (7/3/10); Holm p = 1,0 cho cả hai ⇒ **không đạt**: chưa có bằng chứng nhân rừng tốt hơn
  nhân thông thường.
- 0e: STACK_GP tốt hơn GRAFT trên 17/20 bộ (GRAFT +5,23% trung bình), khớp kết quả một phần trước đó.
- 0c (mô tả, 3/6 bộ trong 4 giờ): GPBoost tệ hơn GRAFT +87% trung bình (cpu_act +207%, elevators +59%,
  wine_quality −4%).

## Việc tiếp theo

1. Xác nhận GRAFT_G3 (đã qua Wave 0 của hướng S) chưa có chunk trong `benchmark/jobs.py`.
2. GRAFT_LAPLACE2: rà code, thêm một biến thể (luật 05:40), Wave 0 lại.

## Bổ sung 17/12/2026: so ngang ngân sách vòng 11 (`r11-rs100-1..4`, 114/114, Kaggle, canary trùng từng bit)

Tiêu chí ghi trước khi đọc kết quả (`docs/round10_11_reassessment.md`). GRAFT_C64 so với CatBoost_RS100: 18/0/20,
+0,62%, Holm p = 0,98; STACK_GP_C64 so với CatBoost_RS100: 19/0/19, −4,32% (trung vị +0,11%), Holm p = 0,98.
Không phép so nào đạt. 4 job máy cũ đã chạy được Kaggle chạy lại và cho kết quả trùng hệt (bản trùng không gộp).
