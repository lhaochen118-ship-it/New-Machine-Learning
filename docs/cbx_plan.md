# Vòng 5: CBX (tách lợi thế của CatBoost) và BLD (trộn CatBoost + MLP), kế hoạch đặt trước

*2026-12-14. Viết và đẩy lên repo **trước khi chạy**. Long đồng ý chạy cả hai.*

## Sự thật đã kiểm tra trước khi viết kế hoạch

`get_all_params()` của CatBoost 1.2.10, với đúng cách gọi của benchmark (`benchmark/baselines.py`),
trên dữ liệu benchmark cho thấy cấu hình **thực tế** đang chạy là:

| thành phần | giá trị thực tế |
|---|---|
| boosting_type | **Plain** (không phải Ordered, dù mô tả trong benchmark ghi "ordered boosting") |
| random_strength | 1 |
| bootstrap_type | MVS, subsample 0.8 |
| border_count / feature_border_type | 254 / GreedyLogSum |
| score_function | **Cosine** (không phải L2 gain như XGBoost, LightGBM và engine tự viết) |
| leaf_estimation | Newton, 1 bước (hồi quy RMSE) / 10 bước (phân loại Logloss) |

Vậy giả thuyết "lợi thế đến từ ordered boosting" của PST đã sai ngay từ đầu: benchmark không dùng nó.

## CBX: thiết kế

Mỗi biến thể là CatBoost của benchmark (cùng lưới 8 cấu hình, cùng tách 15% để dừng sớm, cùng chọn
trên validation, 1 luồng), chỉ đổi một thiết lập (`experiments/cbx_variants.py`). Tune lại đầy đủ cho
mỗi biến thể, để không thiên vị cấu hình đã chọn cho bản gốc. 14 bộ × 5 seed × 8 cấu hình.

| biến thể | thay đổi |
|---|---|
| A0 | không đổi (tham chiếu) |
| A1 | boosting_type = Ordered (**bật** thứ không có trong bản gốc) |
| A2 | random_strength = 0 |
| A3 | bootstrap_type = No |
| A4 | border_count = 64 |
| A5 | feature_border_type = Median |
| A6 | score_function = L2 |
| A7 | leaf_estimation_iterations = 1 (chỉ đổi phân loại, nên chỉ chạy 7 bộ phân loại) |
| A8 | tắt tất cả A2–A7 cùng lúc: booster cây đối xứng Newton "trơn", gần engine tự viết |

**Đại lượng.** Sai số e = 1 − accuracy (phân loại) hoặc 1 − R² (hồi quy), như `benchmark.evaluate`.
Với mỗi bộ d: r_d = trung bình theo seed của e_biến thể / e_A0 − 1. So với A0 **của cùng lần chạy**.

**Cổng (cố định trước).**

- **G0 (tái lập).** A0 phải khớp kết quả CatBoost đã lưu trong `benchmark/results/baselines_v1.0.jsonl`
  (lệch tuyệt đối lớn nhất của chỉ số chính ≤ 1e-9; nếu không khớp, báo con số và vẫn dùng A0 của
  lần chạy này làm tham chiếu).
- **G1 (thành phần đáng kể).** Với A2–A7: thành phần "đáng kể" nếu trung bình r_d ≥ +1% **và**
  Wilcoxon một phía (biến thể kém hơn) có p sau hiệu chỉnh Holm cho 6 phép so < 0.05.
- **G2 (Ordered).** A1 "giúp" nếu trung bình r_d ≤ −1% và Wilcoxon hai phía p < 0.05. Chỉ mô tả,
  không nằm trong họ Holm.
- **G3 (tổng hợp).** A8 "giải thích một khoảng cách thật" nếu trung bình r_d ≥ +2% và Wilcoxon một
  phía p < 0.05. Báo thêm r_d trên 6 bộ PST (MagicTelescope, cpu_act, elevators, eye_movements, pol,
  wine_quality) để so với khoảng 1–12% của engine PST, nhưng không dùng làm cổng vì PST đo bằng log
  loss / RMSE theo giao thức khác.
- Báo thêm log loss (phân loại) và RMSE (hồi quy) như chỉ số phụ; quyết định chỉ theo chỉ số chính.

**Giới hạn biết trước.** Lưới 8 cấu hình được thiết kế cho CatBoost gốc; một biến thể có thể cần lưới
khác. Đây là thiết kế một nhân tố mỗi lần, nên tương tác giữa các thành phần chỉ thấy qua A8.

## BLD: trộn CatBoost + MLP (baseline dự phòng)

`benchmark/plugins/bld_plugin.py`, chạy qua `python -m benchmark.evaluate`, kết quả lưu cùng các
thuật toán mới khác. Trong `fit` chỉ dùng hàng train: giữ lại 15%, huấn luyện CatBoost và MLP của
benchmark trên 85%, chọn trọng số a ∈ {0, 0.05, …, 1} trên 15% (log loss cho phân loại, MSE cho hồi
quy), rồi huấn luyện lại cả hai trên toàn bộ train. 8 cấu hình = 4 cấu hình CatBoost × 2 cấu hình MLP,
đều lấy từ lưới benchmark.

**Cổng.** BLD là "baseline mạnh đáng giữ" nếu tốt hơn CatBoost trên ≥ 9/14 bộ và Wilcoxon một phía
p < 0.05. Nếu không, vẫn lưu kết quả làm baseline dự phòng. Kỳ vọng nói trước: lợi ích tập trung ở
elevators và MagicTelescope (nơi MLP thắng CatBoost), gần 0 ở chỗ khác.

## Tái lập

```
BENCH_DATA=<thư mục chứa clf_num/ reg_num/> python -m benchmark.run --algos experiments.cbx_variants:A2 \
    --out results/round5_cbx/A2.jsonl          # lặp cho A0..A8 (A7: --datasets là 7 bộ phân loại)
python experiments/cbx_stats.py results/round5_cbx
BENCH_DATA=... python -m benchmark.evaluate --algo benchmark.plugins.bld_plugin:BLD
```

## Phụ lục 1 (viết sau khi thấy kết quả A0–A8, trước khi chạy các biến thể B)

Kết quả đơn nhân tố: không thành phần nào qua G1 sau Holm, nhưng A8 (tắt tất cả) kém hơn 14/14 bộ,
trung bình +4.3%, p = 0.0001. Vậy khoảng cách nằm ở **tổ hợp**: các thành phần thay thế được cho
nhau một phần, nên tắt riêng từng cái không thấy. Bước tiếp theo là đảo chiều: từ A8, **bật lại một**
thành phần mỗi lần.

| biến thể | = A8 nhưng bật lại |
|---|---|
| B2 | random_strength = 1 |
| B3 | bootstrap MVS |
| B4 | border_count 254 |
| B5 | GreedyLogSum |
| B6 | score_function Cosine |
| B7 | leaf_estimation_iterations mặc định (chỉ đổi phân loại; chạy 7 bộ phân loại) |

**Cổng (cố định trước khi chạy B).** Gọi g_d = r_d(A8) là khoảng cách của A8 so với A0. Thành phần k
"phục hồi đáng kể" nếu trung bình theo bộ của r_d(Bk) ≤ ½ · trung bình g_d (tức lấy lại ít nhất một
nửa khoảng cách) **và** Wilcoxon một phía Bk tốt hơn A8 có p Holm (6 phép so) < 0.05. Đây là phân
tích bổ sung, có nhãn rõ là được thêm sau khi thấy kết quả đơn nhân tố.
