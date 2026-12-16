# Hướng dẫn chạy (bảng baseline, vòng 11, phần còn lại của vòng 10)

Tài liệu này đủ để một máy hoặc một khung chat khác chạy toàn bộ phần việc còn lại, từ một bản sao sạch của repo.
Mọi lệnh chạy từ thư mục gốc của repo, nhánh `graft`. Repo không chứa khoá hay mật khẩu nào.

## 1. Chuẩn bị

```bash
git clone https://github.com/lhaochen118-ship-it/New-Machine-Learning.git
cd New-Machine-Learning
git checkout graft
bash scripts/setup_data.sh        # tải dữ liệu, cài thư viện, kiểm SHA-256
export BENCH_DATA=$PWD/data/grinsztajn
python -m pytest -q tests         # 83 bài kiểm thử, khoảng 15 phút
```

`setup_data.sh` làm ba việc:

- Giải nén 35 bộ Grinsztajn dạng số (14 bộ phát triển và 21 bộ bổ sung) từ `datasets/grinsztajn_num/` của repo này
  (chuyển từ repo QuantizeMath ngày 16/12/2026), kiểm SHA-256, vào `data/grinsztajn/`.
- Lấy `tabular_data/` từ nhánh `main` qua `git worktree` vào `../nml-main`. Thư mục này chứa các bộ BeyondArena và
  Grinsztajn dạng phân loại.
- Cài `requirements.txt` và kiểm SHA-256.

Thư mục `data/` không đưa lên git. Bộ nạp `benchmark/beyond.py` tìm `tabular_data/` ở `./tabular_data`, rồi
`../nml-main/tabular_data`; muốn đặt chỗ khác thì dùng biến `BEYOND_DATA`. Bản đệm `.npz` nằm ở
`data/beyond_cache/`, hoặc ở chỗ `BEYOND_CACHE` chỉ tới. Lần đầu nạp các bộ lớn mất vài phút.

## 2. Các phần việc (chunk)

```bash
python -m benchmark.jobs list            # mọi chunk theo thứ tự ưu tiên, số job đã xong / tổng
python -m benchmark.jobs run ref-mc6 --jobs 4
python -m benchmark.jobs run-all --jobs 4   # chạy lần lượt mọi chunk chưa xong
```

Một chunk là một lệnh `python -m benchmark.run` đã cố định thuật toán, bộ dữ liệu, seed và biến môi trường.
Mỗi chunk ghi vào một file riêng. Chạy lại một chunk thì nó tiếp tục từ chỗ dừng. Nó bỏ qua mọi job đã chạy
xong ở bất kỳ file kết quả nào của cùng nhóm, kể cả file do máy khác đẩy lên.

| Thứ tự | Chunk | Nội dung | File kết quả |
|---|---|---|---|
| 1 | `ref-r11-1` … `ref-r11-4` | Bảng baseline: 11 thuật toán (trừ CatBoost) trên 38 bộ mới, seed 0–2 | `benchmark/results/round11/ref-r11-*.jsonl` |
| 2 | `ref-extra21-1` … `3` | Bảng baseline: 9 thuật toán trên 21 bộ bổ sung, seed 0–4 | `benchmark/results/reference/extra21-*.jsonl` |
| 3 | `ref-dev14` | HistGB và Dummy trên 14 bộ cũ, seed 0–4 | `benchmark/results/reference/dev14.jsonl` |
| 4 | `ref-mc6` | 12 thuật toán trên 6 bộ nhiều lớp, seed 0–2 | `benchmark/results/reference/multiclass6.jsonl` |
| 5 | `r11-main-1` … `4` | Vòng 11: STACK_GP_C64 và GRAFT_C64 trên 38 bộ mới | `benchmark/results/round11/main-*.jsonl` |
| 6 | `r10-*` | Phần còn lại của vòng 10: Wave 0 FAST2 và LAPLACE2; xác nhận LGBM, LOOGEO, BF, XGB_FIX; hướng 0d, 0c, 0a | `benchmark/results/round10/*.jsonl` |

Long chọn chạy bảng baseline trước vòng 11.

`ref-r11-catboost` đã xong và chỉ được liệt kê để đầy đủ. `list` đếm theo mọi file đã có, nên một chunk có thể
hiện đã xong một phần nhờ kết quả do máy khác đẩy lên.

**R2SL refit trên 18 bộ hồi quy mới** nằm ở nhánh `r2sl`, không ở nhánh này:

```bash
git worktree add ../r2sl-wt r2sl && cd ../r2sl-wt
BENCH_DATA=<thư mục data/grinsztajn> python -m experiments.r2sl.wave1_refit \
  --datasets ba:california_house_prices_2020,ba:sberbank_housing_market_forecasting,ba:video_game_fps_prediction,ba:video_transcoding_time_prediction,ba:5g_energy_consumption,ba:sat11_hand_algo_runtime,ba:santander_transaction_value,ba:airfoil_self_noise,ba:concrete_compressive_strength,ba:qsar_aquatic_toxicity,ba:forest_fires,ba:rossmann_store_sales,gc:reg_cat/Airlines_DepDelay_1M,gc:reg_cat/Allstate_Claims_Severity,gc:reg_cat/SGEMM_GPU_kernel_performance,gc:reg_cat/particulate-matter-ukair-2017,gc:reg_cat/topo_2_1,gc:reg_cat/visualizing_soil \
  --seeds 0,1,2 --jobs 4 --out results/r2sl/refit/fresh.jsonl
python experiments/r2sl/refit_eval.py results/r2sl/refit/fresh.jsonl 3
```

## 3. Chia việc cho nhiều máy

Mỗi chunk chỉ chạy ở một nơi tại một thời điểm, vì hai nơi cùng ghi một file sẽ làm hỏng file.

**Trạng thái (16/12/2026, 15:00 UTC):** mọi chunk đã xong (kể cả `r10-ablation`, 19:00 UTC) trừ `ref-r11-1` (81/330), `ref-r11-2` (30/330) và
`r10-gpboost` (3/6, dừng ở giới hạn 4 giờ của kế hoạch). Kết quả và đánh giá: `docs/batch_20261216_results.md`.
Chạy `git pull`, rồi `python -m benchmark.jobs list` để xem phần đã xong.

**Chạy trên Kaggle:** `benchmark/kaggle_batch.py` sinh một kernel CPU cho mỗi phần việc (chunk, hoặc chunk × seed).
Kernel lấy repo công khai ở một commit cố định, cài đúng phiên bản thư viện, chạy job canary rồi chạy phần việc.
Mỗi tài khoản Kaggle chạy tối đa 5 phiên CPU cùng lúc. Chọn tài khoản bằng `KAGGLE_API_TOKEN`. Tên tài khoản và
token không được ghi vào repo.

```bash
python -m benchmark.kaggle_batch units
python -m benchmark.kaggle_batch build OUT <tài khoản> $(git rev-parse HEAD) r11-main-1-s0
KAGGLE_API_TOKEN=... kaggle kernels push -p OUT/nml-r11-main-1-s0
KAGGLE_API_TOKEN=... kaggle kernels output <tài khoản>/nml-r11-main-1-s0 -p DL/r11-main-1-s0   # sau khi kernel dừng
python -m benchmark.kaggle_batch merge DL/*
```

Thời gian đo được trên Kaggle (4 lõi): `ref-extra21-*` 0,5–0,9 giờ; `ref-mc6` 0,2 giờ mỗi seed; `ref-r11-3/4`
0,4–1,2 giờ mỗi seed; `r11-main-*` 1,3–2,8 giờ mỗi seed; `r10-confirm-*` 2,6–4 giờ; `r10-rs100` 3,5–4,5 giờ.

Cách chia gợi ý khi có nhiều máy:

- Máy A: `ref-r11-1`, `ref-r11-2`, rồi `r11-main-1`, `r11-main-2`.
- Máy B: `ref-r11-3`, `ref-r11-4`, rồi `r11-main-3`, `r11-main-4`.
- Máy C: `ref-extra21-1..3`, `ref-dev14`, `ref-mc6`, rồi các chunk `r10-*`.

Dùng `--jobs` bằng số lõi. Mỗi tiến trình con dùng khoảng 0,5–2 GB RAM. Đo được: một job STACK_GP_C64 trên bộ
435 cột dùng 1,5 GB. Máy 16 GB chạy `--jobs 4` an toàn. Nếu hệ điều hành dừng tiến trình vì hết RAM, chạy lại chunk
với `--jobs` nhỏ hơn; các job đã xong được giữ lại.

Thời gian chạy rất khác nhau giữa các job. RandomForest và ExtraTrees chậm nhất trên bộ nhiều cột: tới khoảng
10 phút một job khi d ≥ 400. STACK_GP_C64 và GRAFT_C64 mất khoảng 8–20 phút một job.

## 4. Sau khi chạy: đẩy kết quả và gộp

```bash
git add benchmark/results
git commit -m "Results: <tên chunk>"
git pull --rebase origin graft && git push origin graft
```

Mỗi chunk có file riêng, nên các lần đẩy từ nhiều máy không xung đột.

Gộp và xuất kết quả:

```bash
python -m benchmark.reference              # benchmark/results/reference/Baseline_Reference.xlsx
python experiments/round11_eval.py         # kiểm định vòng 11 (cần đủ r11-main-* và CatBoost)
python experiments/round10_eval.py         # các phần còn lại của vòng 10
```

File Excel có các trang sau:

- `README`: giao thức của từng nhóm (cách chia, seed, chỉ số chính, biến môi trường).
- `Summary`: thuật toán tốt nhất trên từng bộ, có liên kết sang trang của bộ.
- Mỗi bộ dữ liệu một trang: điểm từng seed, trung bình, độ lệch chuẩn, thứ hạng, các chỉ số phụ, thời gian train,
  cấu hình được chọn.
- `Raw_Runs`: mọi lượt chạy.

`benchmark/results/reference/reference_summary.json` chứa cùng nội dung dạng máy đọc được.

## 5. So một thuật toán mới với bảng

1. Viết plug-in theo `benchmark/plugins/template.py`, với đúng 8 cấu hình.
2. Chạy trên nhóm muốn so, với đúng giao thức của nhóm đó:

   | Nhóm | Bộ | Seed | Biến môi trường |
   |---|---|---|---|
   | DEV14 | `python -c "from benchmark import protocol as P; print(','.join(P.DATASETS))"` | 0–4 | (không) |
   | EXTRA21 | `python -c "from benchmark import protocol as P; print(','.join(P.EXTRA))"` | 0–4 | (không) |
   | R11 | `benchmark/results/round11/datasets.txt` | 0–2 | `BENCH_CLF_MAIN=roc_auc` |
   | MC6 | `benchmark/reference.py`, biến `MC6` | 0–2 | `BENCH_MULTICLASS=1 BENCH_CLF_MAIN=accuracy` |

   ```bash
   BENCH_CLF_MAIN=roc_auc python -m benchmark.run --algos my_module:MY_ALGO \
     --datasets $(paste -sd, benchmark/results/round11/datasets.txt) --seeds 0,1,2 --jobs 4 --out my_algo_r11.jsonl
   ```
3. Xếp hạng với bảng:

   ```bash
   python -m benchmark.reference compare my_algo_r11.jsonl MY_ALGO
   ```

   Lệnh này in thứ hạng của thuật toán mới trên từng bộ, sai số tương đối so với baseline tốt nhất và với
   CatBoost (âm là tốt hơn), cùng số thắng và thua.

## 6. Những điều cần biết

- Chỉ số chính: R² cho hồi quy. Phân loại dùng accuracy (DEV14, EXTRA21, MC6) hoặc ROC-AUC (R11). Chọn cấu hình
  theo chỉ số chính trên validation và chấm một lần trên test.
- Kết quả của nhóm v1.0 (DEV14, EXTRA21) chỉ so được với nhau khi `BENCH_VERSION` để mặc định (1.0).
- Bộ nhiều lớp chỉ dùng cho baseline. GRAFT và STACK_GP chỉ hỗ trợ phân loại nhị phân và hồi quy.
- Kế hoạch và luật đánh giá được khoá trước khi chạy: `docs/round10_plan.md`, `docs/round11_plan.md`.
