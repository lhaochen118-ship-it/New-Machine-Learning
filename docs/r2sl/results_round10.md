# R2SL v1.0 — kết quả thực thi gói R2SL_Research_Execution_V1 (vòng 10)

Ngày 16/12/2026. Nhánh `r2sl`, tách từ GRAFT `6a7805b` (mã và kết quả GRAFT gốc không bị sửa). Đặc tả, mã tham
chiếu, sổ test và cấu hình của gói nằm nguyên văn trong `docs/r2sl/spec_v1.0/` (SHA-256 khớp 11/11 tệp).

## Kết luận

**FAILED ở Wave 1.** Cơ chế chọn không gian con hoạt động đúng như lý thuyết trên dữ liệu tổng hợp (Wave 0 đạt toàn
bộ cổng), nhưng trên 19 bộ hồi quy thật R2SL-E tệ hơn CatBoost huấn luyện trên toàn bộ tập train trung bình
**+14,7%** MSE (trung vị +6,7%, thắng 2/19, CI 95% [+7,2%; +23,9%]). Wave 2 và Wave 3 không chạy, đúng quy tắc
của đặc tả. Chế độ chứng nhận (R2SL-S) không chấp nhận hiệu chỉnh nào trong toàn bộ vòng này.

## Đã làm

- Gói `r2sl/` (config, splits, backbone, features, moments, screening, operators, certify, diagnostics, model):
  dự đoán, điểm và lựa chọn trùng **tuyệt đối** với mã tham chiếu trên mọi chế độ và biến thể
  (`tests/test_r2sl.py`, 39 test đạt).
- `experiments/r2sl/wave0.py`: 32 test của sổ Wave 0, mỗi test chạy trong tiến trình riêng, ghi một dòng JSON
  (trạng thái, giá trị quan sát, ngưỡng, seed, thời gian, RSS đỉnh, git SHA, hash cấu hình).
- `experiments/r2sl/wave1.py`, `wave1_eval.py`: chạy và chấm Wave 1; `benchmark/plugins/r2sl_plugin.py`: plugin
  cho chế độ tinh chỉnh 8 cấu hình.
- `docs/r2sl/theorem_registry.md`: trạng thái T01–T16 và chứng minh T01–T07.

## Wave 0 (dữ liệu tổng hợp, backbone oracle b = 2x0 + x1)

27 test PASS, 5 test SKIPPED (U12, S06, S08, S11, L02 thuộc các nhánh mở rộng HG/SG/ORL chưa làm), 0 FAIL.
Cổng cơ chế **ĐẠT**:

| Điều kiện | Kết quả |
|:--|:--|
| S02–S05: trung vị tỉ lệ năng lượng oracle của nhóm được chọn ≥ 0,8 | 1,0 / 1,0 / 1,0 / 1,0 |
| S02–S05: trung vị lợi ích MSE thô của R2SL-E trên tập test > 0 | 0,211 / 0,084 / 0,132 / 0,156 |
| S01: chấp nhận sai dưới giả thuyết rỗng (200 lần) | 0/200, CI 95% [0; 1,8%] |
| S09 (n = 800, d = 100): điểm lặp A/B so với điểm đơn NS | MSE của điểm 1,2e-5 so với 2,8e-4; lỗi xếp hạng 0,21 so với 0,30 |
| L01: n = 100 000, d = 20 | RSS đỉnh 445 MB, bộ nhớ tăng tuyến tính (số mũ 1,00), không có ma trận n×n |

Phát hiện quan trọng: **R2SL-S không bao giờ chấp nhận**, kể cả khi tín hiệu mạnh (S02–S05, S07, S12 đều 0%).
Nguyên nhân là số hạng tất định 14L·log(2M/δ)/(3(n_C−1)) của bán kính Bernstein: với L = 16 trên thang mục tiêu
đã chuẩn hoá, M = 12, n_C = 800 thì riêng số hạng này đã ≈ 0,58, lớn hơn mức giảm rủi ro tối đa có thể của mọi kịch
bản trong sổ test (ví dụ S12 với a = 1 chỉ ≈ 0,16). Đây là hệ quả số học của hằng số đã khoá, không phải lỗi cài
đặt; đặc tả cấm hạ ngưỡng sau khi thấy kết quả.

## Wave 1 (19 bộ hồi quy × 5 seed, CatBoost cấu hình 0)

Đặc tả cho phép chạy hồi quy trước; R2SL v1.0 chỉ là mô hình hồi quy nên 16 bộ phân loại không chạy.

| So sánh (âm = R2SL tốt hơn) | TB | Trung vị | W/T/L | p một phía |
|:--|--:|--:|:--|--:|
| R2SL-E vs CB-FULL | +14,71% | +6,73% | 2/0/17 | 0,999 |
| R2SL-S vs CB-FULL | +16,81% | +7,02% | 0/0/19 | 1 |
| R2SL-E vs CB-B0 (cùng nền, 55% dữ liệu) | −1,58% | −0,59% | 19/0/0 | 1,9e-6 |
| R2SL-E vs NS | −0,10% | 0,00% | 7/4/8 | 0,38 |
| R2SL-E vs RAND | −0,55% | −0,12% | 14/0/5 | 0,010 |
| R2SL-E vs FIXED_LINEAR | −0,84% | −0,44% | 16/0/3 | 0,0004 |
| R2SL-E vs FIXED_RFF | −0,05% | 0,00% | 10/2/7 | 0,34 |
| R2SL-E vs GRAFT đã lưu (1−R²) | +19,53% | +10,75% | 0/0/19 | 1 |

Cổng Wave 1: không đạt 5/6 điều kiện (chỉ đạt điều kiện thời gian: 0,78× CB-FULL). Độ phủ chứng nhận của S là 0%
(bán kính nhỏ nhất trung vị 0,46 trên thang chuẩn hoá).

## Chẩn đoán

1. **Mất dữ liệu lấn át phần hiệu chỉnh.** Nền CatBoost chỉ được học trên B0 = 55% tập train, nên CB-B0 đã tệ hơn
   CB-FULL +16,8%. Hiệu chỉnh R2SL-E lấy lại được 1,6%, khoảng một phần mười khoảng hụt. Đây là chi phí cấu trúc của
   thiết kế tách 4 phần, không phụ thuộc vào chất lượng bộ chọn.
2. **Bộ chọn có tác dụng nhưng nhỏ.** E thắng B0 ở cả 19/19 bộ, thắng chọn ngẫu nhiên và nhóm tuyến tính cố định có
   ý nghĩa, nhưng không hơn NS hay nhóm RFF cố định: trên dữ liệu thật nhóm RFF gần như luôn đứng đầu (49/95 lần
   được chọn), nên phần "chọn" ít khi làm thay đổi kết quả.
3. **Chứng nhận không có lực.** Với n_C ≈ 1 000, mức giảm rủi ro chuẩn hoá phải vượt ≈ 0,46 mới được chứng nhận,
   trong khi phần phương sai còn lại của nền thường nhỏ hơn thế nhiều.

## Hướng cho một phiên bản mới (chỉ trên tập phát triển; cần Long đồng ý)

- Tái khớp nền trên toàn bộ train sau khi đã đóng băng lựa chọn (mất khẳng định chứng nhận, nhưng xoá chi phí dữ
  liệu); hoặc dùng cross-fitting K-phần như GRAFT để mọi dòng đều góp vào nền.
- Đặt L theo thang phần dư đo trên B0 (ví dụ bội số của phương sai phần dư) thay vì 16 trên thang mục tiêu.
- Gộp phần hiệu chỉnh của R2SL vào GRAFT như một bộ lọc chọn nhân, thay vì một mô hình riêng.

## Tệp kết quả

- `results/r2sl/wave0/`: `test_results.jsonl`, `wave_summary.md`, `run_manifest.json`.
- `results/r2sl/wave1/`: `benchmark_runs.jsonl` (855 dòng), `benchmark_summary.csv`, `statistics.csv`,
  `wave1_stats.json`, `wave_summary.md`, `run_manifest.json`.

Ghi chú tái lập: S02–S05 được chạy lại sau khi tăng tốc hàm năng lượng oracle (tính U một lần mỗi khối; cùng phép
toán); bản tóm tắt dùng dòng mới nhất của mỗi test, mọi dòng cũ vẫn giữ trong `test_results.jsonl`.

Ghi chú SHA: các dòng kết quả ghi `git_sha = 6a7805b` vì mã R2SL chạy từ cây làm việc trước khi được commit; mã
đúng với kết quả là commit `eeeb5c0` trên nhánh `r2sl` (không có thay đổi mã sau các lần chạy).
