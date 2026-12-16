# Vòng 11: xác nhận trên bộ dữ liệu mới của Long (viết 16/12/2026, trước khi chạy)

## Bối cảnh

Long đã tải lên `tabular_data/` (nhánh main) 55 bộ dữ liệu "core" sau khi lọc (xem `tabular_data/AUDIT.md`), và đặt
quy tắc: với mỗi thuật toán, chọn benchmark trong các bộ đã có; chỉ khi chưa đủ tổng quát hoặc thuật toán thua nhẹ mới
tìm thêm bộ uy tín, phù hợp, rồi báo Long tải một lượt.

Vòng 10 cho thấy baseline STACK_GP (ghép tuyến tính CatBoost ngoài mẫu với GP nhân rừng trên y) tốt hơn CatBoost trên
30/34 bộ cũ và tốt hơn GRAFT. Các bộ cũ đều đã được xem, nên vòng này là phép xác nhận trên dữ liệu chưa chạm tới.

## Bộ dữ liệu (38 bộ, chọn trước khi chạy)

Mọi bộ core có bài toán phân loại nhị phân hoặc hồi quy, trừ những bộ trùng với dữ liệu đã dùng:

- BeyondArena, 30 bộ: kick, hotel_booking_demand, california_house_prices_2020, sberbank_housing_market_forecasting,
  acquire_valued_shoppers_challenge (theo thời gian); musk, video_game_fps_prediction,
  video_transcoding_time_prediction, 5g_energy_consumption, sat11_hand_algo_runtime (theo nhóm); hiva_agnostic,
  santander_transaction_value (nhiều chiều); kdd_cup_09_appetency, aps_failure, polish_companies_bankruptcy,
  taiwanese_bankruptcy_prediction, give_me_some_credit, santander_customer_satisfaction (mất cân bằng, thiếu dữ
  liệu); airfoil_self_noise, concrete_compressive_strength, qsar_aquatic_toxicity, heart_disease_cleveland, credit_g,
  forest_fires (nhỏ); home_credit_default_risk, porto_seguro, ieee_fraud_detection, rossmann_store_sales,
  santander_customer_transaction_prediction, homesite_quote_conversion (lớn, lấy mẫu theo giới hạn).
- Grinsztajn có biến phân loại, 8 bộ chưa dùng: albert, road-safety, Airlines_DepDelay_1M, Allstate_Claims_Severity,
  SGEMM_GPU_kernel_performance, particulate-matter-ukair-2017, topo_2_1, visualizing_soil.
- Không dùng: 5 bộ nhiều lớp và covertype (GRAFT và STACK_GP chỉ làm nhị phân và hồi quy); 11 bộ Grinsztajn
  categorical là bản khác của bộ đã dùng (covertype, default-of-credit-card-clients, electricity, eye_movements,
  Bike_Sharing_Demand, Brazilian_houses, abalone, diamonds, house_sales, medical_charges, nyc-taxi-green-dec-2016).

## Giao thức (`benchmark/beyond.py`)

- Seed 0–2 = split chính thức của BeyondArena (repeat = seed, fold 0; porto_seguro chỉ có 1 repeat nên dùng fold = seed, sửa sau khi job lỗi, trước khi có kết quả của bộ này): đúng cách chia theo thời gian và theo nhóm mà
  nhóm tác giả định nghĩa. Bộ Grinsztajn dùng cách chia ngẫu nhiên v1.0.
- Validation = 20% tập train của split (các dòng mới nhất khi có time_on, nguyên nhóm khi có group_on, phân tầng khi
  còn lại). Giới hạn train 5000 (giữ các dòng mới nhất với dữ liệu thời gian), validation 2500, test 5000.
- Tiền xử lý như nhau cho mọi mô hình, không dùng nhãn: bỏ cột nhóm, ngày thành số ngày, biến phân loại thành mã số
  theo tần suất, giá trị thiếu thành trung vị cộng cột chỉ báo (tối đa 50), bỏ cột hằng.
- Chỉ số chính: phân loại 1 − ROC-AUC (chỉ số chính thức của BeyondArena cho các bộ nhị phân; nhiều bộ mất cân bằng
  nên accuracy không phân biệt được mô hình), chọn cấu hình theo AUC trên validation; hồi quy 1 − R². Mỗi thuật toán
  8 cấu hình như trước. Accuracy, log-loss, RMSE vẫn được ghi.

## Thuật toán

CatBoost, LightGBM, XGBoost, RandomForest, ExtraTrees (5 baseline đã tinh chỉnh), GRAFT, STACK_GP.

## Kiểm định và bậc đánh giá (khoá trước khi chạy)

Sai số tương đối theo từng bộ (trung bình 3 seed), Wilcoxon một phía, Holm trên 3 phép so sánh chính:
STACK_GP so với CatBoost, GRAFT so với CatBoost, STACK_GP so với GRAFT. Bậc như luật đã nới của vòng 10:

- Thành công mạnh: Holm p < 0,05 và trung bình < 0.
- Hứa hẹn: trung bình < 0 và (p < 0,10 hoặc thắng > thua).
- Không kết luận: |trung bình| ≤ 0,5%.
- Thất bại: trung bình > +1% và thua > thắng.
- Còn lại: hơi tiêu cực, thử thêm biến thể hoặc bộ dữ liệu.

Báo cáo thêm (mô tả, không kiểm định): kết quả theo nhóm (thời gian, theo nhóm, nhiều chiều, mất cân bằng, nhỏ, lớn,
Grinsztajn), so với baseline mạnh nhất của từng bộ, thời gian chạy. Job lỗi được ghi lại, không điền thay; một bộ chỉ
vào kiểm định khi đủ cả 3 seed cho cả hai mô hình được so.
