# Đánh giá độ tin cậy của các dataset (2026-12-16)

## Cách đánh giá

1. **Nguồn và mức độ được dùng.** Mỗi bộ được xét theo nguồn gốc (UCI, Kaggle, OpenML, ASlib...), bài báo gốc và việc nó đã xuất hiện trong các benchmark lớn hay chưa (OpenML-CC18, Grinsztajn 2022, TabRed, TabArena). Những thông tin này lấy từ metadata đi kèm BeyondArena (`dataset_metadata...json`, `curation_comments`).
2. **Đo trực tiếp trên dữ liệu.** Ba chỉ số: tỷ lệ dòng có X trùng hệt nhau, số nhóm X trùng nhưng nhãn khác nhau (nhãn mâu thuẫn), và kích thước lớp nhỏ nhất.

Bối cảnh: BeyondArena (Purucker, Tschalzev, Erickson, ..., Varoquaux, Hutter) là bài poster NeurIPS 2026 ([arXiv:2606.30410](https://arxiv.org/abs/2606.30410)) của chính nhóm làm TabArena, và từng bộ đều được tuyển chọn thủ công. Nhóm tác giả rất uy tín, nhưng bài báo mới ra tháng 6/2026, nên một số bài toán do họ tự định nghĩa (anes_voting_2026, sf_permit_time, kickstarter, early_learning_predictors, garments) chưa có kết quả đối chứng độc lập.

Tác hại của X trùng lặp: khi một dòng trùng nằm ở cả train lẫn test, mô hình kiểu "ghi nhớ" (kNN, cây sâu, foundation model dùng in-context learning) được lợi không công bằng. Ngược lại, khi phần lớn X trùng nhưng nhãn khác nhau, metric chủ yếu đo nhiễu không giảm được, nên mọi thuật toán gần như hòa nhau. Cả hai trường hợp đều có thể dẫn đến loại nhầm một thuật toán tốt.

## Đã loại khỏi repo (5 bộ)

Các bộ này vẫn còn trong lịch sử git, ở commit a1b2e25.

| bộ | lý do |
|---|---|
| coffee_rating_prediction | Chính BeyondArena gắn nhãn `2ndTierData` và ghi rằng bộ này "không đạt chất lượng cao nhất, có lẽ không phải bài toán thực tế". Dữ liệu crawl từ Kaggle, nhãn chỉ có 17 giá trị. |
| ghanas_indigenous_intel | Cuộc thi Zindi dành cho người mới (2025), chưa có công bố khoa học nào. Hơn 90% giá trị đặc trưng chỉ báo bị trống, lớp nhỏ nhất chiếm 2,2%. |
| maternal_health_risk | 59% dòng X trùng, 35 nhóm nhãn mâu thuẫn, chỉ có 6 đặc trưng. Bài gốc là bài hội nghị nhỏ (LNEE 2020). |
| website_phishing | 50% dòng X trùng, 48 nhóm nhãn mâu thuẫn, chỉ có 9 đặc trưng dạng thứ bậc. |
| clock_protein_toxicity | n=171, p=1.117: phương sai đánh giá quá lớn để phân biệt các thuật toán. Bộ mới (2021), ít được trích dẫn. |

## Giữ nhưng cần thận trọng (`status: "caution"` trong `catalog.json`)

Ghi chú cho từng bộ nằm ở trường `note`. Có 18 bộ, chia làm bốn nhóm:

- **Nhiều X trùng lặp:** blood_transfusion, coil_2000, qsar_fish_toxicity, qsar_tid_11, reg_cat/delays_zurich_transport (99,6%), reg_cat/seattlecrime6 (99,2%), reg_cat/analcatdata_supreme (86%), clf_cat/compas-two-years, reg_cat/Mercedes_Benz_Greener_Manufacturing. Nên khử trùng lặp, hoặc chia train/test theo nhóm X, trước khi so sánh.
- **Quá nhỏ, hoặc lớp hiếm quá ít mẫu:** body_density_prediction (n=252), telemonitoring_parkinsons (khoảng 42 bệnh nhân), garments_worker_productivity, mic (lớp nhỏ nhất chỉ 12 mẫu), prostate_cancer_detection (n=322, p=15.154; Baggerly et al. 2004 cho rằng tín hiệu có thể đến từ hiệu ứng lô).
- **Bài toán mới, chưa được kiểm chứng độc lập:** anes_voting_2026, sf_permit_time, kickstarter, early_learning_predictors.

Khuyến nghị: chỉ dùng các bộ `core` (55 bộ) để quyết định đạt hay không đạt (gate). Các bộ `caution` chỉ để báo cáo thêm, không dùng để loại thuật toán. Riêng các bộ nhỏ cần lặp nhiều seed và báo cáo khoảng tin cậy.

## Nhóm `core` (55 bộ)

Đây là các bộ kinh điển hoặc đã có trong các benchmark lớn: UCI cổ điển (covertype, credit_g, musk, splice, airfoil, concrete, heart_cleveland, forest_fires, cardiotocography...), các cuộc thi Kaggle lớn có lời giải hàng đầu công khai (otto, porto_seguro, home_credit, ieee_fraud, santander, rossmann, homesite, kick, give_me_some_credit), KDD Cup 2009, AL challenge (hiva), APS (IDA 2016), các bộ có trong TabRed (sberbank, acquire_valued_shoppers), ASlib (sat11), SDSS DR17, và 13 bộ còn lại của Grinsztajn (NeurIPS 2022).

Lưu ý: kể cả các bộ `core` cũng không có sẵn nhãn nhiễu.
