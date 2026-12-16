# Datasets mở rộng (54 BeyondArena + Grinsztajn categorical)

Nguồn: [TabArena/BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena) và hai thư mục `clf_cat`, `reg_cat` của
[inria-soda/tabular-benchmark](https://huggingface.co/datasets/inria-soda/tabular-benchmark), tải ngày 2026-12-16.
Bản quyền thuộc tác giả gốc; xem `_sources/` (LICENSE, README, `dataset_references.bib`).

## Cấu trúc

- `<nhóm>/<tên>/dataset.parquet`: dữ liệu, kèm các file metadata gốc của BeyondArena:
  `task_metadata...json` (cột nhãn, loại bài toán, `time_on`, `group_on`), `experiment_metadata...json` (các split train/test chính thức),
  `dataset_metadata...json` (nguồn, trích dẫn), `dtypes.json`. Thư mục UUID trung gian của BeyondArena đã được bỏ đi; UUID và checksum nằm trong `container_metadata.json`.
- `categorical/{clf_cat,reg_cat}/*.csv.gz`: các CSV của Grinsztajn, nén gzip (`pd.read_csv` đọc trực tiếp được). Cột cuối là nhãn.
- `catalog.json`: bảng tóm tắt dưới đây ở dạng máy đọc được.
- `load.py`: `from tabular_data.load import load, load_splits, list_datasets`; `load(name)` trả về `X, y, task`, `load_splits(name)` trả về split chính thức.

Vì GitHub chặn file trên 100 MB nên có 3 thay đổi so với bản gốc:
- `ieee_fraud_detection`, `santander_customer_transaction_prediction`, `home_credit_default_risk`: file `dataset.parquet` được tách theo dòng thành `dataset.part-000.parquet`, ... (giữ nguyên thứ tự dòng, `load.py` tự ghép lại).
- Mọi CSV của Grinsztajn được nén gzip (bản lớn nhất là `delays_zurich_transport`, 310 MB, sau khi nén còn 31 MB).
- Không có bộ nào có sẵn nhãn nhiễu.

## 1. Dịch theo thời gian (`temporal/`)

| tên | dòng | cột | bài toán | nhãn | time_on | group_on |
|---|---:|---:|---|---|---|---|
| kick | 72,983 | 33 | binary_classification | `IsBadBuy` | PurchDate |  |
| hotel_booking_demand | 81,418 | 32 | binary_classification | `IsCanceled` | arrival_date |  |
| kickstarter | 187,118 | 16 | binary_classification | `state` | created_at |  |
| california_house_prices_2020 | 41,528 | 42 | regression | `Sold Price` | time_index |  |
| sf_permit_time | 116,954 | 38 | regression | `DaysToIssue` | Filed Date |  |
| sberbank_housing_market_forecasting | 27,195 | 387 | regression | `price_doc` | timestamp |  |
| coffee_rating_prediction | 2,369 | 13 | regression | `rating` | review_date |  |
| garments_worker_productivity | 1,197 | 16 | regression | `actual_productivity` | date |  |
| anes_voting_2026 | 48,587 | 319 | binary_classification | `VCF0702` | VCF0004 |  |
| acquire_valued_shoppers_challenge | 160,057 | 112 | binary_classification | `target` | offerdate |  |

## 2. Dòng theo nhóm (`grouped/`)

| tên | dòng | cột | bài toán | nhãn | time_on | group_on |
|---|---:|---:|---|---|---|---|
| musk | 6,598 | 168 | binary_classification | `class` |  | molecule_name |
| video_game_fps_prediction | 12,288 | 40 | regression | `log_fps_ratio` |  | HardwareConfigId |
| video_transcoding_time_prediction | 68,784 | 20 | regression | `log_transcoding_time` |  | video_id |
| 5g_energy_consumption | 92,629 | 22 | regression | `Energy` |  | BS |
| sat11_hand_algo_runtime | 2,960 | 171 | regression | `runtime` |  | instance_id |
| telemonitoring_parkinsons_biomedical_voice_measurements | 502 | 21 | regression | `total_UPDRS` |  | subject# |
| early_learning_predictors | 18,874 | 745 | regression | `child_total_elom` |  | id_facility |

## 3. Nhiều lớp (`multiclass/`)

| tên | dòng | cột | bài toán | nhãn | time_on | group_on |
|---|---:|---:|---|---|---|---|
| otto_group_product_classification_challenge | 61,878 | 94 | multiclass_classification | `target` |  |  |
| sdss_17 | 78,053 | 12 | multiclass_classification | `ObjectType` |  |  |
| predict_students_dropout_and_academic_success | 4,424 | 37 | multiclass_classification | `AcademicOutcome` |  |  |
| splice | 3,190 | 61 | multiclass_classification | `SiteType` |  |  |
| website_phishing | 1,353 | 10 | multiclass_classification | `WebsiteType` |  |  |
| maternal_health_risk | 1,014 | 7 | multiclass_classification | `RiskLevel` |  |  |
| mic | 1,699 | 112 | multiclass_classification | `LET_IS` |  |  |
| ghanas_indigenous_intel | 10,928 | 11 | multiclass_classification | `rainfall` | prediction_time |  |
| cardiotocography | 2,126 | 24 | multiclass_classification | `NSP` |  | patient_id |

## 4. Nhiều chiều (`highdim/`)

| tên | dòng | cột | bài toán | nhãn | time_on | group_on |
|---|---:|---:|---|---|---|---|
| hiva_agnostic | 3,845 | 1519 | binary_classification | `CompoundActive` |  |  |
| qsar_tid_11 | 5,741 | 1025 | regression | `MEDIAN_PXC50` |  |  |
| santander_transaction_value | 4,447 | 541 | regression | `target` |  |  |
| clock_protein_toxicity | 171 | 1118 | binary_classification | `Toxic` |  |  |
| prostate_cancer_detection | 322 | 15155 | binary_classification | `ProstateCancer` |  |  |

## 5. Mất cân bằng lớp, nhiều ô trống (`imbalanced_missing/`)

| tên | dòng | cột | bài toán | nhãn | time_on | group_on |
|---|---:|---:|---|---|---|---|
| kdd_cup_09_appetency | 50,000 | 213 | binary_classification | `Appetency` |  |  |
| aps_failure | 76,000 | 171 | binary_classification | `AirPressureSystemFailure` |  |  |
| polish_companies_bankruptcy | 5,790 | 65 | binary_classification | `company_bankrupt` |  |  |
| taiwanese_bankruptcy_prediction | 6,819 | 93 | binary_classification | `Bankrupt` |  |  |
| give_me_some_credit | 150,000 | 11 | binary_classification | `FinancialDistressNextTwoYears` |  |  |
| santander_customer_satisfaction | 71,080 | 308 | binary_classification | `TARGET` |  |  |
| coil_2000 | 9,822 | 86 | binary_classification | `MobileHomePolicy` |  |  |

## 6. Rất nhỏ (`small/`)

| tên | dòng | cột | bài toán | nhãn | time_on | group_on |
|---|---:|---:|---|---|---|---|
| airfoil_self_noise | 1,503 | 6 | regression | `scaled-sound-pressure` |  |  |
| concrete_compressive_strength | 1,030 | 9 | regression | `ConcreteCompressiveStrength` |  |  |
| qsar_fish_toxicity | 908 | 7 | regression | `LC50` |  |  |
| qsar_aquatic_toxicity | 546 | 9 | regression | `LC50` |  |  |
| body_density_prediction | 252 | 14 | regression | `Density` |  |  |
| heart_disease_cleveland | 303 | 14 | binary_classification | `heart_disease_diagnosis` |  |  |
| blood_transfusion | 748 | 5 | binary_classification | `DonatedBloodInMarch2007` |  |  |
| credit_g | 1,000 | 21 | binary_classification | `good_or_bad_customer` |  |  |
| forest_fires | 517 | 13 | regression | `area` |  |  |

## 7. Rất lớn (`large/`)

| tên | dòng | cột | bài toán | nhãn | time_on | group_on |
|---|---:|---:|---|---|---|---|
| home_credit_default_risk | 307,507 | 505 | binary_classification | `TARGET` |  |  |
| porto_seguro | 595,206 | 38 | binary_classification | `target` |  |  |
| ieee_fraud_detection | 590,540 | 436 | binary_classification | `isFraud` | Transaction_date |  |
| rossmann_store_sales | 844,392 | 16 | regression | `Sales` | Date |  |
| santander_customer_transaction_prediction | 200,000 | 601 | binary_classification | `target` |  |  |
| covertype | 512,625 | 15 | multiclass_classification | `Cover_Type` |  | Wilderness_Area |
| homesite_quote_conversion | 260,753 | 296 | binary_classification | `QuoteConversion_Flag` |  |  |

## 8. Đặc trưng dạng nhãn (`categorical/`)

- `clf_cat` (7 bộ): albert, compas-two-years, covertype, default-of-credit-card-clients, electricity, eye_movements, road-safety
- `reg_cat` (17 bộ): Airlines_DepDelay_1M, Allstate_Claims_Severity, Bike_Sharing_Demand, Brazilian_houses, Mercedes_Benz_Greener_Manufacturing, SGEMM_GPU_kernel_performance, abalone, analcatdata_supreme, delays_zurich_transport, diamonds, house_sales, medical_charges, nyc-taxi-green-dec-2016, particulate-matter-ukair-2017, seattlecrime6, topo_2_1, visualizing_soil
