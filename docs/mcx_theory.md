# MCX: lý thuyết và bản MCX-R (việc 2 của Long, 14/12/2026)

## 1. Vì sao MCX gốc lời ít
- **Bổ đề co (contraction).** Nếu f* đơn điệu theo x_j và K_j là nón các hàm đơn điệu theo x_j, phép chiếu L2 lên K_j không làm tăng khoảng cách tới f*. Đây là lý do một ràng buộc đúng "không thể hại".
- **Nhưng CatBoost có ràng buộc không phải phép chiếu.** Ràng buộc được áp trong lúc mọc cây, nên mô hình có ràng buộc là một ước lượng khác, không phải chiếu của mô hình tự do. Bổ đề co không áp dụng. Thêm nữa, CatBoost 1.2.10 tự bật `model_shrink_rate=0.01` khi có ràng buộc (tìm thấy ở vòng này), làm loss trong tăng 4–11% trên houses và diamonds dù ràng buộc đúng.
- **Kiểm định trên PD, nhưng CatBoost ràng buộc trên ICE.** MCX gốc xét đường phụ thuộc trung bình (PD); ràng buộc của CatBoost đòi đơn điệu với mọi x_{-j}. Một biến có PD đơn điệu nhưng ICE không đơn điệu (vd. kinh độ/vĩ độ ở california) bị ràng buộc sai.

## 2. Định lý dùng cho MCX-R (không phải của chúng tôi)
**Sắp xếp lại (rearrangement)**, Chernozhukov, Fernández-Val & Galichon (Econometrica 2010): với mọi ước lượng f̂ và mọi f* đơn điệu theo x_j, hàm f̂* thu được bằng cách sắp xếp các giá trị của f̂ dọc theo x_j (cố định x_{-j}) thỏa ‖f̂* − f*‖_p ≤ ‖f̂ − f*‖_p với mọi p ≥ 1; sắp xếp tuần tự theo nhiều biến vẫn giữ tính chất này. Vậy MCX-R biến bổ đề co thành đúng cho *bất kỳ* mô hình đã fit, không cần CatBoost chiếu.
Hệ quả: rủi ro duy nhất là ràng buộc sai dấu hoặc sai biến. MCX-R chỉ giữ một cột khi loss trong theo cặp (cùng mô hình, cùng hàng) không tăng.

## 3. Thuật toán MCX-R
1. Fit CatBoost tự do (lưới 8 config như v1.0).
2. Ứng viên: biến qua quy tắc (a) của MCX (PD cross-fit, Spearman ≥ 0.9), tối đa 6, xếp theo |ρ|.
3. Tham lam, tối đa 2 cột: sắp xếp lại theo cột đó trên lưới 32 phân vị (cộng chính x_j của hàng, nên hàm đã đơn điệu được giữ nguyên); giữ nếu loss trung bình trên hàng ES trong không tăng.
4. Dự đoán = mô hình đã sắp xếp lại. Chi phí dự đoán ×33 (1 cột) đến ×33² (2 cột).

## 4. Dự đoán lý thuyết và cổng (ghi trước khi chạy)
Lợi ích của ràng buộc đúng là phần phương sai bị loại, cỡ σ²·(m − H_m)/n theo chiều thống kê của nón đơn điệu (Amelunxen et al. 2014; Bellec 2018), nên **lợi ích phải lớn hơn khi n nhỏ**. Ở n = 5000 (v1.0), dev trên seed 0 cho thấy MCX-R gần như trùng CatBoost (houses 0.8149 vs 0.8150, california 0.8964 vs 0.8968, diamonds 0.9401 vs 0.9401).

**Kiểm tra rẻ N1 (n = 500, train lấy ngẫu nhiên 500 hàng của train v1.0; val và test như v1.0; 5 bộ houses, diamonds, california, Bike_Sharing_Demand, wine × seed 0–2):**
- N1-a: MCX-R ≥ CatBoost (trung bình 3 seed) trên ≥ 4/5 bộ, không bộ nào kém hơn 0.5% tương đối.
- N1-b: MCX-R dùng ràng buộc ở ≥ 50% lượt chạy.
- Nếu N1 đạt: chạy 14 bộ × 5 seed ở n = 500 và n = 5000; cổng đầy đủ: thắng ≥ 9/14 ở n = 500 với Wilcoxon một phía p < 0.05, và lợi ích trung bình ở n = 500 lớn hơn ở n = 5000.
- Nếu N1 trượt: dừng, báo cáo âm tính.

## 5. Phát triển và các lần thử thất bại (khai báo trung thực)
Trên seed 0 của houses, california, diamonds (n = 5000), trước khi ghi cổng này:
- Quy tắc "oracle" chọn ràng buộc bằng thống kê Z (phần dư isotonic của ICE so với nhiễu giữa các fold), 3 phiên bản: đều ràng buộc sai lat/long ở california (0.8778 so với ~0.896) và làm houses tụt (0.769–0.802 so với 0.815). Bỏ.
- MCX-R bản 1 (lưới 32 điểm không có x_j riêng, giữ cột nếu tăng loss không có ý nghĩa ở mức 5%): houses 0.8054, diamonds 0.9366. Hai thay đổi (thêm x_j riêng vào lưới; chỉ giữ khi loss không tăng) đưa về mức trùng CatBoost.

## 6. Công trình trước
Chernozhukov–Fernández-Val–Galichon 2009/2010 (rearrangement); Sill & Abu-Mostafa NIPS 1996 (monotonicity hints); Ovchinnik, Otero & Freitas 2019 (tự phát hiện đơn điệu cho XGBoost); Koklev arXiv 2512.17945 (giá của ràng buộc đơn điệu); Bellec 2018; Amelunxen et al. 2014. Phần mới (nếu có) chỉ là ghép: chọn cột tự động + rearrangement hậu kỳ cho GBDT + đánh giá trên benchmark chuẩn.

## 7. Kết quả kiểm tra rẻ N1 (n = 500): TRƯỢT
Chi tiết: benchmark/results/mcx_upgrade/nscale500_gates.md. MCX-R thắng 2/5 bộ (houses +0.56%, diamonds ≈ 0), thua california, Bike_Sharing_Demand và wine_quality (−1.3%, quá ngưỡng 0.5%). Ràng buộc được dùng ở 10/15 lượt nên trượt không phải vì không dùng. Theo cổng đã ghi trước, dừng ở đây và không chạy 14 bộ.
Đọc kết quả: chọn cột trên ~75 hàng ES trong (15% của 500) quá nhiễu, nên ràng buộc sai được giữ lại; dự đoán "lợi ích tăng khi n nhỏ" không thấy được vì sai số chọn cũng tăng khi n nhỏ.
