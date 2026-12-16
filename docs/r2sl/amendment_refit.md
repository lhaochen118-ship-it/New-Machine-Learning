# Bổ sung kế hoạch R2SL: biến thể "refit" (viết ngày 16/12/2026, trước khi có kết quả)

## Lý do

Theo quy tắc đánh giá mới của Long (chỉ đánh fail khi kết quả thật sự quá tiêu cực; với kết quả hơi tiêu cực thì
thử biến thể hoặc cách đặt thí nghiệm khác), Wave 1 của R2SL v1.0 được xem lại.

Rà lại mã: không thấy lỗi cài đặt (39 test khớp tuyệt đối với mã tham chiếu). Phần lớn thua thiệt của R2SL-E là do
cách đặt thí nghiệm: backbone CatBoost chỉ học trên B0 = 55% tập train. Bằng chứng: CB_B0 tệ hơn CB_FULL +16,8%,
trong khi bản thân bước hiệu chỉnh của R2SL-E lại tốt hơn backbone của nó −1,6% (19/0/0). Vậy cơ chế hiệu chỉnh có
ích, chỉ có backbone bị bỏ đói dữ liệu.

## Biến thể (cố định trước khi chạy)

Chung cho cả hai: backbone là CatBoost học trên **toàn bộ** tập train, đúng như CB_FULL (cùng inner split, cùng
cấu hình, cùng seed), nên khi γ = 0 dự đoán trùng CB_FULL. Phần dư cross-fit 5 fold (KFold xáo trộn, seed của job);
mỗi fold một CatBoost với cùng cấu hình. Đặc trưng của nhóm lấy từ ngân hàng đặc trưng v1.0 (dựng trên B0, không
đổi). Trọng số ridge λ = 0,1 trên phần dư cross-fit chuẩn hoá. γ chọn trong {0; 0,25; 0,5; 0,75; 1} bằng CV 5 fold
trên phần dư cross-fit (w học lại trên 4 fold, đo MSE trên fold còn lại). Nếu không có nhóm nào, mô hình là CB_FULL.

- **R2SL_REFIT**: nhóm chọn như R2SL-E v1.0 (chế độ khám phá, dùng C một lần); chỉ thay backbone và γ.
- **R2SL_REFIT_CV**: bỏ bước C; chọn cặp (nhóm, γ) trong các nhóm ứng viên top-3 v1.0 bằng cùng CV 5 fold.

## Thí nghiệm và cổng (khoá trước khi xem kết quả)

19 bộ hồi quy Wave 1, seed 0–4, so với CB_FULL. Sai số tương đối theo MSE test, gộp theo bộ dữ liệu (trung bình
seed), kiểm định Wilcoxon một phía, Holm trên 2 biến thể. Bậc đánh giá như kế hoạch vòng 10 đã nới (05:40):

- Thành công mạnh: Holm p < 0,05 và trung bình < 0.
- Hứa hẹn: trung bình < 0 và (p < 0,10 hoặc số thắng > số thua).
- Không kết luận: |trung bình| ≤ 0,5%.
- Thất bại: trung bình > +1% và số thua > số thắng.
- Trường hợp còn lại: hơi tiêu cực, sẽ thử thêm biến thể.

Mọi biến thể đều được báo cáo. Đây là 19 bộ đã dùng để phát triển, nên kết quả tốt nhất chỉ đủ để đưa sang bước
xác nhận trên bộ dữ liệu chưa chạm tới, không đủ để tuyên bố thành công.
