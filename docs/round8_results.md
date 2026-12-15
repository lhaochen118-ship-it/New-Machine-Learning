# Vòng 8 — ROF-GP: trượt cả 3 cổng (ghi ngắn)

- G1 vs RBF-GP: tốt hơn 11/14, −5.3%, p = 0.059 → trượt (sát). G2 vs RAW (không gian gốc): 6/14, +15% → trượt;
  không gian hạng hại trên pol, eye_movements, cpu_act, california. G3 vs CatBoost: 6/14, +8.7% → trượt (pol +172%, cpu_act +22%).
- Đáng chú ý: tốt hơn XGBoost 12/14 (−2.6%, p = 0.008), RF 11/14, SVM 13/14, MLP 13/14; tốt hơn CatBoost trên
  elevators (−13%), electricity (−13%), houses (−7%), wine (−8%).
- Cảnh báo: eye_movements chia v1.0 có rò rỉ (v1.1 sửa); nhân GP khai thác dòng gần trùng nên −35% ở đó không đáng tin.
- Theo luật đăng ký trước: dừng, không tinh chỉnh khi Long chưa đồng ý. Số liệu: results/round8_rof/.
