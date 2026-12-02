## Baseline (N = 500K)
- LogReg: 0.6838 | RandForest: 0.8150 | LightGBM: 0.8329 | MLP: 0.8453
- LightGBM hơn LogReg +0.1491 AUC, MLP hơn LogReg +0.1616 AUC.

## Kiểm định thống kê (MLP − LightGBM, trên tập test)
- N = 10K: Δ AUC = -0.0592 (95% CI bootstrap [-0.0602, -0.0580]), DeLong p = 0.00e+00 → có ý nghĩa ở mức 5%; McNemar p = 0.00e+00.
- N = 100K: Δ AUC = -0.0036 (95% CI bootstrap [-0.0042, -0.0030]), DeLong p = 6.52e-27 → có ý nghĩa ở mức 5%; McNemar p = 7.45e-02.
- N = 500K: Δ AUC = +0.0122 (95% CI bootstrap [+0.0117, +0.0128]), DeLong p = 0.00e+00 → có ý nghĩa ở mức 5%; McNemar p = 1.71e-132.
- N = 2M: Δ AUC = +0.0158 (95% CI bootstrap [+0.0152, +0.0163]), DeLong p = 0.00e+00 → có ý nghĩa ở mức 5%; McNemar p = 5.79e-212.

## Ablation
- MLP: thay đổi làm giảm AUC nhiều nhất là 'Dropout = 0' (-0.0107); thay đổi có AUC cao nhất là 'Hẹp (1/2 độ rộng)' (+0.0021).
- LightGBM: thay đổi làm giảm AUC nhiều nhất là 'num_leaves = 15' (-0.0030); thay đổi có AUC cao nhất là 'num_leaves = 255' (+0.0006).
- Bỏ từng đặc trưng chuyên gia, LightGBM: mất nhiều nhất khi bỏ m_bb (-0.0333), ít nhất khi bỏ m_lv (-0.0017).
- Bỏ từng đặc trưng chuyên gia, MLP: mất nhiều nhất khi bỏ m_bb (-0.0327), ít nhất khi bỏ m_lv (-0.0034).

## Linear probe (R² trung bình khi dự đoán 7 đặc trưng chuyên gia)
- Tuyến tính trên 21 đặc trưng thô: 0.235 | MLP chưa huấn luyện (tầng 4): 0.161 | MLP đã huấn luyện (tầng 4): 0.221.
- Đặc trưng được mã hóa tốt nhất trong MLP đã huấn luyện: m_bb (R² = 0.419).
- Đọc kết quả: huấn luyện làm tầng ẩn mã hóa đặc trưng chuyên gia tốt hơn mạng ngẫu nhiên, nhưng KHÔNG vượt hồi quy tuyến tính trên đặc trưng thô; bằng chứng cho 'tự học đặc trưng' yếu, cần nêu rõ trong báo cáo (đặc trưng chuyên gia có thể cần quan hệ phi tuyến mà probe tuyến tính không đo được).

## Phân tích lỗi
- LightGBM: tỷ lệ sai 25.04%, FP = 65,383, FN = 59,798, ECE = 0.0060, Brier = 0.1664.
- MLP: tỷ lệ sai 23.80%, FP = 63,399, FN = 55,603, ECE = 0.0220, Brier = 0.1607.
- LogReg: tỷ lệ sai 35.89%, FP = 111,457, FN = 68,001, ECE = 0.0253, Brier = 0.2232.
- LightGBM: 49.3% số lỗi nằm ở nhóm độ tự tin thấp (< 0.3), tức mô hình 'biết là mình không chắc'.
- MLP: 44.3% số lỗi nằm ở nhóm độ tự tin thấp (< 0.3), tức mô hình 'biết là mình không chắc'.
- Cả hai sai: 18.1% mẫu (pos_rate = 0.46); chỉ MLP đúng: 7.0%; chỉ LightGBM đúng: 5.7%.
- Đặc trưng phân biệt nhóm 'chỉ MLP đúng' với 'chỉ LightGBM đúng' nhiều nhất: jet4_pt (-0.05σ), m_wwbb (-0.05σ), m_jjj (-0.04σ).
- LightGBM: vùng sai nhiều nhất là thập phân vị 1 của m_wwbb ([0.35, 0.69], tỷ lệ sai 31.4%).
- MLP: vùng sai nhiều nhất là thập phân vị 1 của m_bb ([0.06, 0.46], tỷ lệ sai 29.8%).
- Lưu ý: phân tích ở một mốc N và một seed, ngưỡng 0.5; kết luận về vùng dễ sai mang tính mô tả.
