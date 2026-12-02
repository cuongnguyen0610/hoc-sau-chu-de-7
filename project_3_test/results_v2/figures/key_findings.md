## Kết quả RQ1 (kích thước dữ liệu) — trên HIGGS
- N = 10K: LightGBM 0.7907 vs MLP 0.7331 (Δ = -0.0576).
- N = 10M: LightGBM 0.8580 vs MLP 0.8706 (Δ = +0.0126).
- Điểm giao cắt (nội suy theo log N) ≈ 133K mẫu, nằm giữa 100K và 500K.
- Từ 1M lên 10M mẫu: LightGBM tăng +0.0185 AUC, MLP tăng +0.0166 AUC.
- Thời gian huấn luyện ở N = 10M: LightGBM ≈ 2354s, MLP ≈ 1970s (MLP chậm gấp 0.8 lần, CPU 8 luồng).
- Khớp 1−AUC = a·N^(−b) + c cho LightGBM: b = 0.08, c = 0.047 (R² = 1.000, 7 điểm; chỉ mang tính mô tả).
- Khớp 1−AUC = a·N^(−b) + c cho MLP: b = 0.34, c = 0.115 (R² = 1.000, 7 điểm; chỉ mang tính mô tả).
- ⚠ LightGBM chạm trần số cây ở 2/12 lần chạy với N ≥ 500K (cột hit_cap).

## Kết quả RQ2 (phụ thuộc feature engineering), N = 500K
- LightGBM: 0.8329 → 0.7590 khi bỏ 7 đặc trưng (mất 0.0739, 8.9%).
- MLP: 0.8453 → 0.8081 (mất 0.0372, 4.4%).
- Chỉ dùng 21 đặc trưng thô: MLP 0.8081 vs LightGBM 0.7590 (Δ = +0.0491).
- Lưu ý: MLP không có đặc trưng chuyên gia (0.8081) vẫn thấp hơn LightGBM có đặc trưng chuyên gia (0.8329); nên nói MLP 'ít phụ thuộc hơn', không phải 'không phụ thuộc'.
- AUC mất khi bỏ 7 đặc trưng theo N → N=100K: LightGBM 0.090 / MLP 0.072; N=500K: LightGBM 0.074 / MLP 0.037; N=2M: LightGBM 0.060 / MLP 0.016.

## Giới hạn cần nêu trong báo cáo
- Chỉ một bộ dữ liệu (HIGGS, toàn đặc trưng số, mô phỏng vật lý); không khái quát cho mọi dữ liệu bảng.
- Val/test cố định; độ lệch chuẩn giữa các seed chỉ phản ánh lấy mẫu train + khởi tạo.
- Thời gian đo trên CPU 8 luồng; trên GPU chi phí của MLP sẽ khác.
- Giải thích 'MLP tự học đặc trưng' chỉ được hỗ trợ gián tiếp bởi linear probe (xem key_findings_extended.md); chưa chứng minh cơ chế.