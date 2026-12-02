# Học Sâu — Chủ đề 7: So sánh LightGBM và MLP trên tập dữ liệu HIGGS

Bài tập lớn môn **Học sâu** (Nhóm 6): đánh giá thực nghiệm giữa mô hình cây tăng cường (**LightGBM**) và mạng nơ-ron đa tầng (**MLP**) được huấn luyện từ đầu (*from scratch*) trên bộ dữ liệu bảng quy mô lớn **HIGGS** (11 triệu mẫu, 28 đặc trưng số).

---

## 1. Câu hỏi nghiên cứu & Phạm vi thực nghiệm

| Hạng mục | Nội dung chính |
|---|---|
| **RQ1 — Ảnh hưởng kích thước dữ liệu ($N$)** | So sánh LightGBM và MLP theo 7 mốc dữ liệu từ $N = 10\text{K}$ đến $N = 10\text{M}$ mẫu, đo ROC-AUC, LogLoss, thời gian huấn luyện và đường cong scaling law. |
| **RQ2 — Phụ thuộc Feature Engineering** | Đánh giá mức độ sụt giảm hiệu năng khi bỏ 7 đặc trưng vật lý do chuyên gia thiết kế (chỉ giữ 21 đặc trưng thô) ở các mốc $N = 100\text{K}, 500\text{K}, 2\text{M}$. |
| **Baseline** | Đối chiếu với 2 baseline huấn luyện từ đầu: **Logistic Regression** (tuyến tính) và **Random Forest** (cây) trên cùng mốc $N$ và cùng seed. |
| **Kiểm định thống kê** | Khoảng tin cậy Bootstrap 95%, kiểm định **DeLong** (so sánh AUC) và **McNemar** trên tập test. |
| **Ablation Study** | Khảo sát ảnh hưởng của kiến trúc MLP (dropout, độ rộng, độ sâu), siêu tham số LightGBM (`num_leaves`), và loại bỏ từng đặc trưng chuyên gia. |
| **Linear Probe & Phân tích lỗi** | Đánh giá khả năng biểu diễn đặc trưng ở tầng ẩn MLP; phân tích Calibration (ECE, Brier), lỗi theo độ tự tin, vùng bất đồng giữa 2 mô hình và vùng đặc trưng dễ sai. |

---

## 2. Kết quả nổi bật

### Tổng quan RQ1 & Baseline
- **Tại $N = 10\text{K}$:** LightGBM đạt AUC **0.7907** so với MLP **0.7331** ($\Delta = -0.0576$).
- **Điểm giao cắt:** MLP bắt đầu vượt LightGBM quanh mốc **$N \approx 133\text{K}$** mẫu (nội suy theo $\log N$).
- **Tại $N = 500\text{K}$ (Baseline):** Logistic Regression **0.6838** | Random Forest **0.8150** | LightGBM **0.8329** | MLP **0.8453**.
- **Tại $N = 10\text{M}$:** MLP đạt AUC **0.8706** so với LightGBM **0.8580** ($\Delta = +0.0126$).

### Tổng quan RQ2 ($N = 500\text{K}$)
- Khi bỏ 7 đặc trưng chuyên gia: LightGBM giảm từ **0.8329 → 0.7590** (mất `0.0739`, 8.9%), trong khi MLP giảm từ **0.8453 → 0.8081** (mất `0.0372`, 4.4%).
- Với riêng 21 đặc trưng thô, MLP vượt LightGBM **+0.0491 AUC**.

![Tổng quan kết quả thực nghiệm](project_3_test/results_v2/figures/fig8_overview.png)

*(Xem đầy đủ tóm tắt số liệu tại [key_findings.md](project_3_test/results_v2/figures/key_findings.md) và [key_findings_extended.md](project_3_test/results_v2/figures/key_findings_extended.md)).*

---

## 3. Cấu trúc thư mục

```text
.
├── README.md
├── .gitignore
└── project_3_test/
    ├── test_3_v3.ipynb                  # Notebook thực nghiệm chính (phiên bản hoàn chỉnh v3)
    ├── test_3.ipynb                     # Notebook bản thử nghiệm ban đầu
    ├── Nhóm 6.pdf                       # Báo cáo hoàn chỉnh (PDF)
    ├── Slide_Bao_Cao_Chu_De_7.pptx      # Slide thuyết trình
    └── results_v2/
        ├── best_params.json             # Siêu tham số tối ưu sau khi tune bằng Optuna
        ├── *.csv                        # Bảng kết quả thực nghiệm (RQ1, RQ2, Baseline, Ablation, Probe, Error)
        ├── preds_*.npz                  # Dự đoán trên tập test phục vụ phân tích lỗi
        └── figures/                     # Toàn bộ biểu đồ (PNG & PDF) và bảng tóm tắt
```

---

## 4. Dữ liệu & Cách chạy lại

### Dữ liệu HIGGS
File dữ liệu gốc `HIGGS.csv` (~7.5 GB) và thư mục cache `data_cache/` không được đẩy lên GitHub do giới hạn dung lượng 100 MB/file. Để chạy lại toàn bộ quá trình huấn luyện:
1. Tải bộ dữ liệu **HIGGS** từ [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/280/higgs).
2. Giải nén và đặt file `HIGGS.csv` vào đường dẫn `project_3_test/HIGGS.csv`.

### Chạy notebook `project_3_test/test_3_v3.ipynb`
1. Cài đặt các thư viện chính: `python >= 3.10`, `torch`, `lightgbm`, `scikit-learn`, `optuna`, `numpy`, `pandas`, `matplotlib`, `scipy`, `tqdm`.
2. Chạy lần lượt **Cell 1 → Cell 5** để khởi tạo cấu hình và hàm tiện ích (bắt buộc chạy lại mỗi khi khởi động lại kernel).
3. Chế độ chạy:
   - Đặt `QUICK = True` ở Cell 1 để chạy thử nhanh toàn bộ pipeline.
   - Đặt `QUICK = False` để tái lập thí nghiệm đầy đủ. Kết quả được lưu dần vào `results_v2/` nên có thể dừng và chạy tiếp.
4. Nếu chỉ muốn vẽ lại biểu đồ và xuất bảng tóm tắt từ kết quả có sẵn trong `results_v2/`: chạy trực tiếp **Cell 16 → Cell 27** (không cần tải `HIGGS.csv`).
