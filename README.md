# OULAD · dự báo rút lui sau ngày 28

Dự án dùng dữ liệu OULAD để dự báo ở đầu ngày 28 cho **lượt đăng ký còn học tại thời điểm đó**. Feature chỉ lấy thông tin từ ngày 0–27. Nhãn `label_withdrawn=1` nghĩa là sinh viên **rút lui sau ngày 28**; lớp `0` gồm Pass, Fail và Distinction. Fail không thuộc lớp dương. Đơn vị quan sát là `(id_student, code_module, code_presentation)`; train/dev/test được tách theo `id_student`.

## Tổng quan

- Dự báo: Logistic Regression, Random Forest, XGBoost, so sánh trên cùng test.
- Mô tả dữ liệu: K-Means (K=3) và PCA (11 thành phần).
- Mọi bước fit chỉ trên train; dev dùng để chọn tham số và ngưỡng; test đã khóa.

## Cấu trúc thư mục

```text
config/            đường dẫn, tham số và đặc tả cột
data/raw/          bảng OULAD gốc (không đưa vào Git)
data/processed/    bảng feature và split (không đưa vào Git)
models/            preprocessor.joblib, pca.joblib (không đưa vào Git)
src/etl/           tạo bảng feature và split
src/preprocessing/ tiền xử lý dùng chung
src/models/        huấn luyện, đánh giá, benchmark
notebooks/         00–05
results/           bảng và hình kết quả
docs/              báo cáo, slide
```

## File dữ liệu cần tải cho LR, K-Means và PCA

```text
data/processed/
├── feature_28d.csv
├── split.csv
└── window/            # cohort cố định 26.532 dòng, chỉ dùng cho độ nhạy cửa sổ
    ├── feature_14d_s.csv
    ├── feature_28d_s.csv
    ├── feature_56d_s.csv
    └── split_s.csv
data/raw/studentInfo.csv   # thống kê cụm theo final_result
models/
├── preprocessor.joblib
└── pca.joblib
```

Hash của `feature_28d.csv`, `split.csv` và `preprocessor.joblib` phải khớp `results/lr_model_lock_current.json`.

## Chạy LR, K-Means và PCA

Cài gói trong `requirements-modeling.txt`, rồi chạy các lệnh từ gốc repository.

| Việc | Cách chạy | Kết quả |
| --- | --- | --- |
| LR trên train/dev, xem test đã khóa | `notebooks/02_logistic_regression.ipynb` | `results/model_metrics.csv`, `results/lr_threshold_dev.png` |
| K-Means và PCA | `notebooks/03_kmeans_pca.ipynb` | `results/cluster_summary.csv`, hình elbow và scree |
| Độ nhạy cửa sổ (dev) | `python -c "from src.models.train_lr import window_sensitivity; print(window_sensitivity())"` | `results/lr_window_sensitivity_dev.{csv,png}` |
| Kiểm tra 2013→2014 | `python -m src.models.lr_temporal` | `results/lr_temporal_2013_to_2014.csv` (đã chạy; lệnh từ chối chạy lần hai) |
| Benchmark | `notebooks/05_benchmark_lr_kmeans_pca.ipynb` | `results/lr_kmeans_pca_benchmark_{runs,summary}.csv` (chạy lại sẽ ghi đè) |

Báo cáo: `docs/report/lr_kmeans_pca_methods_results.md`.

## Chạy notebook RF/XGBoost từ bộ dữ liệu bàn giao

Đặt bốn tệp sau theo đúng vị trí (các thư mục này được Git bỏ qua):

```text
data/processed/
├── feature_28d.csv
└── split.csv
models/
├── preprocessor.joblib
└── pca.joblib
```

Môi trường đã dùng để tạo kết quả: Python 3.14.8, pandas 3.0.6, scikit-learn 1.9.1, XGBoost 3.4.1; phiên bản đầy đủ và SHA-256 của dữ liệu nằm trong `results/rf_xgb_run_manifest.json`. Cài các gói Python từ `requirements-modeling.txt`, rồi mở `notebooks/04_random_forest_xgboost.ipynb` trong Jupyter hoặc VS Code. Ví dụ với Conda:

```bash
conda create -n oulad-model python=3.14
conda activate oulad-model
python -m pip install -r requirements-modeling.txt
```

Notebook chạy baseline, tạo 5 fold trong train, so sánh cấu hình bằng CV, so sánh gốc/PCA và ablation trên dev, rồi hiển thị kết quả test/benchmark đã khóa. **Cell test chỉ đọc bảng kết quả**; mã trong `src/models/rf_xgb_stage5.py` từ chối đánh giá test lần hai. `preprocessor.joblib` được lưu bằng scikit-learn 1.9.0; notebook chỉ ẩn cảnh báo lệch phiên bản khi đọc artifact. Nếu dùng phiên bản thư viện khác, cần kiểm tra lại tính tương thích thay vì coi kết quả là giống hệt.

## Kết quả và cấu hình

- `results/rf_xgb_model_lock.json`: cấu hình, nhánh feature, ngưỡng và hash đầu vào được chốt trước test.
- `results/lr_model_lock_current.json`: cấu hình LR chọn trên train/dev của cùng dataset.
- `results/model_comparison_test.csv`: precision, recall, F1, ROC-AUC, PR-AUC và confusion matrix của LR, RF, XGBoost trên cùng test.
- `results/rf_xgb_temporal_2013_to_2014.csv`: phép kiểm tra năm riêng, không dùng để tinh chỉnh.
- `results/rf_xgb_benchmark_runs.csv` và `results/rf_xgb_benchmark_summary.csv`: thời gian, CPU, RAM, throughput của ba lượt mỗi giai đoạn.
- `results/rf_xgb_locked_importance_raw.csv`: importance của mô hình đã khóa, gộp one-hot về cột gốc; bảng chi tiết ở `results/rf_xgb_locked_importance_encoded.csv`.
- `docs/report/rf_xgb_methods_results.md` và `docs/slides/rf_xgb_slides.md`: phần báo cáo và nội dung slide RF/XGBoost.

Số đo benchmark thuộc máy và môi trường đã ghi trong manifest; RAM là RSS của cả tiến trình. Feature importance là chỉ số nội bộ của từng mô hình, không chứng minh tác động nhân quả.

## Kiểm tra leakage và dashboard

Các phần được tích hợp từ PR #19 giữ nguyên các notebook và kết quả mô hình hiện có:

- `src/checks/leakage_checks.py` và `notebooks/02_leakage_checks.ipynb`: các hàm kiểm tra và ví dụ trên dữ liệu giả lập. Chạy notebook này không cần dữ liệu OULAD gốc.
- `notebooks/03_leakage_real_data.ipynb`: kiểm tra trên dữ liệu thực, chỉ đọc `data/raw/` và `data/processed/`. Notebook đọc toàn bộ `studentVle.csv`, nên cần đủ bộ dữ liệu gốc và RAM phù hợp; không chạy ETL ghi file.
- `src/benchmark/measure.py`, `src/benchmark/aggregate.py`, `results/benchmark_summary.csv`: đo và tổng hợp benchmark; lược đồ ghi tại `docs/benchmark_schema.md`.
- `src/dashboard/app.py`: hiển thị kết quả Test và benchmark từ CSV đã lưu, không huấn luyện lại mô hình.
- `scripts/rebuild_locked_artifacts.py`: công cụ khôi phục artifact theo hash khóa; chỉ chạy khi chủ động muốn tạo lại artifact, vì script có thể ghi vào `models/` và `dataset/` sau khi đối chiếu thành công.

Chạy kiểm thử từ gốc repository sau khi cài `requirements-modeling.txt` và `requirements-dev.txt`:

```bash
python -m pytest tests -q
```

Để mở dashboard, cài thêm `requirements-dashboard.txt` rồi chạy:

```bash
python -m src.dashboard.app
```

Dashboard đọc `results/model_comparison_test.csv` và `results/benchmark_summary.csv`. Nếu thiếu tệp hoặc hash lock không khớp, ứng dụng hiển thị cảnh báo; báo cáo leakage được lưu trong `results/leakage_report.md` là kết quả lịch sử của PR #19, không thay thế việc kiểm tra lại trên dữ liệu hiện tại.
