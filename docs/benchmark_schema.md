# Benchmark và kết quả mô hình

## 1. Kết quả Test đã lưu

`results/model_comparison_test.csv` là bảng gộp ba dòng kết quả Test của Logistic Regression, Random Forest và XGBoost. Các dòng dùng cùng split Test 4.158 lượt đăng ký và 49 transformed features.

`results/model_metrics.csv` giữ các metrics Dev của nhánh `main`; không thêm dòng Test vào file này. Bản Test lịch sử 4.142 mẫu/model được bảo toàn riêng trong `results/model_metrics_legacy_test.csv`.

## 2. Benchmark summary thống nhất

`results/benchmark_summary.csv` là bảng tổng hợp 16 dòng, được ghép từ hai nguồn:

- `results/lr_kmeans_pca_benchmark_summary.csv`: Logistic Regression, K-Means và PCA.
- `results/rf_xgb_benchmark_summary.csv`: Random Forest và XGBoost.

Hai nguồn có cùng schema 19 cột:
`model, config, branch, stage, runs, rows, calls, wall_median_s, wall_min_s, wall_max_s, cpu_median_percent, cpu_min_percent, cpu_max_percent, peak_rss_median_mb, peak_rss_min_mb, peak_rss_max_mb, throughput_median_rows_s, throughput_min_rows_s, throughput_max_rows_s`.

`src/benchmark/aggregate.py` hỗ trợ cả schema raw run cũ (`time_seconds`) và schema summary đã chuẩn hóa. Hàm `combine_benchmark_summaries()` kiểm tra hai bảng có cùng schema, loại trùng khóa model/config/branch/stage và ghép dòng; không tính median lần hai từ các giá trị median đã có.

`calls` là số lần hàm được gọi trong một lần đo. `throughput_*_rows_s` được tính theo tổng số hàng xử lý qua tất cả calls chia cho tổng wall time.

## 3. Quy tắc đo tài nguyên

- `wall_*_s`: thời gian thực của toàn bộ batch calls.
- `cpu_*_percent`: CPU time của tiến trình Python chính chia cho wall time; không bao gồm tiến trình con.
- `peak_rss_*_mb`: RSS của tiến trình Python và các tiến trình con đang tồn tại tại thời điểm lấy mẫu.
- Sampling RAM mỗi 10 ms; hàm rất ngắn có thể làm số đo CPU/RAM dao động.

Các file `*benchmark_runs*.csv`, `benchmark_summary_v2.csv` và `benchmark_summary_test.csv` không được dùng làm nguồn dashboard. Dashboard đọc duy nhất `results/benchmark_summary.csv`.

## 4. Cảnh báo về tính toàn vẹn artifact

- Hash `models/preprocessor.joblib` trong ZIP chưa khớp hash ghi trong `lr_model_lock_current.json` và `rf_xgb_model_lock.json`.
- Artifact preprocessor hiện có 46 transformed features, trong khi lock yêu cầu 49.
- `models/pca.joblib` không có trong ZIP dù RF/XGBoost lock yêu cầu hash của file này.
- Hash của `rf_xgb_cv_selected.csv`, hai lock file và các kết quả Test/benchmark không đồng nhất với các hash được lưu trong manifest.

Vì vậy, các CSV kết quả Test và benchmark được giữ nguyên như kết quả đã lưu, nhưng không thể xác minh lại chúng bằng toàn bộ artifact hiện có. Không sửa hash trong lock/manifest để ép chúng khớp; cần khôi phục đúng artifact và lock revision gốc hoặc chạy lại quy trình chọn mô hình trên Train/Dev rồi mới đánh giá Test theo quy trình được nhóm phê duyệt.
