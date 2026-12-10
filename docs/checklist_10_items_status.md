# Trạng thái checklist 10 vấn đề sau khi đối chiếu ZIP `main`

Ngày rà soát: 10/12/2026

## Kết quả tổng quan

- Đã áp dụng nội dung chuẩn từ ZIP `OULAD_learning_analytics-main.zip` cho các file xung đột.
- Đã ghép hai benchmark summary thành một bảng 16 dòng, 19 cột.
- Đã đồng bộ quy tắc assessment theo đúng mã nguồn `main`.
- Kiểm thử: **15 passed**; toàn bộ code cell trong notebook kiểm tra cú pháp; `compileall` thành công.
- Chưa thể xác nhận Git merge thực tế hoặc `git diff --stat origin/main`, vì ZIP `main` không chứa thư mục `.git`.
- Chưa chạy notebook ETL trên toàn bộ raw `studentVle.csv` (hơn 10 triệu dòng); không ghi đè feature/split hoặc model artifacts.

## Chi tiết từng vấn đề

| STT | Trạng thái | Kết quả |
|---:|---|---|
| 1 | **Đã áp dụng nội dung main; Git merge chưa xác minh** | Đã lấy `.gitignore`, `config/config.py`, `results/model_metrics.csv`, `src/etl/build_feature_table.py`, `cohort_labels.py`, `features_assessment.py`, `make_split.py` từ ZIP main. `src/preprocessing/pipeline.py` được khôi phục từ main (có `OULADPreprocessor` và `load_preprocessor`) rồi bổ sung kiểm tra 33 feature đầu vào/cột cấm. `config/columns.yaml` cũng được đồng bộ main. Không có `.git` nên không thể kiểm tra merge-base hoặc `git diff --stat origin/main`. |
| 2 | **Một phần** | SHA-256 `feature_28d.csv` khớp lock (`d72c4...b8f72`); `split.csv` khớp lock (`1e3d1...8848c5f`). Split trong feature table: Train/Dev/Test = 19.264/4.131/4.158. `model_metrics.csv` lấy lại từ main, chỉ có các dòng Train/Dev, không có dòng Test. `preprocessor.joblib` vẫn sai hash (`d3e755...c3261`, lock yêu cầu `c8684b...d2c6`) và hiện có 46 thay vì 49 feature; `pca.joblib` còn thiếu. Không thay thế artifact gốc. |
| 3 | **Một phần; cần chạy trên máy đủ RAM** | Notebook `03_leakage_real_data.ipynb` gọi trực tiếp ETL VLE/assessment trên raw rồi so sánh với snapshot; cell báo cáo dùng kết quả tính thực, đồng thời kiểm tra hash artifact riêng. Assessment check đã đồng bộ main. Test shuffled-label 10 seed được giữ. Tuy nhiên notebook full raw chưa được chạy; fit mới trên Train không xác nhận artifact đã lưu. |
| 4 | **Đã sửa** | Đã ghép `lr_kmeans_pca_benchmark_summary.csv` và `rf_xgb_benchmark_summary.csv` thành `results/benchmark_summary.csv` (16 dòng, 19 cột; 5 nhóm model). `aggregate.py` hỗ trợ raw schema và schema summary 19 cột; có hàm kiểm tra/ghép hai bảng. Đã xóa các file `*benchmark_runs*.csv`; không còn `benchmark_summary_v2.csv` hoặc `benchmark_summary_test.csv`. |
| 5 | **Đã sửa** | `measure.py` có tham số `calls` và lặp hàm theo số calls; throughput tính trên tổng số hàng qua calls. Docstring nêu rõ RSS lấy process tree, CPU chỉ đo tiến trình Python chính. Không còn import `concurrent.futures.process`. |
| 6 | **Đã sửa; runtime cần cài dependency** | Dashboard đọc `model_comparison_test.csv` và `benchmark_summary.csv`; Overview chọn model tốt nhất theo ROC-AUC và F1, không lấy trung bình. Đã kiểm tra cú pháp. Chưa khởi chạy Dash trong môi trường rà soát vì môi trường này chưa cài package `dash`; `requirements-dashboard.txt` có trong dự án. |
| 7 | **Một phần** | `APPLY_FIXES.md`, `check_notebooks.py` và `04_fix_pr3_benchmark.ipynb` không có trong bản làm việc. Notebook leakage mới đã cập nhật, nhưng `02_logistic_regression.ipynb` và `03_kmeans_pca.ipynb` vẫn tách riêng, chưa gộp thành một notebook ngắn; chưa chạy và lưu output vì các artifact model chưa khớp lock. |
| 8 | **Đã sửa theo main** | `data_dictionary.md`, `README.md` và `data_quality_report.md` được chỉnh theo đúng `features_assessment.py` của main: lọc `date_submitted < cutoff_day` (không thêm điều kiện `>= 0`); điểm thiếu được fill 0 trước khi tính avg/weighted score. `benchmark_schema.md` mô tả bảng summary thống nhất và không phụ thuộc tên file phiên bản cũ. |
| 9 | **Đã sửa** | Test shuffled-label kiểm tra `result["passed"]` và dải AUC gần 0,5; có test nhiều seed. Toàn bộ suite hiện đạt **15 passed**. |
| 10 | **Để PR sau theo yêu cầu** | Chưa bổ sung `environment.yml` và notebook demo. README hiện đã có hướng dẫn cài dependency/chạy dashboard, nhưng chưa có notebook demo riêng. |

## Những việc còn cần làm trước khi gọi là hoàn tất

1. Khôi phục đúng `preprocessor.joblib` và `pca.joblib` từ nguồn artifact gốc; xác minh hash khớp lock. Không sửa hash lock để ép khớp.
2. Chạy notebook `03_leakage_real_data.ipynb` trên máy có đủ RAM để so sánh ETL raw với `feature_28d.csv`; lưu output thực tế.
3. Sau khi artifact được khôi phục, mới gộp/chạy notebook LR + K-Means/PCA và lưu output.
4. Trong repository Git thật, thực hiện merge/rebase với `origin/main`, sau đó xác minh `git diff --stat origin/main` và kiểm tra trạng thái working tree.
5. Cài `requirements-dashboard.txt` và chạy thử dashboard trong môi trường dự án.

**Bảo toàn dữ liệu:** không chạy lại ETL có `save_outputs=True`, không ghi đè `feature_28d.csv`, `split.csv`, `preprocessor.joblib`, `pca.joblib`; không chạy đánh giá Test mới.
