# Tiến độ mô hình OULAD

Cập nhật: 07/12/2026.

## Đã hoàn thành

- Bước 1: RF và XGBoost baseline dùng cùng 33 cột đầu vào từ `feature_28d.csv` và nhánh `tree` của preprocessor chung; đánh giá trên dev, giữ test cho lần đánh giá cuối.
- Bước 2: Tạo 5 fold `StratifiedGroupKFold` từ train, nhóm theo `id_student`, seed 42. Có 19.264 lượt đăng ký và 17.394 sinh viên train; mỗi lượt đăng ký và mỗi sinh viên thuộc đúng một validation fold. Không có sinh viên giao giữa train và validation trong từng fold. Tỷ lệ nhãn dương validation khoảng 18,58–18,61%.
- Bước 3: Thử 3 cấu hình RF và 3 cấu hình XGBoost qua 5 fold (30 lượt fit). Mỗi fold fit lại preprocessor `tree` trên fold-train; trọng số lớp tính từ fold-train. Chọn theo PR-AUC trung bình: `rf_leaf5_200` đạt 0,3734; `xgb_depth4_200` đạt 0,3756. Chênh lệch XGBoost so với baseline 0,3752 rất nhỏ; lựa chọn còn cần kiểm tra trên dev. Không dùng test.
- Bước 4: Xác thực `pca.joblib` (22 cột số đúng thứ tự, 11 thành phần, 95,43% phương sai), so sánh gốc/PCA trên dev và ablation riêng với ba trường hợp: đầy đủ cột gốc, chỉ nhân khẩu học, chỉ hành vi. Cả hai mô hình chọn nhánh gốc; ngưỡng F1 trên dev: RF 0,46, XGBoost 0,49. Đã ghi khóa cấu hình và bản nháp phương pháp/kết quả trước khi đánh giá test.
- Bước 5: Xác minh hash và đánh giá test chính một lần trên 4.158 lượt (RF F1 0,4178, PR-AUC 0,3705; XGBoost F1 0,4208, PR-AUC 0,3766). Kiểm tra phụ 2013 train → 2014 test, fit lại preprocessor trên 2013; benchmark RF/XGBoost mỗi stage ba lượt với thời gian, CPU, RSS và throughput. Hoàn thiện notebook, báo cáo, nội dung slide và hướng dẫn README.
- Bước 6: Giữ nguyên kết quả test RF/XGBoost; chọn lại LR trên train/dev hiện tại (C=0,1, ngưỡng 0,55), khóa hash trước khi đánh giá LR test một lần. Đã lập bảng so sánh ba mô hình trên cùng 4.158 lượt test và cùng định nghĩa Withdrawn sau ngày 28. LR F1 0,4097, PR-AUC 0,3576.
- Bước 7: Xác minh kết quả 2013 train → 2014 test đã chạy bằng đúng cấu hình/nhánh/ngưỡng khóa. Kiểm tra 24 lượt benchmark (RF/XGBoost × 4 stage × 3 lượt), thêm tên cấu hình và min/max cho CPU, RSS, throughput vào bảng tổng hợp từ số đo đã lưu. Không chạy lại test hoặc phép kiểm tra năm; không dùng các kết quả này để chỉnh mô hình.
- Bước 8: Tạo importance cho cấu hình đã khóa từ train, gộp one-hot theo cột gốc; hoàn thiện notebook, bảng kết quả, README, báo cáo/slide và manifest có hash cùng phiên bản thư viện. Kiểm tra chạy lại notebook từ bản sao sạch của repository và bốn tệp dataset.

## Tệp đầu ra bước 2

- `src/models/group_cv.py`: hàm tạo fold và kiểm tra tính hợp lệ.
- `dataset/train_cv_folds.csv`: phân fold theo sinh viên, chỉ lưu cục bộ vì `dataset/` được Git bỏ qua.
- `results/train_cv_fold_summary.csv`: thống kê tổng hợp của 5 fold.
- `notebooks/04_random_forest_xgboost.ipynb`: phần trình bày và chạy bước 2.

## Tệp đầu ra bước 3

- `src/models/cv_rf_xgb.py`: chạy CV và chọn cấu hình theo PR-AUC.
- `results/rf_xgb_cv_folds.csv`: metric từng lượt fit.
- `results/rf_xgb_cv_summary.csv`: trung bình và độ lệch chuẩn theo cấu hình.
- `results/rf_xgb_cv_selected.csv`: cấu hình đứng đầu của từng mô hình.

## Tệp đầu ra bước 4

- `src/models/rf_xgb_stage4.py`: so sánh PCA/ablation, chọn ngưỡng và khóa cấu hình.
- `results/rf_xgb_dev_options.csv`, `results/rf_xgb_dev_thresholds.csv`, `results/rf_xgb_dev_selected.csv`: kết quả dev.
- `results/rf_xgb_model_lock.json`: cấu hình, ngưỡng và hash dữ liệu/artifact trước test.
- `docs/report/rf_xgb_methods_results.md`: bản nháp phương pháp và kết quả.

## Tệp đầu ra bước 5

- `src/models/rf_xgb_stage5.py`: đánh giá test một lần, kiểm tra năm, benchmark.
- `results/rf_xgb_test_metrics.csv`, `results/rf_xgb_temporal_2013_to_2014.csv`: metric cuối và kiểm tra phụ.
- `results/rf_xgb_benchmark_runs.csv`, `results/rf_xgb_benchmark_summary.csv`: 24 lượt đo theo stage và tổng hợp.
- `docs/report/rf_xgb_methods_results.md`, `docs/slides/rf_xgb_slides.md`: báo cáo và nội dung slide RF/XGBoost.

- Làm rõ bảng ablation: tách riêng khỏi bảng gốc/PCA, đổi nhãn `combined` thành `full_original`; số liệu và khóa test không đổi.

## Tệp đầu ra bước 6

- `src/models/lr_test_comparison.py`: chọn C/ngưỡng LR trên train/dev hiện tại, khóa trước test, đánh giá LR test một lần và ghép bảng so sánh.
- `results/lr_dev_c_grid_current.csv`, `results/lr_dev_thresholds_current.csv`, `results/lr_dev_selected_current.csv`, `results/lr_model_lock_current.json`: bằng chứng lựa chọn LR trước test.
- `results/lr_test_metrics_current.csv`, `results/model_comparison_test.csv`: metric LR và bảng ba mô hình cùng test.
- `docs/report/rf_xgb_methods_results.md`: bổ sung phương pháp và diễn giải so sánh cuối.

## Tệp đầu ra bước 7

- `results/rf_xgb_temporal_2013_to_2014.csv`: kết quả kiểm tra năm theo cấu hình khóa, giữ nguyên.
- `results/rf_xgb_benchmark_runs.csv`: 24 lượt đo có tên cấu hình/nhánh.
- `results/rf_xgb_benchmark_summary.csv`: trung vị và min/max cho thời gian, CPU, RSS, throughput.
- `src/models/rf_xgb_stage5.py`: hàm xác minh và tổng hợp lại kết quả benchmark đã có mà không fit mô hình.
- `docs/report/rf_xgb_methods_results.md`: diễn giải bảng thời gian và benchmark.

## Tệp đầu ra bước 8

- `src/models/rf_xgb_handoff.py`: importance train-only và manifest môi trường.
- `results/rf_xgb_locked_importance_encoded.csv`, `results/rf_xgb_locked_importance_raw.csv`: importance 49 feature mã hóa và 33 cột gốc của mô hình khóa.
- `results/rf_xgb_run_manifest.json`, `requirements-modeling.txt`: phiên bản, hash và phụ thuộc chạy lại.
- `notebooks/04_random_forest_xgboost.ipynb`, `README.md`, `docs/report/rf_xgb_methods_results.md`, `docs/slides/rf_xgb_slides.md`: bàn giao notebook và tài liệu.

## Tuần 5: LR, K-Means, PCA (07/12/2026)

- Đồng bộ notebook LR với bản khóa (C=0,1; ngưỡng 0,55); thêm dòng LR dev và K-Means K=3 vào `results/model_metrics.csv`. Hàm ghi metric bỏ qua dòng đã có cùng model và split.
- Kiểm tra độ nhạy cửa sổ 14/28/56 ngày trên dev: F1 0,318 / 0,336 / 0,364.
- Kiểm tra 2013 train → 2014 test cho LR, chạy một lần: F1 0,3983, PR-AUC 0,3242.
- Benchmark LR, K-Means, PCA (notebook 05); chạy lại notebook K-Means/PCA và xác nhận thứ tự 22 cột của `pca.joblib`.
- Thêm `docs/report/lr_kmeans_pca_methods_results.md`, cập nhật README.
- Đổi đường dẫn dữ liệu của mã LR/RF/XGBoost: CSV ở `data/processed/`, file `.joblib` ở `models/` (thay cho `dataset/` nhắc ở các bước trên).

## Cần phối hợp với nhóm

- Đã rà soát LR: metric dev cũ trong `results/model_metrics.csv` được giữ làm lịch sử; chạy lại cấu hình khóa lệch một mẫu trên dev (F1 0,4040 so với 0,4046).
- Nội dung slide RF/XGBoost đã chuẩn bị riêng; cần nhập vào bộ slide chung của nhóm.


## Bổ sung đánh giá hai nhãn cho ba cửa sổ 14/28/56 ngày

- Tạo và chạy toàn bộ `notebooks/05_rf_xgb_three_windows_class_metrics.ipynb`; giữ nguyên notebook 04 và các kết quả cũ.
- Fit lại RF/XGBoost trên train của từng cửa sổ bằng tham số và ngưỡng đã khóa; xuất precision, recall, F1 cho nhãn 0/1 và macro/weighted trên train/dev/test.
- Kết quả riêng ở `results/rf_xgb_three_windows_class_metrics/`: năm CSV và 15 hình, gồm ma trận nhầm lẫn cho từng tập. Các chỉ số lớp rút lui trên dev/test khớp số liệu đã lưu đến sai số dưới 1e-10.
- Lưu ý khi diễn giải: điểm train là in-sample; test đã dùng ở thí nghiệm trước; dữ liệu 14/56 dùng cohort ngày 56, còn 28 dùng cohort khác.

## Tích hợp chọn lọc đóng góp mới từ PR #19

- Tạo nhánh riêng từ `main`, giữ nguyên toàn bộ file mà PR #19 đã xóa, đặc biệt các notebook và kết quả RF/XGBoost 14/28/56 ngày cùng phần LR/K-Means/PCA của thành viên khác.
- Lấy lại dashboard, leakage checks, notebook kiểm tra, benchmark utilities, tài liệu, kết quả tổng hợp và bộ test mới. Bổ sung đúng các sửa đổi hỗ trợ cho VLE cutoff, kiểm tra đầu vào preprocessor và notebook tiền xử lý.
- Kiểm thử trong nhánh tích hợp: 15/15 test đạt; notebook demo leakage trên dữ liệu giả lập chạy hết. Chưa chạy notebook leakage trên raw OULAD hoặc mở dashboard vì môi trường kiểm thử chưa có dữ liệu raw và gói Dash/Plotly.
