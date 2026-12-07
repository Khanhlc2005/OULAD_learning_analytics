# LR, K-Means và PCA: phương pháp và kết quả

## Phạm vi

Dự báo `label_withdrawn = 1` (rút lui sau ngày 28) cho lượt đăng ký còn học ở đầu ngày 28, bằng thông tin từ ngày 0–27. Fail thuộc lớp 0. Đơn vị quan sát là `(id_student, code_module, code_presentation)`; train/dev/test tách theo `id_student`. Train có 19.264 lượt, dev 4.131, test 4.158.

Phần này gồm Logistic Regression (LR) để dự báo, K-Means và PCA để mô tả dữ liệu. Mọi bước fit chỉ dùng train; dev dùng để chọn tham số và ngưỡng; `random_state=42`; LR dùng `class_weight="balanced"`, không dùng SMOTE.

## Logistic Regression

LR dùng 33 cột gốc, qua nhánh `linear` của preprocessor thành 49 feature; phạt L2. Chọn `C ∈ {0,01; 0,1; 1; 10}` theo F1 dev ở ngưỡng 0,5, rồi chọn ngưỡng F1 từ 0,1 đến 0,9, bước 0,05. Kết quả là `C=0,1`, ngưỡng `0,55`, được khóa trước khi đánh giá test.

| C (ngưỡng 0,5) | F1 dev | ROC-AUC | PR-AUC |
| ---: | ---: | ---: | ---: |
| 0,01 | 0,3971 | 0,6971 | 0,3646 |
| 0,1 | 0,4004 | 0,6986 | 0,3703 |
| 1 | 0,4004 | 0,6992 | 0,3764 |
| 10 | 0,4002 | 0,6994 | 0,3776 |

Nguồn: `results/lr_dev_c_grid_current.csv` (bản dùng để khóa). F1 của bốn giá trị C gần như bằng nhau.

| Dữ liệu | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev, lúc khóa | 0,3325 | 0,5166 | 0,4046 | 0,6986 | 0,3703 | 2.601 | 779 | 363 | 388 |
| Dev, chạy lại | 0,3322 | 0,5153 | 0,4040 | 0,6987 | 0,3702 | 2.602 | 778 | 364 | 387 |
| Test (một lần) | 0,3449 | 0,5044 | 0,4097 | 0,7003 | 0,3576 | 2.609 | 758 | 392 | 399 |

Nguồn: `results/lr_dev_selected_current.csv`, `results/model_metrics.csv` (dòng `logistic_regression_tuned_C0.1`), `results/lr_test_metrics_current.csv`.

Lần chạy lại dùng cùng dữ liệu (khớp hash) nhưng lệch một mẫu ở ma trận nhầm lẫn dev; nguyên nhân chưa được xác định. Cấu hình được chọn không đổi. Hai dòng `C=1` cũ trong `model_metrics.csv` được giữ làm lịch sử, không phải kết quả hiện tại.

## K-Means

K-Means fit trên 22 cột số đã chuẩn hóa của train, không dùng cờ 0/1 và không dùng nhãn. Thử K từ 2 đến 8 (`n_init=10`); silhouette tính trên mẫu 5.000 dòng.

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inertia | 288.073 | 236.708 | 203.271 | 184.001 | 173.364 | 164.513 | 157.232 |
| Silhouette | 0,378 | 0,302 | 0,224 | 0,221 | 0,192 | 0,192 | 0,194 |

Nguồn: `notebooks/03_kmeans_pca.ipynb`; dòng K=3 có trong `results/model_metrics.csv`.

Chọn K=3 dựa trên elbow, silhouette còn khá. K=2 có silhouette cao nhất.

### Mô tả cụm

| Cụm | Số lượt train | Click TB | Ngày hoạt động TB | Bài đã nộp TB | Điểm TB | Mô tả |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 4.144 | 198,7 | 8,5 | 0,02 | 0,1 | Có vào học nhưng gần như chưa nộp bài |
| 1 | 1.909 | 5,3 | 0,8 | 0,18 | 11,4 | Gần như không hoạt động |
| 2 | 13.211 | 339,2 | 12,7 | 1,05 | 73,4 | Hoạt động đều |

Nguồn: `results/cluster_summary.csv`.

### Tách Fail và Withdrawn

`final_result` chỉ dùng để thống kê sau khi phân cụm.

| Cụm | Withdrawn train | Fail train | Pass train | Distinction train | Withdrawn dev | Fail dev |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 19,6% | 27,0% | 41,9% | 11,5% | 18,8% | 27,3% |
| 1 | 23,9% | 50,4% | 21,9% | 3,8% | 21,9% | 50,0% |
| 2 | 17,5% | 21,6% | 49,4% | 11,5% | 17,5% | 22,2% |

Nguồn: `results/cluster_summary.csv`.

Cụm tách Fail rõ hơn Withdrawn: tỷ lệ Fail chênh từ 21,6% đến 50,4%, còn Withdrawn chỉ từ 17,5% đến 23,9% (trung bình train 18,6%). Cụm 1 chỉ chứa khoảng 12,7% số lượt Withdrawn của train, trong khi cụm 2 hoạt động đều chứa khoảng 64,6%. Vì vậy cụm mô tả mức độ hoạt động, không dùng được để nhận diện người sẽ rút lui.

## PCA

PCA fit trên cùng 22 cột số của train. 11 thành phần giữ 95,4% phương sai; tiêu chí eigenvalue > 1 chỉ cho 4 thành phần. `models/pca.joblib` có 22 cột trùng tên và thứ tự với ma trận dùng để fit.

| Thành phần | Tỷ lệ phương sai | Tích lũy | Cột có trọng số lớn |
| --- | ---: | ---: | --- |
| PC1 | 49,2% | 49,2% | `total_clicks`, `active_days`, `n_distinct_sites`, `longest_gap_days` (âm) |
| PC2 | 12,7% | 61,9% | `n_assess_due`, `n_assess_submitted`, `assess_submit_rate`, `avg_score` |
| PC3 | 7,5% | 69,3% | `click_trend` |
| PC4 | 5,3% | 74,6% | `num_of_prev_attempts`, `studied_credits` |
| PC1–PC11 | | 95,4% | |

Nguồn: `notebooks/03_kmeans_pca.ipynb`, `results/pca_scree.png`.

PC1 phản ánh mức độ hoạt động chung, PC2 phản ánh bài đánh giá. LR đã khóa không dùng PCA.

## Độ nhạy cửa sổ 14/28/56 ngày (chỉ dev)

Ba cửa sổ dùng cùng cohort cố định 26.532 lượt và `split_s.csv`. Mỗi cửa sổ fit preprocessor trên train riêng rồi chọn C và ngưỡng theo quy tắc trên. Train có 18.552 lượt, dev 3.980, tỷ lệ dương dev 14,97%.

| Cửa sổ | Feature | C | Ngưỡng | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 ngày | 47 | 1 | 0,50 | 0,2166 | 0,5990 | 0,3182 | 0,6516 | 0,2369 |
| 28 ngày | 49 | 0,01 | 0,50 | 0,2355 | 0,5839 | 0,3356 | 0,6684 | 0,2547 |
| 56 ngày | 53 | 0,1 | 0,50 | 0,2588 | 0,6141 | 0,3642 | 0,7063 | 0,2796 |

Nguồn: `results/lr_window_sensitivity_dev.csv`, `results/lr_window_sensitivity_dev.png`.

Cửa sổ dài hơn cho F1, ROC-AUC và PR-AUC cao hơn; 56 ngày tốt nhất. Chọn 28 ngày là đánh đổi giữa cảnh báo sớm và chất lượng dự báo, không phải vì 28 ngày cho chỉ số cao nhất. `split_s.csv` và cohort khác dữ liệu chính, nên bảng này chỉ dùng để giải thích lựa chọn, không so với kết quả dev/test chính.

## Kiểm tra theo thời gian 2013→2014

Fit trên 8.332 lượt train 2013 (2013B, 2013J), đánh giá trên 2.380 lượt test 2014 (2014B, 2014J), tỷ lệ dương 20,55%. Preprocessor fit lại chỉ trên 2013 (48 feature); giữ `C=0,1` và ngưỡng 0,55. Chạy một lần.

| Mô hình | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 0,3401 | 0,4806 | 0,3983 | 0,6648 | 0,3242 |
| RF | 0,3173 | 0,5133 | 0,3922 | 0,6741 | 0,3423 |
| XGBoost | 0,3224 | 0,5440 | 0,4049 | 0,6582 | 0,3494 |

Nguồn: `results/lr_temporal_2013_to_2014.csv`, `results/rf_xgb_temporal_2013_to_2014.csv`.

Module `CCC` có 496 lượt trong test 2014 nhưng không có trong train 2013, được mã hóa thành vector toàn 0. Kết quả trộn cả thay đổi môn học và thay đổi theo năm. Không dùng phép kiểm tra này để chỉnh mô hình.

## Benchmark

Máy đo: Intel i5-12450H (12 luồng), RAM 7,38 GiB khả dụng, Linux, Python 3.14.7, scikit-learn 1.9.1, numpy 2.5.4. Mỗi stage đo 3 lượt, giới hạn một luồng BLAS/OpenMP. Fit trên train, suy luận trên dev. Để đủ thời gian đo, các stage suy luận lặp 500 batch và fit PCA lặp 200 lần; thời gian là tổng của cả vòng lặp.

Bảng ghi trung vị [min–max].

| Mô hình | Stage | Số lần gọi | Thời gian (s) | CPU (% một lõi) | RSS đỉnh (MiB) | Throughput (dòng/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LR | read_validate | 1 | 0,078 [0,078–0,081] | 99 [90–103] | 294 [254–316] | 353.426 [341.747–354.078] |
| LR | transform | 1 | 0,057 [0,051–0,070] | 117 [100–124] | 305 [275–306] | 413.070 [334.370–454.741] |
| LR | fit | 1 | 0,131 [0,123–0,135] | 99 [96–106] | 296 [267–298] | 146.917 [142.616–156.619] |
| LR | infer | 500 | 0,088 [0,087–0,089] | 102 [102–103] | 296 [267–298] | 23.489.462 [23.343.741–23.643.555] |
| K-Means K=3 | fit | 1 | 0,094 [0,094–0,106] | 107 [104–107] | 293 [274–298] | 205.093 [182.336–205.267] |
| K-Means K=3 | predict | 500 | 0,102 [0,101–0,102] | 98 [98–99] | 293 [271–298] | 20.285.459 [20.228.197–20.364.984] |
| PCA 11 | fit | 200 | 0,187 [0,185–0,188] | 101 [101–103] | 293 [272–298] | 20.569.939 [20.460.616–20.873.583] |
| PCA 11 | transform | 500 | 0,091 [0,089–0,091] | 99 [99–102] | 293 [272–298] | 22.769.016 [22.758.589–23.300.656] |

Nguồn: `results/lr_kmeans_pca_benchmark_summary.csv` (từng lượt: `results/lr_kmeans_pca_benchmark_runs.csv`).

Không stage nào hết RAM. RSS là của cả tiến trình Jupyter, không phải RAM tăng thêm của riêng mô hình. Số đo phụ thuộc máy và tải hệ thống. Không so trực tiếp với benchmark RF/XGBoost nếu hai lần đo khác máy, môi trường hoặc số lần lặp.

## So sánh ba mô hình trên cùng test

Cùng 4.158 lượt test, tỷ lệ dương 19,02%, ngưỡng đã chọn trên dev.

| Mô hình | Ngưỡng | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | 0,55 | 0,3449 | 0,5044 | 0,4097 | 0,7003 | 0,3576 | 2.609 | 758 | 392 | 399 |
| RF | 0,46 | 0,3559 | 0,5057 | 0,4178 | 0,6960 | 0,3705 | 2.643 | 724 | 391 | 400 |
| XGBoost | 0,49 | 0,3242 | 0,5992 | 0,4208 | 0,7060 | 0,3766 | 2.379 | 988 | 317 | 474 |

Nguồn: `results/model_comparison_test.csv`.

XGBoost có recall, F1, ROC-AUC và PR-AUC cao nhất nhưng nhiều FP nhất. RF có precision cao nhất. LR có F1 và PR-AUC thấp nhất, nhưng F1 chỉ kém XGBoost 0,011.

## Kết luận

- LR là mốc tuyến tính đơn giản, cho kết quả gần RF và XGBoost trên cùng test. Precision khoảng 0,34 nghĩa là phần lớn cảnh báo là cảnh báo sai.
- K-Means K=3 tách được mức độ hoạt động và liên quan rõ tới Fail, nhưng tách Withdrawn yếu.
- PCA giảm 22 cột số còn 11 thành phần, giữ 95,4% phương sai.
- Thêm dữ liệu (cửa sổ dài hơn) cải thiện LR trên dev, đổi lại cảnh báo muộn hơn.

## Hạn chế

- Chỉ đánh giá trên OULAD, một cách chia train/dev/test và các lưới tham số đã nêu.
- C và ngưỡng chọn trên cùng dev nên chỉ số dev có thể lạc quan.
- Chênh lệch giữa ba mô hình nhỏ, đo trên một test split; chưa đủ để khẳng định thứ hạng ổn định.
- K-Means chọn K theo cảm quan elbow kết hợp silhouette; silhouette 0,30 cho thấy cụm không tách biệt mạnh.
- Phân tích cửa sổ chỉ trên dev; phép kiểm tra năm chỉ trên một tập con của test.
