# Leakage Check Report

Báo cáo được tạo tự động từ `run_all_leakage_checks`.

| Check | Status | Detail |
|---|---|---|
| Forbidden feature columns | **PASS** | Cấm final_result, date_unregistration, label_withdrawn, split và mọi label_*. |
| Student split overlap | **PASS** | Một id_student không được xuất hiện ở nhiều split. |
| Temporal cutoff 0-27 | **PASS** | Mọi event dùng tạo feature phải nằm trong ngày 0..27. |
| Assessment rules | **PASS** | Không dùng assessment_type=Exam hoặc is_banked=1. |
| Fit preprocessor on train only | **PASS** | Preprocessor clone chỉ fit trên X_train; dev/test chỉ transform. |
| Shuffled-label ROC-AUC | **PASS** | AUC=0.5498064363672589; AUC nhãn xáo trộn gần 0.5. |

## Summary

- PASS: 6
- FAIL: 0
- SKIP: 0

SKIP có nghĩa là chưa cung cấp dữ liệu để chạy kiểm tra, không phải PASS.
Báo cáo này không thay thế việc rà soát mã ETL tạo `feature_28d`.
