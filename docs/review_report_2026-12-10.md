# Báo cáo rà soát dự án OULAD – 10/12/2026

## 1. Phạm vi rà soát

Đã đọc ZIP `oulad.zip` (283 mục, khoảng 48.2 MB nén; 481.8 MB dữ liệu giải nén). ZIP có đủ 7 bảng raw OULAD, feature/split đã xử lý, source Python, notebooks, tests, model artifacts, results và docs.

Không chạy lại ETL toàn bộ, không huấn luyện lại classifier, không đánh giá lại tập Test và không ghi đè các artifact/CSV kết quả đã có.

## 2. Tình trạng dữ liệu hiện tại

| Hạng mục | Kết quả |
|---|---:|
| `feature_28d.csv` | 27,553 dòng × 37 cột |
| `split.csv` | 24,849 sinh viên duy nhất |
| Train / Dev / Test trong feature table | 19,264 / 4,131 / 4,158 dòng |
| Train / Dev / Test trong split manifest | 17,394 / 3,727 / 3,728 sinh viên |
| Khóa lượt đăng ký bị trùng | 0 |
| Nhãn bị thiếu | 0 |
| Raw feature theo lock | 33 |

Phân biệt số lượt đăng ký và số sinh viên là cần thiết: một sinh viên có thể có nhiều lượt đăng ký nhưng chỉ được gán vào một split.

Hash của `feature_28d.csv` và `split.csv` khớp các hash đầu vào ghi trong LR/RF/XGBoost locks.

## 3. Lỗi và điểm không nhất quán quan trọng tìm thấy

### 3.1. Preprocessor đã lưu không khớp source/lock

- `models/preprocessor.joblib` hiện có 46 transformed features, trong khi source `pipeline.py` và lock yêu cầu 49.
- Ba cột count bị thiếu trong artifact cũ: `total_clicks`, `active_days`, `clicks_per_active_day`.
- Artifact được lưu bằng scikit-learn 1.7.2; lock ghi scikit-learn 1.9.1.
- Hash thực tế: `d3e755b0240c57f8392a35ab00e3ad101a5501a3584633c4d00f7fd3ce4c3261`.
- Hash mong đợi trong lock: `c8684b1ad97677ac7e2f87e84f1d37adf255fc582ffaa34e0cae8c2a08b5d2c6`.
- Artifact cũ không có wrapper `linear`/`tree`, nên loader mới không thể dùng nó.

### 3.2. PCA artifact bị thiếu

`models/pca.joblib` không có trong ZIP, trong khi RF/XGBoost lock yêu cầu hash:

`45be9d9c1495883b6ef166c3d0bef74088fa34e476bef868bb169204b91195e0`.

### 3.3. Lock, CV và kết quả không cùng revision

- Hash hiện tại của `rf_xgb_model_lock.json`: `159dde7f4f3ae43807c91daa1b912fb36da7269bffaadd37a3add5420ceca2f6`.
- `rf_xgb_test_metrics.csv` và `rf_xgb_benchmark_runs.csv` ghi lock hash `7266afce52c23572f5677e5df5cddd4b525bc0dc155347b8c3dfa3f8c2fba4fc`.
- `rf_xgb_run_manifest.json` cũng ghi lock hash `7266...`, không phải hash hiện tại.
- Hash hiện tại của `rf_xgb_cv_selected.csv`: `983b41f56284c4b9deee86137b3863c1003d4cde0f3e394da486acc02f54f753`; lock yêu cầu `b95b7c9d153d119ebbdfe4beca6aec28477eb203a68de9564f22e54df779fb1c`.
- Hash của `lr_model_lock_current.json` hiện tại không khớp `lock_sha256` được ghi trong `lr_test_metrics_current.csv`.
- Các hash kết quả được ghi trong `rf_xgb_run_manifest.json` cũng không khớp các CSV kết quả hiện tại.

Do đó, các bảng metrics/benchmark được giữ lại như kết quả đã lưu, nhưng không thể xác minh đầy đủ chúng bằng artifact và lock files trong ZIP. Không nên sửa thủ công các hash để ép khớp.

### 3.4. Một số CSV kết quả là dữ liệu cũ

- Bản cũ `model_metrics.csv` có tổng 4,142 mẫu Test mỗi model; các dòng này đã được chuyển sang `model_metrics_legacy_test.csv`, file hoạt động `model_metrics.csv` không còn dòng Test cũ.
- Test hiện tại có 4,158 lượt đăng ký; `model_comparison_test.csv` có tổng 4,158 mỗi model.
- `benchmark_runs_v2.csv` từng dùng 4,147 mẫu ở stage inference, không khớp test hiện tại; file lịch sử đã được xóa khỏi gói làm việc theo checklist.

Dashboard hiện đọc `model_comparison_test.csv` và `benchmark_summary.csv`; summary benchmark được ghép từ hai bảng LR/K-Means/PCA và RF/XGBoost có cùng schema 19 cột.

## 4. Các chỉnh sửa đã thực hiện

1. `config/columns.yaml` bổ sung danh sách category nominal cố định cho module, gender, region và disability.
2. `src/preprocessing/pipeline.py` dùng category cố định để số lượng/thứ tự one-hot ổn định; kiểm tra đủ 33 raw features và từ chối ID/label/split trong X; loader báo lỗi rõ ràng với artifact cũ.
3. `src/etl/features_vle.py` sửa cách tính số tuần để vẫn bao gồm tuần cuối chưa đủ 7 ngày khi cutoff không chia hết cho 7.
4. `src/checks/leakage_checks.py` bổ sung kiểm tra ID không được dùng làm feature, bảng rỗng, assessment due date và submission window.
5. `tests/test_leakage_checks.py` sửa shuffled-label test để thực sự assert AUC gần 0.5.
6. Bổ sung `tests/test_etl_features.py` và `tests/test_preprocessing_pipeline.py`.
7. `src/models/train_lr.py` và `src/models/train_kmeans.py` chuyển sang dùng wrapper preprocessing chung; kiểm tra split manifest và feature columns.
8. `src/benchmark/measure.py` sửa mô tả CPU/RAM cho khớp cách đo thực tế: RSS gồm process tree, CPU chỉ tính process Python hiện tại.
9. `src/dashboard/app.py` chuyển sang đọc `model_comparison_test.csv` và `rf_xgb_benchmark_summary.csv`; tính model tốt nhất theo từng metric và cảnh báo khi lock hash không khớp.
10. Bổ sung `requirements-dashboard.txt`, `requirements-dev.txt` và script `scripts/rebuild_locked_artifacts.py`; dashboard dùng `benchmark_summary.csv` thống nhất. Script chỉ thay artifact nếu hash candidate khớp chính xác hash lock.
11. Cập nhật README, benchmark schema và data quality report để loại bỏ mô tả cũ về score thiếu/negative submission day.
12. Notebook leakage cũ có đường dẫn máy cũ và cell xử lý không an toàn đã chuyển vào `notebooks/archive/`. Notebook validation mới là read-only; notebook preprocessing đã được sửa để chỉ truyền feature/context của Train vào preprocessor.

## 5. Kiểm thử đã chạy

- Compile 49 file Python source: không có lỗi cú pháp.
- Compile code cells trong 8 notebook đang hoạt động: không có lỗi cú pháp.
- `python -m pytest tests -q`: **14 passed** sau các chỉnh sửa bổ sung.
- Notebook `03_leakage_real_data.ipynb` đã được chỉnh để gọi trực tiếp các hàm ETL trên raw và so sánh với snapshot; notebook **chưa được chạy sau chỉnh sửa và không có outputs lưu trong ZIP**. Không xem đây là bằng chứng ETL đã khớp snapshot cho đến khi chạy thành công trên máy có đủ RAM.

Các kiểm thử chạy trong môi trường rà soát Python 3.13.5 / pandas 2.2.3 / scikit-learn 1.8.0, không phải môi trường lock Python 3.14.8 / pandas 3.0.6 / scikit-learn 1.9.1.

## 6. Việc còn cần làm trước khi chạy lại RF/XGBoost đã khóa

1. Tạo môi trường đúng phiên bản ghi trong manifest.
2. Chạy `python scripts/rebuild_locked_artifacts.py`.
3. Chỉ khi script báo hash preprocessor và PCA khớp, mới sử dụng snapshot `dataset/`.
4. Đối chiếu lại lock file và CV file với revision đã sinh ra kết quả Test. Không chạy lại `run_test_once()` hoặc xóa kết quả Test cũ để thử lại.
5. Nếu không khôi phục được đúng lock revision gốc, nhóm cần quyết định một quy trình chọn mô hình mới trên Train/Dev và chỉ đánh giá Test sau khi đã chốt cấu hình.

**Kết luận:** source code và test đã được cải thiện, nhưng ZIP ban đầu thiếu artifact PCA và có preprocessor/lock/results không đồng bộ. Vì vậy chưa thể tuyên bố toàn bộ pipeline mô hình đã được khôi phục và tái lập hoàn toàn.


Đối chiếu đầy đủ 10 mục và các giới hạn xác minh được ghi tại `docs/checklist_10_items_status.md`.

Các chỉnh sửa tiếp theo theo checklist (calls, shuffled-label nhiều seed, notebook ETL read-only, dọn CSV cũ) được ghi trong `docs/checklist_10_items_status.md`.
