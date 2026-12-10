# OULAD Learning Analytics – dự báo rút lui sau ngày 28

## 1. Mục tiêu và quy ước

Dự án dự báo sinh viên có rút lui sau ngày 28 hay không, tại thời điểm đầu ngày 28. Đơn vị quan sát là một lượt đăng ký `(id_student, code_module, code_presentation)`.

- `label_withdrawn = 1`: `Withdrawn`; `0`: `Pass`, `Fail` hoặc `Distinction`.
- Cohort chỉ gồm lượt đăng ký còn học đến đầu ngày 28.
- Hành vi VLE chỉ lấy ngày 0–27.
- Assessment loại `Exam`, bài banked và chỉ giữ lượt nộp có `date_submitted < 28` theo đúng ETL ở `main` (không thêm điều kiện `>= 0`); điểm thiếu được thay bằng 0.
- Imputer, encoder và scaler chỉ fit trên Train; Dev/Test chỉ transform.
- Chia tập theo `id_student`, không để một sinh viên xuất hiện ở nhiều tập.
- `id_student`, `code_presentation`, `final_result`, `date_unregistration`, `label_*` và `split` không được đưa vào X. `code_module` được giữ làm biến ngữ cảnh.

## 2. Cấu trúc dữ liệu

- `data/raw/`: bảy bảng OULAD gốc.
- `data/processed/feature_28d.csv`: bảng feature hiện tại (27,553 lượt đăng ký, 37 cột).
- `data/processed/split.csv`: manifest chia tập theo 24,849 sinh viên.
- `config/columns.yaml`: đặc tả vai trò/kiểu dữ liệu của feature và thứ tự ordinal; OneHotEncoder học nominal categories từ Train.
- `src/etl/`: tạo cohort và feature.
- `src/preprocessing/`: imputation, encoding, scaling.
- `src/models/`: Logistic Regression, K-Means/PCA, Random Forest và XGBoost.
- `src/checks/`: kiểm tra leakage.
- `src/benchmark/`: đo và tổng hợp benchmark.
- `src/dashboard/`: dashboard đọc CSV kết quả đã lưu.
- `results/`: các báo cáo, metrics, benchmark và lock.

Không đưa `data/raw/studentVle.csv` lên Git vì file rất lớn. Dữ liệu gốc và feature đã xử lý cần được giữ nguyên khi chạy các bước chỉ đọc.

## 3. Môi trường

Môi trường đã ghi trong `results/rf_xgb_run_manifest.json` là Python 3.14.8, pandas 3.0.6, scikit-learn 1.9.1, XGBoost 3.4.1 và joblib 1.6.0. Để tái tạo artifact đã khóa, hãy dùng đúng các phiên bản ghi trong manifest/lock.

PowerShell (nếu `conda` chưa được thêm vào PATH, có thể gọi Conda qua Python của Miniconda):

```powershell
conda create -n oulad-model python=3.14.8 -y
conda activate oulad-model
python -m pip install -r requirements-modeling.txt
python -m pip install -r requirements-dashboard.txt
python -m pip install -r requirements-dev.txt
```

Nếu PowerShell không nhận lệnh `conda`, dùng đường dẫn Miniconda trên máy của bạn để chạy `python.exe -m conda` hoặc `conda run -n oulad-model ...`.

## 4. Kiểm thử

Từ thư mục gốc repository:

```powershell
python -m pytest tests -q
```

Các test kiểm tra schema benchmark, leakage rules, VLE cutoff, assessment cutoff/missing score và số lượng 49 feature sau preprocessing.

## 5. Chạy ETL và preprocessing

**Chú ý:** ETL ghi lại các file trong `data/processed/`. Chỉ chạy khi bạn chủ động muốn tạo lại feature và split từ dữ liệu raw.

```powershell
python -m src.etl.build_feature_table
```

Notebook `01_data_preprocessing.ipynb` cũng chạy ETL và fit preprocessing; không bấm Run All nếu chỉ muốn xem kết quả.

## 6. Khôi phục artifact mô hình đã khóa

Trong bản ZIP hiện tại, các artifact chưa đồng bộ:
- `models/preprocessor.joblib` chỉ có 46 transformed features, trong khi source hiện tại và lock yêu cầu 49.
- Hash của `models/preprocessor.joblib` không khớp hai model lock.
- `models/pca.joblib` không có trong ZIP, dù RF/XGBoost lock yêu cầu file này.
- Hash của `rf_xgb_cv_selected.csv`, lock files và kết quả đã lưu cũng không đồng nhất.

Không tự sửa hash trong JSON và không ghi đè artifact gốc để ép kết quả khớp. Script sau sẽ fit candidate từ `feature_28d.csv` (chỉ Train), fit PCA trên 22 cột numeric, rồi chỉ thay thế artifact và tạo `dataset/` nếu cả hai hash khớp chính xác các giá trị đã khóa:

```powershell
python scripts/rebuild_locked_artifacts.py
```

Nếu hash không khớp, script giữ nguyên artifact gốc và để candidate riêng để kiểm tra. Nó không chạy ETL, không huấn luyện classifier và không đánh giá lại Test.

Các script RF/XGBoost trong `src/models/rf_xgb_stage4.py` và `rf_xgb_stage5.py` dùng snapshot `dataset/` gồm `feature_28d.csv`, `split.csv`, `preprocessor.joblib`, `pca.joblib`. Chỉ chạy tiếp khi script khôi phục artifact báo thành công và các lock đã được đối chiếu. `run_test_once()` được thiết kế chỉ chạy một lần; không xóa file Test để chạy lại.

## 7. Dashboard

Cài thêm dependencies:

```powershell
python -m pip install -r requirements-dashboard.txt
```

Chạy:

```powershell
python -m src.dashboard.app
```

Mở `http://127.0.0.1:8050`.

Dashboard đọc:
- `results/model_comparison_test.csv` cho kết quả Test hiện tại.
- `results/benchmark_summary.csv` cho benchmark tổng hợp LR, K-Means, PCA, RF và XGBoost.

`results/model_metrics_legacy_test.csv` và `results/benchmark_summary_legacy.csv` được lưu riêng để bảo toàn lịch sử, không dùng làm nguồn dashboard. `results/model_metrics.csv` giữ metrics Dev từ `main`, không chứa dòng Test. Dashboard cảnh báo nếu `lock_sha256` trong CSV Test không khớp lock file đang có.

## 8. Notebook lịch sử

`notebooks/archive/` chứa notebook điều tra cũ. Một số notebook cũ có đường dẫn Windows hard-code, cell ghi đè mã nguồn, chạy lại ETL hoặc ghi đè artifact. Không chạy notebook archive theo kiểu Run All. Dùng notebook validation mới trong `notebooks/03_leakage_real_data.ipynb` để kiểm tra read-only.
