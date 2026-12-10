# OULAD Data Dictionary

## 1. Phạm vi và quy ước đọc dữ liệu

OULAD gồm 7 bảng CSV. Các cột ngày là số nguyên biểu diễn số ngày tương đối kể từ ngày bắt đầu một module-presentation; chúng không phải chuỗi ngày lịch.

**Quy tắc đọc CSV thống nhất:** ký tự `?` biểu diễn giá trị thiếu. Khi đọc bằng pandas, dùng:

```python
df = pd.read_csv(path, na_values=["?"])
```

Không được tự động thay `date_unregistration` thiếu bằng 0. Giá trị thiếu ở cột này thường biểu thị sinh viên không có ngày hủy đăng ký được ghi nhận.

Các kiểu dữ liệu bên dưới là kiểu khuyến nghị sau khi parse; CSV gốc có thể được pandas đọc thành `object` nếu chưa khai báo kiểu hoặc còn `?`.

## 2. Quy mô dữ liệu

| Bảng | Số dòng | Số cột | Ghi chú |
|---|---:|---:|---|
| courses | 22 | 3 | Toàn bộ |
| assessments | 206 | 6 | Toàn bộ |
| studentAssessment | 173,912 | 5 | Toàn bộ |
| studentInfo | 32,593 | 12 | Toàn bộ |
| studentRegistration | 32,593 | 5 | Toàn bộ |
| vle | 6,364 | 6 | Toàn bộ |
| studentVle | 10,655,280 | 6 | Toàn bộ, không phải mẫu 10.000 dòng |

`studentVle` là bảng lớn nhất, có hơn 10,6 triệu dòng. Các thống kê trùng lặp của bảng này phải được tính trên toàn bộ file; không dùng kết quả từ 10.000 dòng đầu làm thống kê đại diện.

## 3. Chi tiết schema, kiểu dữ liệu và khóa

Các khóa dưới đây là khóa tự nhiên/khóa ứng viên để kiểm tra trong ETL. CSV không khai báo constraint PK/FK như hệ quản trị cơ sở dữ liệu; cần xác nhận uniqueness và referential integrity khi chạy QA.

### 3.1. courses.csv

| Cột | Kiểu khuyến nghị | Khóa / miền giá trị | Ý nghĩa |
|---|---|---|---|
| code_module | string/category | PK thành phần; AAA–GGG | Mã học phần |
| code_presentation | string/category | PK thành phần; ví dụ 2013J, 2014B | Kỳ tổ chức |
| module_presentation_length | integer | > 0, ngày | Thời lượng học phần |

**Khóa ứng viên:** `(code_module, code_presentation)`.

### 3.2. assessments.csv

| Cột | Kiểu khuyến nghị | Khóa / miền giá trị | Ý nghĩa |
|---|---|---|---|
| code_module | string/category | FK tới courses | Mã học phần |
| code_presentation | string/category | FK tới courses | Kỳ tổ chức |
| id_assessment | integer | PK, duy nhất | Mã bài đánh giá |
| assessment_type | category | `TMA`, `CMA`, `Exam` | Loại bài đánh giá |
| date | nullable integer | Ngày tương đối từ ngày bắt đầu; `?` là thiếu | Hạn đánh giá |
| weight | float | 0–100 (%) | Trọng số |

`Exam` là bài thi cuối kỳ. Đối với feature dùng dự đoán tại ngày 28, loại bỏ `Exam` khỏi dữ liệu đánh giá được đưa vào feature.

**Khóa:** `id_assessment` là mã định danh bài đánh giá; `(code_module, code_presentation)` tham chiếu `courses`.

### 3.3. studentAssessment.csv

| Cột | Kiểu khuyến nghị | Khóa / miền giá trị | Ý nghĩa |
|---|---|---|---|
| id_assessment | integer | FK tới assessments.id_assessment | Mã bài đánh giá |
| id_student | integer | ID sinh viên | Mã sinh viên |
| date_submitted | nullable integer | Ngày tương đối; ETL main giữ date_submitted < cutoff_day | Ngày nộp |
| is_banked | integer/boolean | Chỉ nhận 0 hoặc 1 | 1 = kết quả chuyển từ kỳ học trước |
| score | nullable float | 0–100 | Điểm đánh giá |

**Khóa ứng viên:** `(id_assessment, id_student)`. Cần kiểm tra không trùng trước khi join.

Quy tắc feature: loại bỏ các dòng có `is_banked = 1`; không xem điểm được chuyển từ kỳ trước là hành vi đánh giá của kỳ hiện tại.

### 3.4. studentInfo.csv

| Cột | Kiểu khuyến nghị | Khóa / miền giá trị | Ý nghĩa |
|---|---|---|---|
| code_module | string/category | FK tới courses | Mã học phần |
| code_presentation | string/category | FK tới courses | Kỳ tổ chức |
| id_student | integer | PK thành phần | Mã sinh viên |
| gender | category | `M`, `F` | Giới tính theo dữ liệu |
| region | category | Nhãn khu vực trong OULAD | Khu vực |
| highest_education | category | Nhãn trình độ trong OULAD | Trình độ học vấn cao nhất |
| imd_band | category/string | Nhóm 0–10% đến 90–100%; có thể thiếu `?` | Nhóm chỉ số IMD |
| age_band | category | `0-35`, `35-55`, `55<=` | Nhóm tuổi |
| num_of_prev_attempts | integer | >= 0 | Số lần học phần đã học trước |
| studied_credits | integer | > 0 | Số tín chỉ đăng ký |
| disability | category | `Y`, `N` | Cờ khuyết tật theo dữ liệu |
| final_result | category | `Distinction`, `Pass`, `Fail`, `Withdrawn` | Kết quả cuối kỳ |

**Khóa ứng viên:** `(code_module, code_presentation, id_student)`.

`final_result` là kết quả cuối kỳ, tuyệt đối không được dùng làm feature. Có thể dùng để xây dựng target theo định nghĩa dự án, nhưng cần tách riêng khỏi X.

### 3.5. studentRegistration.csv

| Cột | Kiểu khuyến nghị | Khóa / miền giá trị | Ý nghĩa |
|---|---|---|---|
| code_module | string/category | FK tới courses | Mã học phần |
| code_presentation | string/category | FK tới courses | Kỳ tổ chức |
| id_student | integer | PK thành phần | Mã sinh viên |
| date_registration | nullable integer | Ngày tương đối; `?` là thiếu | Ngày đăng ký |
| date_unregistration | nullable integer | Ngày tương đối; `?` là thiếu | Ngày hủy đăng ký |

**Khóa ứng viên:** `(code_module, code_presentation, id_student)`.

`date_unregistration` là thông tin hậu nghiệm và bị **cấm tuyệt đối trong tập feature X**. Chỉ được dùng để xác định cohort/target theo quy tắc đã thống nhất. Với mốc dự đoán ngày 28, cohort có thể gồm các dòng `date_unregistration` thiếu hoặc `date_unregistration >= 28`, tùy đúng đặc tả của đề tài; không đưa cột này vào X.

### 3.6. vle.csv

| Cột | Kiểu khuyến nghị | Khóa / miền giá trị | Ý nghĩa |
|---|---|---|---|
| id_site | integer | PK ứng viên | Mã tài nguyên VLE |
| code_module | string/category | FK tới courses | Mã học phần |
| code_presentation | string/category | FK tới courses | Kỳ tổ chức |
| activity_type | category | Nhãn loại hoạt động VLE | Loại tài nguyên |
| week_from | nullable integer | Tuần; có thể thiếu | Tuần bắt đầu |
| week_to | nullable integer | Tuần; có thể thiếu | Tuần kết thúc |

### 3.7. studentVle.csv

| Cột | Kiểu khuyến nghị | Khóa / miền giá trị | Ý nghĩa |
|---|---|---|---|
| code_module | string/category | FK tới courses | Mã học phần |
| code_presentation | string/category | FK tới courses | Kỳ tổ chức |
| id_student | integer | FK logic tới sinh viên trong module-presentation | Mã sinh viên |
| id_site | integer | FK tới vle.id_site | Mã tài nguyên |
| date | integer | Ngày tương đối; có thể âm hoặc lớn hơn 27 trong dữ liệu gốc | Ngày tương tác |
| sum_click | integer | >= 0 | Số lượt nhấp |

**Khóa ứng viên để kiểm tra trùng:** `(code_module, code_presentation, id_student, id_site, date)`. Không xóa trùng tự động trước khi kiểm tra quy tắc nghiệp vụ.

## 4. Các khóa liên kết chính

- `assessments.(code_module, code_presentation)` → `courses.(code_module, code_presentation)`.
- `studentInfo.(code_module, code_presentation)` → `courses`.
- `studentRegistration.(code_module, code_presentation)` → `courses`.
- `studentVle.(code_module, code_presentation)` → `courses`.
- `studentAssessment.id_assessment` → `assessments.id_assessment`.
- `studentVle.id_site` → `vle.id_site` (đồng thời kiểm tra module/presentation khi join).

Khi join dữ liệu sinh viên, dùng khóa lượt đăng ký `(id_student, code_module, code_presentation)`, không chỉ dùng `id_student`, vì một sinh viên có thể xuất hiện ở nhiều học phần/kỳ.

## 5. Quy tắc chống rò rỉ dữ liệu

1. `id_student`, `code_presentation`, `final_result`, `date_unregistration`, `label_withdrawn`, mọi cột có tiền tố `label_` và `split` không được đưa vào X. `code_module` được giữ như biến ngữ cảnh.
2. `split` chỉ dùng để phân chia train/dev/test, không phải feature.
3. Chỉ sử dụng hành vi phát sinh trong ngày 0–27 cho bài toán dự đoán tại ngày 28.
4. Loại `assessment_type = Exam` và `is_banked = 1` khỏi dữ liệu đánh giá dùng tạo feature.
5. Imputer, scaler, encoder và mọi preprocessing phải `fit` trên train; dev/test chỉ được `transform`. OneHotEncoder được fit trên Train để học category nominal; Dev/Test chỉ transform theo encoder đã fit.
6. Chia tập theo `id_student` để một sinh viên không xuất hiện ở nhiều split.

### Quy tắc xử lý đặc trưng đánh giá

- Chỉ sử dụng các bài đánh giá không thuộc loại Exam.
- Bài đánh giá phải có ngày đến hạn trước `cutoff_day`.
- Chỉ tính lượt nộp không phải bài được bank (`is_banked = 0`).
- Điều kiện ETL của `main` là `date_submitted < cutoff_day`; mã nguồn không thêm điều kiện `date_submitted >= 0`. Vì vậy, ngày nộp âm vẫn được giữ nếu thỏa các điều kiện còn lại.
- Điểm thiếu (`score = NaN`) được thay bằng `0.0` trước khi tính trung bình và điểm có trọng số.

Các đặc trưng:

- `n_assess_due`: Số bài đánh giá đủ điều kiện.
- `n_assess_submitted`: Số lượt nộp hợp lệ theo điều kiện trên; lượt nộp thiếu điểm vẫn được đếm.
- `assess_submit_rate`: Tỷ lệ lượt nộp trên số bài đánh giá đủ điều kiện, giới hạn tối đa là 1.
- `avg_score`: Trung bình của `score` sau khi điểm thiếu được thay bằng 0.
- `weighted_score`: Tổng `score_clean * weight_clean / 100`, trong đó `score_clean` thay điểm thiếu bằng 0 và `weight_clean` thay trọng số thiếu bằng 0.
- `no_assess_flag`: Bằng 1 khi không có lượt nộp hợp lệ, ngược lại bằng 0.

Nếu không có lượt nộp hợp lệ, `avg_score` và `weighted_score` được gán 0 trong đầu ra ETL.

## 6. Kiểm tra chất lượng dữ liệu

### 6.1. Giá trị thiếu

Ký tự `?` cần được parse thành NA bằng `pd.read_csv(..., na_values=["?"])`.

| Bảng | Cột | Số giá trị thiếu đã ghi nhận |
|---|---|---:|
| assessments | date | 11 |
| studentAssessment | score | 173 |
| studentInfo | imd_band | 1,111 |
| studentRegistration | date_registration | 45 |
| studentRegistration | date_unregistration | 22,521 |
| vle | week_from | 5,243 |
| vle | week_to | 5,243 |

`date_unregistration` thiếu không đồng nghĩa với lỗi dữ liệu; thường biểu thị không có ngày hủy đăng ký được ghi nhận. `imd_band` thiếu cần được giữ thành missing category hoặc xử lý trong preprocessing fit trên train.

### 6.2. Dữ liệu trùng lặp

Kiểm tra phải chạy trên toàn bộ 10,655,280 dòng `studentVle`, không lấy mẫu 10.000 dòng để kết luận. Kết quả full-table đã ghi nhận trước đó: 202 dòng dư thuộc 198 nhóm trùng; số lần lặp lớn nhất là 3. Cần giữ nguyên dữ liệu gốc và chỉ loại trùng trong bản ETL nếu nhóm xác nhận đó là bản ghi trùng thực sự.

### 6.3. Ngày tương tác

`studentVle.date` trong dữ liệu gốc có thể âm hoặc lớn hơn 27. Đây không tự động là lỗi của dữ liệu nguồn. Bộ tạo feature phải lọc đúng cửa sổ ngày 0–27 trước khi tổng hợp. Không áp dụng `check_temporal_cutoff` lên toàn bộ bảng raw rồi kết luận toàn bộ raw data sai.

## 7. Ghi chú về xác nhận

Các số lượng ở mục 2 và 6 là thống kê dữ liệu nguồn đã kiểm tra. Khi chạy lại ETL trên một bản dữ liệu khác, cần ghi phiên bản và ngày kiểm tra để đối chiếu.
