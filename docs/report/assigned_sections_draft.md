# Bản thảo báo cáo: đánh giá và dự đoán nguy cơ rút lui

> **Nguồn RF/XGBoost của bản thảo:** `notebooks/04_random_forest_xgboost.ipynb`, `notebooks/04_random_forest_xgboost_14_56.ipynb` và `notebooks/05_rf_xgb_three_windows_class_metrics.ipynb`. Các CSV được nhắc bên dưới là đầu ra do chính các notebook này ghi hoặc kiểm tra tái lập. Mục K-Means dựa trên notebook 03 vì ba notebook được chỉ định không chạy phân cụm. Số thứ tự có thể chỉnh khi ghép vào báo cáo chung.

## 1. Tiêu chí đánh giá

### 1.1. Đánh giá phân cụm

Phân cụm nhằm tìm các nhóm quan sát có đặc điểm tương đồng mà không sử dụng nhãn rút lui trong quá trình hình thành nhóm. Với K-Means, đánh giá cần trả lời hai câu hỏi: các quan sát trong cùng cụm có đủ gần nhau không, và các cụm có đủ khác biệt với nhau không. Các ký hiệu chung trong mục này gồm: $n$ là số quan sát, $K$ là số cụm, $C_k$ là tập quan sát thuộc cụm $k$, $n_k=|C_k|$ là quy mô cụm, $x_i$ là vectơ đặc trưng của quan sát $i$, $\mu_k$ là tâm cụm $k$, và $d(u,v)$ là khoảng cách Euclid giữa hai vectơ $u$ và $v$. Các chỉ số dựa trên khoảng cách cần được tính trên cùng một không gian đặc trưng đã tiền xử lý để phép so sánh giữa các giá trị $K$ có ý nghĩa.

**Tổng bình phương sai lệch trong cụm (inertia).** Chỉ số này đo mức độ tập trung của các quan sát quanh tâm cụm:

$$
I(K)=\sum_{k=1}^{K}\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert_2^2.
$$

Trong công thức, $\lVert x_i-\mu_k\rVert_2^2$ là bình phương khoảng cách Euclid từ quan sát $i$ đến tâm cụm mà nó được gán. Inertia càng nhỏ thì các điểm trong cụm càng gần tâm. Tuy nhiên, chỉ số này thường giảm khi tăng số cụm, kể cả khi việc chia thêm cụm không tạo ra nhóm có ý nghĩa. Vì vậy, inertia giải quyết bài toán đánh giá **độ gọn trong cụm** và thường được quan sát theo $K$ để tìm điểm mà mức cải thiện bắt đầu chậm lại (*elbow*); không thể chọn số cụm chỉ bằng giá trị inertia thấp nhất.

**Hệ số Silhouette.** Chỉ số này đồng thời xét sự gắn kết bên trong cụm và sự tách biệt với cụm gần nhất. Với quan sát $i$ thuộc cụm $C_{c(i)}$, đặt

$$
a(i)=\frac{1}{n_{c(i)}-1}\sum_{\substack{x_j\in C_{c(i)}\\j\ne i}}d(x_i,x_j),
\qquad
b(i)=\min_{k\ne c(i)}\left(\frac{1}{n_k}\sum_{x_j\in C_k}d(x_i,x_j)\right).
$$

Ở đây, $c(i)$ là chỉ số cụm chứa quan sát $i$; $a(i)$ là khoảng cách trung bình từ $i$ đến các điểm khác trong **cùng cụm**; $b(i)$ là khoảng cách trung bình nhỏ nhất từ $i$ đến một **cụm khác**. Khi đó, hệ số của từng quan sát và giá trị chung là

$$
s(i)=\frac{b(i)-a(i)}{\max\{a(i),b(i)\}},
\qquad
S=\frac{1}{m}\sum_{i\in\mathcal{M}}s(i),
$$

trong đó $\mathcal{M}$ là tập quan sát được dùng để đánh giá và $m=|\mathcal{M}|$. Với cụm chỉ có một quan sát, hệ số silhouette của quan sát đó được quy ước bằng 0. Giá trị $s(i)$ gần 1 cho thấy quan sát phù hợp với cụm hiện tại; gần 0 cho thấy nó nằm gần ranh giới; giá trị âm gợi ý nó gần một cụm khác hơn. Silhouette giải quyết hạn chế của inertia bằng cách xét thêm **độ phân tách giữa các cụm**. Khi tính trên mẫu, $S$ là giá trị trung bình của mẫu đánh giá chứ không mặc nhiên là giá trị của toàn bộ dữ liệu.

**Chỉ số Davies–Bouldin (DBI).** Đây là một tiêu chí lý thuyết khác để cân bằng độ phân tán trong cụm với khoảng cách giữa các cụm. Đặt

$$
A_k=\frac{1}{n_k}\sum_{x_i\in C_k}d(x_i,\mu_k),
\qquad
M_{k\ell}=d(\mu_k,\mu_\ell).
$$

Trong đó, $A_k$ là khoảng cách trung bình từ các điểm của cụm $k$ đến tâm cụm ấy, còn $M_{k\ell}$ là khoảng cách giữa tâm hai cụm $k$ và $\ell$. DBI được xác định bởi

$$
\operatorname{DBI}=\frac{1}{K}\sum_{k=1}^{K}\max_{\ell\ne k}\frac{A_k+A_\ell}{M_{k\ell}}.
$$

Với mỗi cụm $k$, phép lấy cực đại xét cụm khác có tỷ số phân tán/khoảng cách bất lợi nhất. DBI càng nhỏ thường cho thấy các cụm càng gọn và càng tách xa nhau. **Chỉ số này chưa được sử dụng trong thực nghiệm của dự án**; công thức được trình bày để làm rõ một lựa chọn đánh giá có thể áp dụng, không dùng làm căn cứ cho kết luận thực nghiệm.

Trong phạm vi thực nghiệm hiện có, **inertia và Silhouette** là hai tiêu chí đánh giá nội tại được sử dụng. Chúng bổ sung cho nhau: inertia mô tả độ gọn, còn Silhouette bổ sung khoảng cách tương đối giữa các cụm. Việc đối chiếu cụm với kết quả học tập, nếu trình bày ở phần kết quả, chỉ nhằm diễn giải ý nghĩa các nhóm sau khi phân cụm; các nhãn đó không tham gia tính ba công thức trên.

### 1.2. Đánh giá phân loại

Bài toán phân loại xác định một lượt đăng ký có thuộc nhóm rút lui hay không. Quy ước **lớp 1** là rút lui và **lớp 0** là không rút lui. Gọi $p_i$ là xác suất mô hình gán cho lớp 1 ở quan sát $i$, $t$ là ngưỡng quyết định; dự báo là lớp 1 khi $p_i\ge t$, ngược lại là lớp 0. Từ nhãn thật và nhãn dự báo thu được bốn số đếm: $TP$ là dự báo đúng lượt rút lui, $FP$ là cảnh báo rút lui sai, $FN$ là lượt rút lui bị bỏ sót, và $TN$ là dự báo đúng lượt không rút lui. Tổng số quan sát là $N=TP+FP+FN+TN$. Các chỉ số phụ thuộc ngưỡng cần được diễn giải cùng giá trị $t$.

**Precision.** Đối với lớp rút lui,

$$
P_1=\frac{TP}{TP+FP}.
$$

Mẫu số $TP+FP$ là tổng số lượt được cảnh báo, còn tử số $TP$ là số cảnh báo đúng. Precision trả lời câu hỏi: *trong các lượt được hệ thống cảnh báo, bao nhiêu lượt thật sự rút lui?* Chỉ số này gắn với nguồn lực cần dành cho việc xác minh hoặc hỗ trợ sau cảnh báo; $FP$ càng nhiều thì precision càng thấp.

**Recall.** Đối với lớp rút lui,

$$
R_1=\frac{TP}{TP+FN}.
$$

Mẫu số $TP+FN$ là tổng số lượt thực sự rút lui. Recall trả lời câu hỏi: *hệ thống phát hiện được bao nhiêu phần trong số các lượt cần cảnh báo?* Chỉ số này đặc biệt liên quan đến nguy cơ bỏ sót sinh viên cần hỗ trợ; $FN$ càng nhiều thì recall càng thấp.

**F1-score.** Trung bình điều hòa của precision và recall lớp 1 được tính bằng

$$
F1_1=\frac{2P_1R_1}{P_1+R_1}
     =\frac{2TP}{2TP+FP+FN}.
$$

Trong công thức, $P_1$ và $R_1$ là hai chỉ số vừa định nghĩa. F1-score chỉ cao khi precision và recall đều tương đối cao, nên giúp cân bằng giữa **cảnh báo sai** và **bỏ sót rút lui** tại một ngưỡng. Tuy vậy, F1 không cho biết riêng số $FP$ hay $FN$; khi đánh giá khả năng can thiệp cần trình bày cả hai chỉ số thành phần và ma trận nhầm lẫn. Nếu một mẫu số bằng 0, quy tắc đánh giá của dự án gán giá trị chỉ số tương ứng bằng 0.

Có thể xem lớp 0 là lớp đang được đánh giá bằng cách hoán đổi vai trò hai nhãn. Khi đó,

$$
P_0=\frac{TN}{TN+FN},\qquad
R_0=\frac{TN}{TN+FP},\qquad
F1_0=\frac{2TN}{2TN+FP+FN}.
$$

Ở đây, $P_0$ đo độ đúng của các dự báo không rút lui, $R_0$ đo tỷ lệ lượt không rút lui được nhận diện đúng, và $F1_0$ cân bằng hai đại lượng đó. Việc báo cáo từng lớp giúp tránh tình huống chỉ số tổng hợp tốt chủ yếu nhờ lớp 0 chiếm nhiều quan sát.

**Trung bình macro và weighted.** Gọi $n_0=TN+FP$ và $n_1=TP+FN$ là số quan sát thật của lớp 0 và lớp 1 (*support*). Với mỗi chỉ số $Q$ thuộc tập $\{P,R,F1\}$, hai cách lấy trung bình được sử dụng là

$$
Q_{\mathrm{macro}}=\frac{Q_0+Q_1}{2},
\qquad
Q_{\mathrm{weighted}}=\frac{n_0Q_0+n_1Q_1}{n_0+n_1}.
$$

Macro coi hai lớp quan trọng ngang nhau, phù hợp khi cần nhìn rõ chất lượng dự báo của lớp rút lui dù lớp này ít hơn. Weighted phản ánh tần suất thực tế của từng lớp, nhưng có thể bị chi phối bởi lớp 0. Mỗi công thức được áp dụng **riêng** cho precision, recall và F1: chẳng hạn macro F1 là $(F1_0+F1_1)/2$, không phải F1 tính lại từ macro precision và macro recall. Trong phân loại nhị phân một nhãn đúng cho mỗi quan sát, weighted recall bằng accuracy, với

$$
\operatorname{Accuracy}=\frac{TP+TN}{N}.
$$

Accuracy đo tỷ lệ dự báo đúng chung, nhưng nếu lớp rút lui ít hơn đáng kể, một mô hình thiên về lớp 0 vẫn có thể đạt accuracy cao trong khi bỏ sót nhiều lượt rút lui. Vì vậy, accuracy không đủ để đánh giá hệ thống cảnh báo; cần xem F1 và recall của lớp 1, đồng thời kiểm tra precision và số cảnh báo sai.

**ROC-AUC.** Khi quét các ngưỡng $t$, tỷ lệ dương thật và tỷ lệ dương giả lần lượt là

$$
\operatorname{TPR}(t)=\frac{TP(t)}{TP(t)+FN(t)},
\qquad
\operatorname{FPR}(t)=\frac{FP(t)}{FP(t)+TN(t)}.
$$

Ký hiệu $TP(t),FP(t),FN(t),TN(t)$ là các số đếm khi dùng ngưỡng $t$. Đường ROC biểu diễn TPR theo FPR; ROC-AUC là diện tích dưới đường đó:

$$
\operatorname{ROC\text{-}AUC}=\int_0^1\operatorname{TPR}(u)\,du,
\qquad u=\operatorname{FPR}.
$$

ROC-AUC đánh giá khả năng **xếp hạng** lượt rút lui cao hơn lượt không rút lui qua nhiều ngưỡng, thay vì đánh giá một quyết định cảnh báo cố định. Nó hữu ích để xem năng lực phân biệt chung của mô hình, nhưng nên được đọc cùng precision–recall khi lớp dương ít hơn, vì một tỷ lệ FPR nhỏ vẫn có thể tương ứng nhiều cảnh báo sai nếu lớp âm rất lớn.

**PR-AUC theo cách tính Average Precision.** Đường precision–recall biểu diễn $P_1$ theo $R_1$ khi thay đổi ngưỡng. Trong các kết quả có cột PR-AUC của dự án, đại lượng thực tế được tính là *Average Precision* (AP):

$$
\operatorname{AP}=\sum_{j=1}^{J}(R_j-R_{j-1})P_j.
$$

Ở đây, $J$ là số bước của đường precision–recall, $R_j$ là recall sau bước $j$, $R_{j-1}$ là recall trước bước đó, còn $P_j$ là precision tại bước $j$. AP cộng các giá trị precision với trọng số bằng phần tăng của recall; công thức này **khác phép lấy diện tích bằng nội suy hình thang**. AP tập trung trực tiếp vào chất lượng tìm lớp rút lui nên có ích khi hai lớp mất cân bằng. ROC-AUC và AP được tính từ điểm xác suất ở nhiều ngưỡng, không thay đổi chỉ vì chọn một ngưỡng cảnh báo cuối cùng.

Trong các thí nghiệm hiện có, việc **chọn tham số và ngưỡng của hai mô hình cây tại ngày 28 dựa trên F1 lớp 1 ở tập phát triển**. Phân tích 14/56 ngày còn báo cáo ROC-AUC và AP; đánh giá mở rộng trình bày precision, recall và F1 cho từng lớp cùng trung bình macro/weighted. Vì mục tiêu ứng dụng là cảnh báo rút lui, việc diễn giải nên ưu tiên các chỉ số của lớp 1 và ma trận nhầm lẫn, đồng thời dùng các chỉ số trung bình để thấy hiệu năng trên cả hai lớp.

## 2. Tổng quan quy trình phân tích dữ liệu và dự đoán

Quy trình phân tích bắt đầu từ các bảng dữ liệu gốc của OULAD, sau đó xác định những lượt đăng ký còn học tại thời điểm cần dự báo và trích xuất thông tin đã quan sát được trước thời điểm ấy. Từ bảng dữ liệu đã tổng hợp, nghiên cứu triển khai hai hướng phân tích: **phân cụm để mô tả các kiểu hành vi học tập** và **phân loại để ước lượng nguy cơ rút lui**. Hai hướng sử dụng chung nền tảng dữ liệu nhưng có mục tiêu khác nhau. Kết quả phân cụm hỗ trợ diễn giải đặc điểm người học; nhãn cụm không được dùng làm đầu vào cho mô hình phân loại.

Sơ đồ dưới đây tóm tắt luồng xử lý của bài toán chính tại đầu ngày 28. Có thể sao chép khối Mermaid và nhập vào draw.io qua **Insert → Advanced → Mermaid**.

```mermaid
flowchart TD
    A["Các bảng dữ liệu gốc của OULAD"] --> B["Đọc và kiểm tra chất lượng dữ liệu"]
    B --> C["Xác định lượt đăng ký còn học và nhãn rút lui"]
    B --> D["Chọn hoạt động học tập trước thời điểm dự báo"]
    C --> E["Tổng hợp đặc trưng cho từng lượt đăng ký"]
    D --> E
    E --> F["Chia theo sinh viên thành ba tập dữ liệu"]
    F --> G["Bảng đặc trưng và thông tin chia tập"]
    G --> H["Tiền xử lý cho phân tích tuyến tính"]
    G --> I["Tiền xử lý cho mô hình cây"]
    H --> J["Phân cụm hành vi học tập"]
    H --> K["Giảm chiều và diễn giải dữ liệu"]
    H --> L["Mô hình phân loại tuyến tính"]
    I --> M["Random Forest và XGBoost"]
    J --> N["Mô tả đặc điểm các cụm"]
    K --> Q["Diễn giải các thành phần chính"]
    L --> O["Chọn mô hình và ngưỡng trên tập phát triển"]
    M --> O
    O --> P["Đánh giá cuối trên tập kiểm tra"]
```

**Dữ liệu gốc và quần thể nghiên cứu.** OULAD gồm bảy bảng phản ánh thông tin sinh viên, đăng ký học phần, lịch sử tương tác trên môi trường học trực tuyến, mô tả tài nguyên học tập, bài đánh giá, kết quả bài đánh giá và thông tin học phần. Trước khi phân tích, dữ liệu được kiểm tra kiểu thông tin, giá trị thiếu và tính nhất quán của các khóa ghép. Bảng thông tin học phần được đọc để kiểm tra dữ liệu, nhưng không cung cấp trực tiếp các đặc trưng cho mô hình dự báo hiện tại. Một quan sát trong nghiên cứu tương ứng với **một lượt đăng ký của một sinh viên vào một học phần trong một kỳ học**. Sau khi ghép thông tin sinh viên và đăng ký, các lượt đã rút trước thời điểm dự báo được tách ra. Trong quần thể còn học ở đầu ngày 28, những lượt có kết quả cuối cùng là rút lui được gán vào nhóm cần cảnh báo; các kết quả qua môn, không qua môn và đạt mức xuất sắc thuộc nhóm còn lại. Thông tin về kết quả cuối cùng và thời điểm rút lui chỉ phục vụ xác định quần thể, tạo nhãn và đối chiếu sau phân tích; chúng không trở thành đặc trưng đầu vào của mô hình dự báo.

**Trích xuất đặc trưng theo cửa sổ thời gian.** Để mô phỏng một cảnh báo sớm, quá trình tạo đặc trưng chỉ sử dụng những sự kiện xảy ra **trước** mốc dự báo. Ở bài toán chính, dữ liệu quan sát trải từ ngày 0 đến hết ngày 27. Lịch sử tương tác trực tuyến được tóm tắt thành tổng số lượt nhấp, số ngày có hoạt động, hoạt động theo từng tuần, mức đa dạng tài nguyên đã truy cập, xu hướng tương tác và độ dài các khoảng không hoạt động. Dữ liệu bài đánh giá được tổng hợp thành số bài có hạn nộp trước mốc dự báo, số bài đã nộp hợp lệ, tỷ lệ nộp và các chỉ số điểm; bài thi và bài được bảo lưu không được tính như bài nộp hợp lệ. Những thông tin về nhân khẩu học và quá trình đăng ký được bổ sung cùng dấu hiệu cho biết một số trường bị thiếu. Cuối bước này, mỗi lượt đăng ký có một hàng dữ liệu với cùng đơn vị quan sát và một bộ đặc trưng chỉ phản ánh những gì đã biết tại thời điểm dự báo.

**Chia tập và tiền xử lý.** Bảng đặc trưng được chia thành tập huấn luyện, tập phát triển và tập kiểm tra theo **sinh viên**, với tỷ lệ mục tiêu lần lượt là 70%, 15% và 15%. Việc phân tầng dựa trên trạng thái rút lui tổng hợp ở cấp sinh viên giúp giữ tương đối ổn định phân bố hai lớp khi chia. Nếu một sinh viên có nhiều lượt đăng ký, tất cả các lượt của sinh viên ấy vẫn thuộc cùng một tập; cách làm này hạn chế rò rỉ thông tin giữa huấn luyện và đánh giá. Với dữ liệu ngày 28 của nghiên cứu, ba tập lần lượt gồm **19.264**, **4.131** và **4.158** lượt đăng ký. Các giá trị dùng để điền khuyết, quy tắc mã hóa nhóm và tham số chuẩn hóa chỉ được ước lượng từ tập huấn luyện rồi áp dụng cho hai tập còn lại. Nhánh phục vụ phân tích tuyến tính biến đổi và chuẩn hóa các biến số; nhánh phục vụ mô hình cây giữ các giá trị số ở thang ban đầu sau bước làm sạch và mã hóa cần thiết.

**Phân tích hành vi và dự báo rút lui.** Trên các biến số đã chuẩn hóa của tập huấn luyện, phân cụm K-Means tìm những nhóm lượt đăng ký có đặc điểm học tập gần nhau. Phân tích thành phần chính giúp tóm tắt cấu trúc biến thiên của dữ liệu. Chỉ sau khi phân cụm, nhóm mới đối chiếu các cụm với kết quả học tập để diễn giải đặc điểm của từng nhóm. Ở hướng dự báo, hồi quy logistic được dùng làm mốc so sánh tuyến tính, còn Random Forest và XGBoost khai thác nhánh dữ liệu dành cho mô hình cây. Các mô hình được huấn luyện trên tập huấn luyện; tập phát triển dùng để chọn cấu hình và ngưỡng cảnh báo; tập kiểm tra dùng để báo cáo khả năng dự báo của cấu hình đã chọn. Vì phân cụm và phân loại phục vụ hai câu hỏi nghiên cứu khác nhau, kết quả phân cụm không quyết định trực tiếp dự báo rút lui của từng lượt đăng ký.

**Thí nghiệm với cửa sổ quan sát khác.** Ngoài mốc ngày 28, nghiên cứu xây dựng đặc trưng từ dữ liệu có sẵn trước ngày 14 và trước ngày 56. Để so sánh riêng hai cửa sổ này, thí nghiệm giữ cùng một quần thể gồm các lượt còn học tới ngày 56 và giữ cùng cách chia tập. Quần thể của bài toán chính ngày 28 được xác định tại ngày 28, nên khác quần thể vừa nêu. Vì vậy, sự khác biệt giữa kết quả ngày 28 và các kết quả ngày 14 hoặc 56 không thể được quy hoàn toàn cho độ dài cửa sổ quan sát. Mỗi cửa sổ được tiền xử lý và huấn luyện trên tập huấn luyện tương ứng; ngưỡng cảnh báo được xác định từ tập phát triển của cửa sổ đó trước khi báo cáo trên tập kiểm tra.

## 3. Xây dựng mô hình dự đoán nguy cơ bỏ học

### 3.1. Random Forest và XGBoost

**Random Forest.** Mô hình rừng ngẫu nhiên được Leo Breiman công bố năm **2001** nhằm cải thiện khả năng khái quát của một cây quyết định đơn lẻ. Một cây có thể mô tả quan hệ phi tuyến và tương tác giữa các đặc trưng, nhưng cấu trúc của nó dễ thay đổi khi dữ liệu huấn luyện thay đổi. Random Forest khắc phục phần nào sự bất ổn này bằng cách huấn luyện nhiều cây trên các mẫu được lấy có hoàn lại từ tập huấn luyện. Tại mỗi điểm phân nhánh, mô hình chỉ xem xét một tập con đặc trưng được chọn ngẫu nhiên. Hai nguồn ngẫu nhiên làm các cây bớt giống nhau; khi tổng hợp dự báo, sai lệch riêng của một cây ít chi phối kết quả cuối. [Nguồn: Breiman, *Random Forests*, 2001](https://doi.org/10.1023/A:1010933404324).

Đối với một lượt đăng ký, đầu vào của Random Forest là các thông tin đã biết trước thời điểm cảnh báo, sau khi dữ liệu đã được làm sạch và mã hóa. Mỗi cây ước lượng khả năng thuộc lớp rút lui; dự báo chung của rừng là xác suất tổng hợp từ các cây. Xác suất này được so với một ngưỡng để đưa ra quyết định cảnh báo. Mô hình có thể khai thác quan hệ không tuyến tính mà không cần giả định sẵn dạng phương trình giữa hoạt động học tập và nguy cơ rút lui. Đổi lại, một rừng nhiều cây khó diễn giải trực tiếp như một cây đơn lẻ, và kết quả vẫn phụ thuộc vào lựa chọn đặc trưng, siêu tham số và ngưỡng quyết định.

**XGBoost.** XGBoost xuất hiện dưới dạng dự án phần mềm từ **năm 2014**; Tianqi Chen và Carlos Guestrin công bố bài báo mô tả hệ thống vào **năm 2016**. Đây là phương pháp tăng cường cây quyết định: các cây được bổ sung **theo trình tự**, mỗi vòng góp phần giảm hàm mất mát của mô hình đang có. Trọng số của phần bổ sung được điều chỉnh bằng tốc độ học, còn độ phức tạp của cây được kiểm soát để hạn chế việc mô hình bám quá sát dữ liệu huấn luyện. Công trình gốc cũng chú trọng hiệu quả tính toán và khả năng xử lý dữ liệu thưa hoặc có quy mô lớn. [Nguồn về mốc xuất hiện](https://github.com/dmlc/xgboost/releases/tag/v0.1); [Chen và Guestrin, *XGBoost: A Scalable Tree Boosting System*, 2016](https://doi.org/10.1145/2939672.2939785).

Trong nghiên cứu này, XGBoost nhận cùng loại thông tin đầu vào theo lượt đăng ký như Random Forest. Với thiết lập phân loại nhị phân, mô hình kết hợp điểm dự báo của các cây và chuyển thành xác suất rút lui; quyết định cuối cũng dựa trên một ngưỡng xác suất. Quá trình bổ sung cây theo tuần tự cho phép mô hình điều chỉnh những phần dữ liệu mà tổ hợp hiện tại chưa mô tả tốt, song không bảo đảm XGBoost luôn vượt Random Forest. Hai mô hình phải được so sánh trên cùng tập dữ liệu, cùng định nghĩa nhãn và các ngưỡng đã được xác định trước khi đánh giá cuối.

**Thiết lập chung cho bài toán dự báo.** Cả hai mô hình hướng tới các lượt đăng ký còn học ở đầu ngày 28 và sử dụng dữ liệu quan sát trước thời điểm đó. Chúng được huấn luyện trên cùng **19.264 lượt**, lựa chọn trên **4.131 lượt phát triển** và đánh giá trên **4.158 lượt kiểm tra**. Từ **33 đặc trưng ban đầu**, quá trình mã hóa tạo ra **49 đặc trưng** cho mô hình cây. Các quy tắc xử lý giá trị thiếu và mã hóa được xác định từ tập huấn luyện rồi áp dụng cho hai tập còn lại. Để chú ý hơn đến lớp rút lui ít gặp, Random Forest dùng trọng số lớp cân bằng theo tần suất; XGBoost dùng tỷ số giữa số lượt không rút lui và số lượt rút lui trong tập huấn luyện làm trọng số cho lớp rút lui. Hai mô hình dùng cùng hạt giống ngẫu nhiên **42**. Cách tìm cấu hình và ngưỡng quyết định được trình bày ở mục 3.2.

### 3.2. Tinh chỉnh tham số và chọn ngưỡng trên tập dev

**Thiết lập thực nghiệm.** Siêu tham số của hai mô hình được tìm bằng hai lượt lưới trên biểu diễn đặc trưng gốc đã tiền xử lý. Ở mỗi lượt, một tổ hợp tham số được huấn luyện trên toàn tập huấn luyện và chấm trên tập phát triển tại ngưỡng xác suất **0,50**. Tổ hợp có **F1 lớp rút lui cao nhất** được chọn; nếu hòa, ưu tiên precision cao hơn rồi thứ tự tổ hợp cố định. Lượt rộng xác định vùng tham số triển vọng, còn lượt tinh chỉnh tập trung vào vùng lân cận cấu hình thắng lượt rộng. Đây là quá trình chọn trực tiếp trên tập phát triển, không phải điểm trung bình của đánh giá chéo.

| Mô hình | Không gian tìm kiếm lượt rộng | Số tổ hợp | Không gian tìm kiếm lượt tinh chỉnh | Số tổ hợp |
| --- | --- | ---: | --- | ---: |
| Random Forest | Số cây: 100, 200, 400; độ sâu: 1, 2, 4, 8, 12, 16 hoặc không giới hạn; số mẫu tối thiểu tại lá: 1, 2, 5 | 63 | Số cây: 350, 400, 450; độ sâu: 10, 12, 14; số mẫu tối thiểu tại lá: 1, 2 | 18 |
| XGBoost | Số cây: 100, 200, 400; độ sâu: 1–6; tốc độ học: 0,02; 0,05; 0,10; 0,20 | 72 | Số cây: 350, 400, 450; độ sâu: 1, 2; tốc độ học: 0,15; 0,20; 0,25 | 18 |

**Bảng kết quả cấu hình.** Hai lượt tìm kiếm cho các cấu hình thắng và điểm F1 tương ứng như sau. Lượt tinh chỉnh đánh giá **18 tổ hợp cho mỗi mô hình**, trong đó có cả cấu hình thắng lượt rộng; vì vậy hai lượt không phải hai nhóm cấu hình hoàn toàn tách biệt.

| Lượt tìm kiếm | Mô hình | Số tổ hợp được thử | Cấu hình có F1 cao nhất | F1 lớp rút lui trên tập phát triển |
| --- | --- | ---: | --- | ---: |
| Rộng | Random Forest | 63 | 400 cây; độ sâu tối đa 12; tối thiểu 1 mẫu tại lá | 0,4123 |
| Rộng | XGBoost | 72 | 400 cây; độ sâu tối đa 1; tốc độ học 0,20 | 0,4116 |
| Tinh chỉnh | Random Forest | 18 | 400 cây; độ sâu tối đa 12; tối thiểu 1 mẫu tại lá | 0,4123 |
| Tinh chỉnh | XGBoost | 18 | 350 cây; độ sâu tối đa 1; tốc độ học 0,15 | 0,4123 |

Ở Random Forest, cấu hình thắng không đổi sau lượt tinh chỉnh. Ở XGBoost, lượt tinh chỉnh chọn ít cây hơn và tốc độ học thấp hơn; F1 trên tập phát triển tăng từ **0,4116** lên **0,4123**. Chênh lệch nhỏ này là kết quả lựa chọn trên cùng tập phát triển, chưa phải bằng chứng cải thiện trên dữ liệu độc lập.

**Chọn ngưỡng quyết định.** Sau khi chốt tham số, mỗi mô hình được huấn luyện lại trên tập huấn luyện và dự báo xác suất trên tập phát triển. Các ngưỡng từ **0,05 đến 0,95**, cách nhau **0,01**, được thử lần lượt. Ngưỡng có F1 lớp rút lui cao nhất được chọn; nếu hòa, ưu tiên precision cao hơn rồi ngưỡng nhỏ hơn. Biểu diễn đặc trưng gốc và ngưỡng đã chọn được khóa trước khi xem kết quả trên tập kiểm tra.

| Mô hình | Số cây | Độ sâu tối đa | Số mẫu tối thiểu tại lá | Tốc độ học | Ngưỡng cuối |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 400 | 12 | 1 | Không áp dụng | 0,50 |
| XGBoost | 350 | 1 | — | 0,15 | 0,51 |

| Mô hình | Ngưỡng đã chọn | Precision lớp rút lui | Recall lớp rút lui | F1 lớp rút lui |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0,50 | 0,3594 | 0,4834 | 0,4123 |
| XGBoost | 0,51 | 0,3162 | 0,5992 | 0,4140 |

*Nguồn số liệu: hai lượt tìm kiếm, đường quét ngưỡng và cấu hình được khóa trong [notebook huấn luyện ngày 28](../../notebooks/04_random_forest_xgboost.ipynb).*

![F1 của các cấu hình trong hai lượt tìm kiếm](../../results/rf_xgb_dev_f1_grid/grid_dev_f1.png)

*Hình 3.1. F1 trên tập phát triển của các tổ hợp tham số; điểm thắng từng lượt được đánh dấu.*

![Precision, recall và F1 theo ngưỡng trên tập phát triển](../../results/rf_xgb_dev_f1_grid/threshold_dev_metrics.png)

*Hình 3.2. Sự thay đổi của precision, recall và F1 lớp rút lui theo ngưỡng xác suất trên tập phát triển.*

**Nhận xét và phân tích.** Cấu hình Random Forest được chọn cho phép cây học các tương tác sâu hơn; XGBoost dùng nhiều cây nông và điều chỉnh dần qua các vòng huấn luyện. Sự khác biệt này có thể dẫn đến phân bố điểm dự báo khác nhau, nhưng riêng bảng cấu hình không chứng minh mô hình nào tốt hơn. Sau khi chọn ngưỡng, F1 của XGBoost trên tập phát triển đạt **0,4140**, nhỉnh hơn **0,4123** của Random Forest. XGBoost đạt recall cao hơn đồng thời precision thấp hơn, phản ánh sự đánh đổi giữa phát hiện thêm lượt rút lui và tạo thêm cảnh báo sai. Vì cùng tập phát triển đã được dùng nhiều lần để chọn tham số và ngưỡng, các điểm ở đây có thể lạc quan; kết quả test ở mục 3.4 mới cho thấy hiệu năng của cấu hình đã khóa trên phần dữ liệu dành để đánh giá.

### 3.3. Độ nhạy cửa sổ thời gian và ablation

**Thiết lập thực nghiệm.** Phân tích ablation khảo sát đóng góp của các nhóm thông tin đối với dự báo bằng cách **huấn luyện lại** từng mô hình sau khi giới hạn tập đặc trưng. Ba phương án là: toàn bộ đặc trưng; thông tin bối cảnh kết hợp nhân khẩu học; thông tin bối cảnh kết hợp hành vi truy cập và bài đánh giá. Như vậy, hai phương án rút gọn **đều giữ lại thông tin bối cảnh**; chúng không phải phép so thuần túy giữa nhân khẩu học và hành vi. Các phương án dùng cùng lượt huấn luyện và phát triển của bài toán ngày 28, cùng tham số mô hình đã chọn. Một phép so riêng thay 22 biến số đã chuẩn hóa bằng 11 thành phần chính, đồng thời giữ các đặc trưng còn lại, làm số chiều từ 49 còn 38.

Mỗi phương án được chấm trên tập phát triển bằng **ngưỡng đã chọn cho biểu diễn gốc đầy đủ**: 0,50 với Random Forest và 0,51 với XGBoost. Việc giữ tham số và ngưỡng tạo cùng một quy tắc so sánh giữa các tập đặc trưng, nhưng cũng có nghĩa là từng phương án rút gọn **không được tìm lại tham số hoặc ngưỡng tối ưu riêng**. Vì thế, chênh lệch F1 phản ánh hiệu năng của các phương án dưới thiết lập cố định này; nó không đo riêng giá trị tuyệt đối của từng nhóm đặc trưng sau khi được tối ưu đầy đủ. Các phép phân tích này không thay đổi mô hình đã khóa để đánh giá test.

Với độ nhạy thời gian, nghiên cứu giữ cùng một quần thể còn học tới ngày 56 và cùng cách chia tập cho **cửa sổ 14 và 56 ngày**. Hai cửa sổ đều có **18.552 lượt huấn luyện, 3.980 lượt phát triển và 4.000 lượt kiểm tra**; trong mỗi tập kiểm tra có cùng **629 lượt rút lui** và **3.371 lượt không rút lui**. Dữ liệu 14 ngày chỉ phản ánh hai tuần đầu, còn dữ liệu 56 ngày bao quát tám tuần; số đặc trưng sau tiền xử lý lần lượt là **47** và **53**. Tham số mô hình được giữ từ thí nghiệm ngày 28, song mỗi cửa sổ được huấn luyện riêng và chọn ngưỡng riêng theo F1 trên tập phát triển. Vì vậy, kết quả so sánh phản ánh đồng thời thay đổi lượng thông tin quan sát và việc chọn lại ngưỡng; thời điểm có thể đưa ra cảnh báo cũng cách nhau **42 ngày**.

**Bảng và biểu đồ kết quả ablation.**

| Mô hình | Biểu diễn hoặc nhóm thông tin | Số đặc trưng | Precision phát triển | Recall phát triển | F1 phát triển | Giảm F1 so với đầy đủ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | Đầy đủ, biểu diễn gốc | 49 | 0,3594 | 0,4834 | **0,4123** | — |
| Random Forest | Giảm chiều bằng thành phần chính | 38 | 0,3470 | 0,4381 | 0,3873 | 0,0250 |
| Random Forest | Bối cảnh và nhân khẩu học | 28 | 0,2663 | 0,4953 | 0,3464 | 0,0659 |
| Random Forest | Bối cảnh, hành vi và bài đánh giá | 27 | 0,3304 | 0,4514 | 0,3815 | 0,0307 |
| XGBoost | Đầy đủ, biểu diễn gốc | 49 | 0,3162 | 0,5992 | **0,4140** | — |
| XGBoost | Giảm chiều bằng thành phần chính | 38 | 0,3013 | 0,5846 | 0,3976 | 0,0163 |
| XGBoost | Bối cảnh và nhân khẩu học | 28 | 0,2676 | 0,5832 | 0,3668 | 0,0471 |
| XGBoost | Bối cảnh, hành vi và bài đánh giá | 27 | 0,3081 | 0,5593 | 0,3974 | 0,0166 |

*Nguồn số liệu: phép phân tích biểu diễn và ablation trong [notebook ngày 28](../../notebooks/04_random_forest_xgboost.ipynb).*

![F1 trên tập phát triển theo biểu diễn và nhóm đặc trưng](../../results/rf_xgb_dev_f1_grid/representation_ablation_dev.png)

*Hình 3.3. F1 trên tập phát triển khi thay biểu diễn hoặc nhóm đặc trưng. Nguồn: [notebook ngày 28](../../notebooks/04_random_forest_xgboost.ipynb).*

**Nhận xét về ablation.** Với cả hai mô hình, tập đầy đủ đạt F1 cao nhất trong các phương án đã thử. Ở Random Forest, bỏ nhóm hành vi và bài đánh giá để chỉ giữ bối cảnh cùng nhân khẩu học làm F1 giảm **0,0659**, từ 0,4123 xuống 0,3464. Ở XGBoost, mức giảm tương ứng là **0,0471**. Điều này cho thấy thông tin về hoạt động học tập bổ sung khả năng phân biệt người rút lui trong thiết lập đang xét. Khi chỉ giữ bối cảnh cùng hành vi và bài đánh giá, F1 vẫn giảm nhưng ít hơn: **0,0307** với Random Forest và **0,0166** với XGBoost. Hai nhóm thông tin vì thế có giá trị bổ sung cho nhau; bảng không cho phép tách riêng phần đóng góp của từng biến hoặc kết luận quan hệ nhân quả.

Các chỉ số thành phần làm rõ hơn sự thay đổi F1. Chẳng hạn, ở Random Forest, phương án chỉ có bối cảnh và nhân khẩu học có recall **0,4953**, cao hơn đôi chút so với mô hình đầy đủ **0,4834**, nhưng precision giảm từ **0,3594** xuống **0,2663**; tổng hợp hai thay đổi này làm F1 thấp hơn. Kết quả ablation vì vậy cần được đọc bằng cả precision và recall, thay vì chỉ nhìn một chỉ số. Ở phép giảm chiều, F1 của Random Forest giảm **0,0250**, còn XGBoost giảm **0,0163**. Giữ được phần lớn phương sai của các biến số không bảo đảm giữ được mọi tín hiệu liên quan đến nhãn rút lui. Đồng thời, do các phương án rút gọn không được tinh chỉnh lại ngưỡng và tham số, không thể khẳng định mức giảm F1 sẽ giữ nguyên dưới một thiết lập tối ưu khác.

**Bảng và biểu đồ kết quả cửa sổ thời gian.**

| Cửa sổ | Mô hình | Ngưỡng | F1 phát triển | Precision kiểm tra | Recall kiểm tra | F1 kiểm tra | ROC-AUC kiểm tra | AP kiểm tra |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 ngày | Random Forest | 0,46 | 0,3112 | 0,2302 | 0,5739 | 0,3286 | 0,6493 | 0,2491 |
| 14 ngày | XGBoost | 0,49 | 0,3171 | 0,2318 | 0,6486 | 0,3416 | 0,6585 | 0,2646 |
| 56 ngày | Random Forest | 0,49 | 0,3659 | 0,3050 | 0,5358 | 0,3887 | 0,7150 | 0,3358 |
| 56 ngày | XGBoost | 0,52 | 0,3615 | 0,2805 | 0,6439 | 0,3907 | 0,7180 | 0,3343 |

*AP là Average Precision, đại lượng được lưu dưới tên PR-AUC trong kết quả thí nghiệm. Nguồn: [notebook cửa sổ 14/56 ngày](../../notebooks/04_random_forest_xgboost_14_56.ipynb).*

Vì hai cửa sổ có cùng tập kiểm tra, số đếm từ ma trận nhầm lẫn cho biết cụ thể F1 đã thay đổi như thế nào:

| Cửa sổ | Mô hình | Cảnh báo đúng | Cảnh báo sai | Rút lui bị bỏ sót | Tổng lượt được cảnh báo |
| ---: | --- | ---: | ---: | ---: | ---: |
| 14 ngày | Random Forest | 361 | 1.207 | 268 | 1.568 |
| 56 ngày | Random Forest | 337 | 768 | 292 | 1.105 |
| 14 ngày | XGBoost | 408 | 1.352 | 221 | 1.760 |
| 56 ngày | XGBoost | 405 | 1.039 | 224 | 1.444 |

*Nguồn số đếm: ma trận nhầm lẫn trên tập kiểm tra trong [notebook cửa sổ 14/56 ngày](../../notebooks/04_random_forest_xgboost_14_56.ipynb); tổng lượt cảnh báo bằng cảnh báo đúng cộng cảnh báo sai.*

![So sánh F1 trên tập kiểm tra của cửa sổ 14 và 56 ngày](../../results/rf_xgb_14_56_fixed_params/test_f1.png)

*Hình 3.4. F1 lớp rút lui trên tập kiểm tra của hai cửa sổ cùng quần thể. Nguồn: [notebook cửa sổ 14/56 ngày](../../notebooks/04_random_forest_xgboost_14_56.ipynb).*

**Nhận xét về độ nhạy thời gian.** Trong cùng quần thể, cửa sổ 56 ngày cho F1 kiểm tra cao hơn cửa sổ 14 ngày ở cả Random Forest (**0,3887 so với 0,3286**) và XGBoost (**0,3907 so với 0,3416**). ROC-AUC và AP cũng tăng ở cả hai mô hình, cho thấy khả năng xếp hạng các lượt rút lui được cải thiện trong phép so này. Cửa sổ dài hơn có thể ghi nhận thêm hoạt động truy cập, bài đánh giá và sự thay đổi mức tham gia của người học; đây là một cách giải thích phù hợp với thiết kế đặc trưng, **chưa phải bằng chứng** rằng nguồn thông tin nào trực tiếp tạo ra mức tăng.

Ma trận nhầm lẫn cho thấy mức tăng F1 chủ yếu đi cùng **precision cao hơn và ít cảnh báo sai hơn**. Với Random Forest, số cảnh báo sai giảm từ **1.207 xuống 768**, còn số rút lui được phát hiện giảm từ **361 xuống 337**; recall vì thế giảm từ 0,5739 xuống 0,5358. Với XGBoost, cảnh báo sai giảm từ **1.352 xuống 1.039**, trong khi số phát hiện đúng gần như giữ nguyên (**408 so với 405**); recall thay đổi rất ít, từ 0,6486 xuống 0,6439. Do đó, nói rằng cửa sổ 56 ngày “phát hiện nhiều người rút lui hơn” sẽ không đúng với hai mô hình tại các ngưỡng đã chọn. Kết quả phù hợp hơn với nhận định: **cảnh báo trở nên chọn lọc hơn** ở cửa sổ dài, trong khi tỷ lệ phát hiện không tăng.

Cửa sổ 56 ngày là phương án có F1 tốt hơn **trong phép so 14 với 56 ngày trên quần thể cố định**, nhưng thời điểm cảnh báo đến muộn hơn **42 ngày**. Hơn nữa, ngưỡng được chọn riêng cho từng cửa sổ, nên phép so không cô lập tác động của lượng dữ liệu bổ sung. Kết quả ngày 28 thuộc quần thể khác, không thể đặt vào giữa hai điểm này để suy ra một đường tăng đều theo thời gian. Tại ngày 56, F1 của XGBoost chỉ hơn Random Forest khoảng **0,0020**; một chênh lệch nhỏ trên một cách chia dữ liệu chưa đủ để kết luận mô hình nào vượt trội ổn định.

### 3.4. So sánh mô hình trên tập test

**Thiết lập thực nghiệm.** Hai cấu hình ngày 28 đã chọn được đánh giá trên cùng **4.158 lượt đăng ký** của tập kiểm tra, trong đó có **791 lượt rút lui (19,02%)** và **3.367 lượt không rút lui (80,98%)**. Cả hai dùng cùng bảng đặc trưng, cùng quy tắc chia theo sinh viên và cùng tập kiểm tra; mỗi mô hình giữ ngưỡng đã chọn từ tập phát triển. Vì tỷ lệ hai lớp khác nhau, bảng kết quả trình bày cả số lượt cảnh báo đúng, cảnh báo sai và rút lui bị bỏ sót, bên cạnh precision, recall và F1. Phần đánh giá mở rộng huấn luyện lại mô hình theo đúng cấu hình đã khóa để tính thêm chỉ số từng lớp, trung bình macro và trung bình weighted. Các chỉ số lớp rút lui trên tập phát triển và tập kiểm tra được kiểm tra khớp với kết quả đã lưu của thí nghiệm gốc. Tập kiểm tra này đã được sử dụng trong một thí nghiệm trước của dự án, nên đây là đánh giá bổ sung trên cùng cách chia, không phải một tập kiểm tra độc lập mới.

**Bảng và biểu đồ kết quả.**

| Mô hình | Ngưỡng | Precision lớp rút lui | Recall lớp rút lui | F1 lớp rút lui | Dự báo đúng lớp 0 | Cảnh báo sai | Bỏ sót rút lui | Phát hiện đúng rút lui |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0,50 | **0,3764** | 0,4753 | **0,4201** | **2.744** | **623** | 415 | 376 |
| XGBoost | 0,51 | 0,3219 | **0,5828** | 0,4148 | 2.396 | 971 | **330** | **461** |

| Mô hình | Cách tổng hợp | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Random Forest | Lớp không rút lui | 0,8686 | 0,8150 | 0,8409 |
| Random Forest | Lớp rút lui | 0,3764 | 0,4753 | 0,4201 |
| Random Forest | Trung bình macro | 0,6225 | 0,6452 | 0,6305 |
| Random Forest | Trung bình weighted | 0,7750 | 0,7504 | 0,7609 |
| XGBoost | Lớp không rút lui | 0,8789 | 0,7116 | 0,7865 |
| XGBoost | Lớp rút lui | 0,3219 | 0,5828 | 0,4148 |
| XGBoost | Trung bình macro | 0,6004 | 0,6472 | 0,6006 |
| XGBoost | Trung bình weighted | 0,7730 | 0,6871 | 0,7158 |

*Nguồn: kết quả đã thực thi trong [notebook đánh giá hai lớp](../../notebooks/05_rf_xgb_three_windows_class_metrics.ipynb). Các bảng không bổ sung ROC-AUC/AP cho cấu hình ngày 28 vì notebook huấn luyện tương ứng không tính hai chỉ số này.*

![F1 của từng lớp trên tập kiểm tra theo mô hình và cửa sổ](../../results/rf_xgb_three_windows_class_metrics/test_per_class_f1.png)

*Hình 3.5. F1 của lớp không rút lui và lớp rút lui; khi so sánh mô hình ngày 28 chỉ đọc hai nhóm thuộc cửa sổ 28 ngày. Nguồn: [notebook đánh giá hai lớp](../../notebooks/05_rf_xgb_three_windows_class_metrics.ipynb).*

![Ma trận nhầm lẫn trên tập kiểm tra cho ba cửa sổ và hai mô hình](../../results/rf_xgb_three_windows_class_metrics/confusion_test.png)

*Hình 3.6. Ma trận nhầm lẫn của hai mô hình ở từng cửa sổ; khi so sánh mô hình ngày 28 chỉ đọc hai ô thuộc cửa sổ 28 ngày. Các cửa sổ 14/56 có quần thể khác. Nguồn: [notebook đánh giá hai lớp](../../notebooks/05_rf_xgb_three_windows_class_metrics.ipynb).*

**Nhận xét và phân tích.** Tại ngày 28, Random Forest có precision lớp rút lui **0,3764** và F1 **0,4201**, đều cao hơn XGBoost (**0,3219** và **0,4148**). XGBoost lại có recall **0,5828**, cao hơn Random Forest **0,4753**. Từ cùng 791 lượt rút lui thật, XGBoost phát hiện **461** lượt thay vì **376** lượt; số bỏ sót nhờ đó giảm từ **415** xuống **330**. Đánh đổi là XGBoost cảnh báo nhầm **971** lượt không rút lui, so với **623** lượt của Random Forest.

Quy mô danh sách cần theo dõi cũng khác nhau: Random Forest cảnh báo tổng cộng **999 lượt**, tương đương khoảng **24,0%** tập kiểm tra, còn XGBoost cảnh báo **1.432 lượt**, khoảng **34,4%**. Trong số cảnh báo của Random Forest, khoảng **37,6%** là đúng; ở XGBoost tỷ lệ đó khoảng **32,2%**. Nếu mỗi cảnh báo đều đòi hỏi xác minh hoặc hỗ trợ, XGBoost làm tăng khối lượng xử lý **433 lượt** để phát hiện thêm **85 lượt rút lui**. Đây là mối quan hệ quan sát được tại các ngưỡng hiện tại, không phải ước lượng chi phí vận hành thực tế vì dự án chưa đo thời gian hoặc hiệu quả của hoạt động hỗ trợ.

Xét lớp không rút lui, Random Forest đạt recall **0,8150**, cao hơn XGBoost **0,7116**; nghĩa là nó nhận diện đúng phần lớn lớp âm hơn và tạo ít cảnh báo sai hơn. Macro F1 của Random Forest là **0,6305**, so với **0,6006** của XGBoost. Weighted F1 lần lượt là **0,7609** và **0,7158**; chỉ số weighted chịu ảnh hưởng lớn của lớp không rút lui vì lớp này chiếm hơn bốn phần năm tập kiểm tra. Bởi vậy, nếu mục đích chính là cảnh báo rút lui, không nên dùng riêng weighted F1 để kết luận mà cần xem thêm F1, recall của lớp rút lui cùng số cảnh báo sai. Weighted recall trong bảng cũng chính là tỷ lệ dự báo đúng toàn bộ: **0,7504** cho Random Forest và **0,6871** cho XGBoost.

Trên tập phát triển, XGBoost có F1 lớp rút lui **0,4140**, nhỉnh hơn Random Forest **0,4123**; sang tập kiểm tra, thứ tự đổi lại và Random Forest cao hơn khoảng **0,0054**. Điều này cho thấy chênh lệch nhỏ trên tập dùng để lựa chọn chưa bảo đảm thứ hạng giữ nguyên ở dữ liệu đánh giá. Các số đếm chứng minh sự đánh đổi giữa phát hiện thêm người rút lui và tăng cảnh báo sai, nhưng chưa xác định được đặc trưng hay cơ chế nội tại nào của mô hình tạo ra khác biệt ấy. Nếu ưu tiên phát hiện nhiều trường hợp cần hỗ trợ hơn, XGBoost cho recall cao hơn trong thí nghiệm này; nếu nguồn lực xử lý cảnh báo hạn chế, Random Forest cho danh sách cảnh báo ngắn và chính xác hơn. Một cách chia dữ liệu và một tập kiểm tra đã từng được sử dụng chưa đủ để khẳng định lựa chọn nào ổn định trên quần thể khác.

## Giới hạn khi ghép vào báo cáo chung

- Lưới tham số và ngưỡng của notebook 04 đều được chọn trên cùng dev; kết quả dev có thể lạc quan.
- Kết quả test ngày 28 là đánh giá bổ sung trên split đã được dùng trước đó, không thể gọi là test độc lập hoàn toàn.
- Điểm train trong notebook 05 là điểm trên dữ liệu vừa fit; chỉ dùng để xem mức độ khớp, không dùng làm bằng chứng khả năng tổng quát hóa.
- Cửa sổ 14/56 dùng cùng cohort ngày 56; cửa sổ 28 dùng cohort khác. Không diễn giải chênh lệch giữa cả ba cửa sổ như tác động thuần của số ngày quan sát.
- Chỉ số của RF/XGBoost trong bản thảo này thuộc ba notebook được chỉ định. Không trộn với `results/rf_xgb_model_lock.json`, `results/rf_xgb_grid_search/` hoặc `results/model_comparison_test.csv` của các thí nghiệm khác.
