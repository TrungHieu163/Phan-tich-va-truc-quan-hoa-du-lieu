# Tóm tắt, Thống kê & Giải thích Kiến thức — Dự án PT10 (MovieLens 1M)

> Tài liệu này tổng hợp toàn bộ bức tranh dự án, số liệu thực tế đã chạy trên MovieLens 1M và giải thích bản chất các thuật toán/độ đo để bạn nắm chắc toàn bộ hệ thống và tự tin trả lời vấn đáp.

---

## 1. Bức tranh tổng thể theo quy trình CRISP-DM

Dự án đóng vai nhóm phân tích dữ liệu cho một dịch vụ xem phim trực tuyến, giải quyết **3 câu hỏi nghiệp vụ (Q1–Q3)**:

| Câu hỏi | Mục tiêu nghiệp vụ | Kỹ thuật chính | Notebook / Mã nguồn |
|---|---|---|---|
| **Q1** | Phim nào thường được thích cùng nhau? | Luật kết hợp (**Apriori tự cài**, `mlxtend.fpgrowth`, Lift, Kulczynski, IR) | `03_luat_ket_hop.ipynb`, `src/apriori_scratch.py`, `src/metrics_rules.py` |
| **Q2** | Có những nhóm khán giả và cộng đồng phim nào? | Phân cụm (**KMeans**, **Agglomerative Ward**) & Đồ thị phim (**NetworkX**, **PageRank**, **Louvain**) | `05_phan_cum_do_thi.ipynb` |
| **Q3** | Có dự đoán được người dùng thích một phim không? | Phân lớp nhị phân (`Rating ≥ 4`) theo thời gian (**k-NN tự cài**, **Logistic Regression**, **Random Forest**) | `04_phan_lop.ipynb`, `src/knn_scratch.py`, `src/features.py` |

### Luồng dữ liệu từ đầu đến cuối
1. `data/download_ml1m.py` → tải 3 tệp gốc (`ratings.dat`, `users.dat`, `movies.dat`) vào `data/raw/`.
2. `01_hieu_du_lieu.ipynb` → kiểm tra sức khỏe dữ liệu thô, thống kê mô tả, vẽ `h2_1`–`h2_3`.
3. `02_chuan_bi_du_lieu.ipynb` → làm sạch, chuẩn hóa, tạo hồ sơ 18 thể loại theo user, tính `TruncatedSVD`, lưu dữ liệu sạch ra `data/processed/*.parquet`.
4. `03`, `04`, `05` chạy **độc lập** từ `data/processed/` → xuất bảng `outputs/tables/b*.csv`, hình `outputs/figures/h*.png`, chỉ số `results/summary.json`.
5. `06_danh_gia_trien_khai.ipynb` → tổng hợp `b7_1.csv` và kiểm kê đủ 18 bảng + 13 biểu đồ.
6. `app.py` → Dashboard Streamlit **chỉ đọc dữ liệu đã tính sẵn** (`st.cache_data`), không khai phá lại từ đầu mỗi lần bấm bộ lọc.

---

## 2. Thống kê số liệu chính của dự án (nguồn: `results/summary.json` & `outputs/tables/`)

### 2.1. Dữ liệu MovieLens 1M (Chương 2 & 3)
- **Quy mô:** `1.000.209` lượt đánh giá của `6.040` người dùng trên `3.883` phim (`3.706` phim có đánh giá, `177` phim chưa có đánh giá nào). Thời gian thu thập: `2000-04-25` → `2003-02-28`.
- **Chất lượng dữ liệu:** `0` giá trị thiếu, `0` dòng trùng, `0` trùng cặp `(UserID, MovieID)`, `0` lỗi khóa ngoại, `100%` điểm nằm trong `{1..5}`.
- **Phân bố điểm:** Trung bình `3,582` (ĐLC `1,117`, trung vị `4,0`). Điểm **4 sao** chiếm cao nhất (`34,89%`). Tỉ lệ "thích" (`Rating ≥ 4`) là **`57,52%`**.
- **Hiệu ứng đuôi dài (long-tail):** Top **20%** phim phổ biến nhất (`741` phim) chiếm tới **`65,16%`** tổng lượt đánh giá; trung vị mỗi phim là `123,5` lượt.
- **Liên hệ nhân khẩu học:** Kiểm định $\chi^2$ giữa nhóm tuổi (`AgeGroup`) và nghề nghiệp (`Occupation`) cho **Cramér's V = `0,4353`** (liên hệ trung bình–mạnh, hợp lý về thực tế nên giữ cả 2).
- **Giảm chiều `TruncatedSVD`:** Trên ma trận thưa user × movie (độ thưa `95,53%`), `k = 20` thành phần giữ `14,83%` phương sai, `k = 50` giữ `22,09%` phương sai.

### 2.2. Luật kết hợp (Chương 4 — Q1: **Đạt** tiêu chí D1)
- **CSDL giao dịch:** Mỗi user là 1 giao dịch gồm các phim chấm `≥ 4` sao; lọc giữ phim có `≥ 200` lượt thích → còn **`6.037` giao dịch** và **`827` phim** (độ dài TB `73,71` phim/giao dịch).
- **Ngưỡng chọn:** `min_sup = 0,08` (8%) và `min_conf = 0,60` (60%) → `8.986` tập phổ biến, `10.445` luật.
- **Lọc luật mạnh (ngưỡng D1):** Với `Lift ≥ 1,2` và `Kulczynski ≥ 0,5` còn **`4.520` luật mạnh**, trong đó **`319` luật 1→1**. `Lift` cao nhất đạt **`6,203`** (*Close Shave, A (1995) → Wrong Trousers, The (1993)*).
- **Đối chiếu Apriori tự cài (`src/apriori_scratch.py`):** Khớp **100%** với `mlxtend.apriori` trên mọi mốc `min_sup` (`0,20 → 108`, `0,15 → 430`, `0,12 → 1.312`, `0,10 → 3.202` tập phổ biến; chạy `0,349s` ở `min_sup = 0,10`).

### 2.3. Phân lớp & Gợi ý theo thời gian (Chương 5 — Q3: **Chưa đạt** tiêu chí D1)
- **Chia tập chống rò rỉ:** 80% đánh giá cũ nhất làm train (`800.167` dòng, tỉ lệ thích `57,87%`), 20% mới nhất làm test (`200.042` dòng, tỉ lệ thích `56,12%`). Trong test có **`95.502` dòng (`47,7%`) từ người dùng mới** chưa từng xuất hiện trong train và `115` dòng từ phim mới.
- **Kết quả các mô hình trên tập test (`outputs/tables/b5_2.csv`):**
  - Cơ sở (a) Lớp đa số: `Accuracy = 0,5612`, `F1 = 0,7189`, `ROC-AUC = 0,5000`, `PR-AUC = 0,5612`
  - Cơ sở (b) Điểm TB phim ≥ 3,2: `Accuracy = 0,6700`, `F1 = 0,7517`, `ROC-AUC = 0,7335`, `PR-AUC = 0,7553`
  - Hồi quy Logistic (`C = 0,01`, chọn theo CV): `Accuracy = 0,6913`, `F1 = 0,7398`, `ROC-AUC = 0,7460`, `PR-AUC = 0,7689` (`CV = 0,7331 ± 0,0082`)
  - **Random Forest (`depth = 8, leaf = 50`, chọn theo CV) — Mô hình tốt nhất theo CV:** `Accuracy = 0,6916`, `F1 = 0,7387`, **`ROC-AUC = 0,7461`**, `PR-AUC = 0,7704` (`CV = 0,7335 ± 0,0082`)
  - **k-NN tự cài (`k = 25`, chọn trên val thời gian, mẫu 20k/5k):** `Accuracy = 0,6688`, `F1 = 0,7324`, `ROC-AUC = 0,7224`, `PR-AUC = 0,7434` (`val = 0,7064`) — **khớp 100,0%** với `KNeighborsClassifier`.
- **Đối chiếu ngưỡng D1 (`ROC-AUC ≥ 0,75` và `F1` hơn cả hai cơ sở):** `Random Forest` có `ROC-AUC = 0,7461 < 0,75` và `F1 = 0,7387` (cao hơn cơ sở (a) `0,7189` nhưng thấp hơn cơ sở (b) `0,7517`) → **Chưa đạt** tiêu chí D1.
- **Hit-Rate@N (train → test trên `1.120` user):**
  - `N = 5`: Luật kết hợp **`0,5509`** > Phổ biến nhất `0,5312`
  - `N = 10`: Luật kết hợp `0,6438` vs Phổ biến nhất `0,6518`
  - `N = 20`: Luật kết hợp **`0,7339`** > Phổ biến nhất `0,7321`

### 2.4. Phân cụm khán giả & Đồ thị phim (Chương 6 — Q2: **Chưa đạt** tiêu chí D1)
- **Phân cụm `6.040` user (18 chiều tỉ lệ thích thể loại, đã chuẩn hóa `StandardScaler`):** Chọn `k = 5`.
  - **KMeans:** `Silhouette = 0,1013`, `Davies-Bouldin = 2,3595` (tốt hơn Agglomerative Ward: `Sil = 0,0427`, `DB = 2,9779`; độ đồng thuận `ARI = 0,2619`). Vì `Silhouette = 0,1013 < 0,2`, Q2 **Chưa đạt** ngưỡng D1 (`Silhouette ≥ 0,2`).
  - **5 chân dung cụm:** Cụm 0 (`21,6%`, TB `3,188`), Cụm 1 (`23,3%`, TB `3,589`), Cụm 2 (`14,4%`, TB `3,864`), Cụm 3 (`16,6%`, TB `3,823`), Cụm 4 (`24,1%`, TB `4,096`).
- **Đồ thị phim (từ luật 1→1 mạnh `Lift ≥ 1,2, Kulc ≥ 0,5`):** `113` nút (phim), `307` cạnh (trọng số = Lift), chia thành **`10` cộng đồng Louvain**. Phim trung tâm nhất là ***Star Wars: Episode V - The Empire Strikes Back (1980)*** (`PageRank = 0,05407`, `Degree = 46`, `Betweenness = 0,27643`).

---

## 3. Giải thích kiến thức cốt lõi (để hiểu sâu & trả lời vấn đáp)

### 3.1. Luật kết hợp: Apriori, FP-growth và các độ đo
- **Tính chất Apriori (Apriori Principle):** *"Mọi tập con của một tập phổ biến đều phải phổ biến"*. Nhờ tính chất này, ở bước Prune, nếu một ứng viên cỡ $k$ có **bất kỳ** tập con cỡ $k-1$ nào không nằm trong $L_{k-1}$, ta loại ngay mà không cần quét dữ liệu.
- **Mẹo bitmask trong `src/apriori_scratch.py`:** Thay vì dùng vòng lặp kiểm tra `issubset()` trên từng giao dịch (rất chậm), mỗi phim được mã hóa thành một số nguyên nhị phân (`int` của Python hỗ trợ độ dài vô hạn) dài 6.037 bit — bit thứ $i$ bằng `1` nếu user $i$ thích phim đó. Đếm giao của 2 tập phim chỉ là phép toán bit `mask_a & mask_b` và `mask.bit_count()`, giúp code ngắn gọn mà tốc độ ngang `mlxtend.apriori` (`0,349s` tại `min_sup = 0,10`).
- **Apriori khác FP-growth ở đâu?**
  - **Apriori:** Sinh tập ứng viên theo từng mức $k$ (Join + Prune) và phải quét/đối chiếu lại dữ liệu nhiều lần.
  - **FP-growth:** Nén toàn bộ giao dịch vào cấu trúc cây tiền tố (**FP-tree**) chỉ qua 2 lần quét, sau đó khai phá đệ quy bằng cây điều kiện mà **không cần sinh ứng viên**, nên thường nhanh hơn nhiều khi `min_sup` rất nhỏ hoặc giao dịch dài.
- **Vì sao Confidence cao vẫn có thể là "luật giả"?**
  - Công thức: $\text{Conf}(A \to B) = P(B \mid A) = \frac{\text{sup}(A \cup B)}{\text{sup}(A)}$.
  - Nếu phim $B$ cực kỳ phổ biến (ví dụ `sup(B) = 0,50`), thì dù $A$ và $B$ **độc lập nhau**, $\text{Conf}(A \to B)$ vẫn đạt ~50%+.
  - Ví dụ thật trong dự án: `Who Framed Roger Rabbit? → American Beauty (1999)` có `Conf = 60,04%` nhưng `Lift` chỉ đạt **`1,27`** và `Kulczynski = 0,417` vì *American Beauty* vốn quá phổ biến (nên bị loại bởi ngưỡng `Kulc ≥ 0,5`).
- **Lift vs Kulczynski vs IR (Imbalance Ratio):**
  - $\text{Lift}(A \to B) = \frac{\text{sup}(AB)}{\text{sup}(A)\cdot\text{sup}(B)}$: $> 1$ là tương quan dương, $= 1$ là độc lập. Nhược điểm: **không bất biến null** (bị ảnh hưởng nếu thêm nhiều giao dịch không chứa cả $A$ lẫn $B$).
  - $\text{Kulc}(A, B) = \frac{1}{2}\left(\frac{\text{sup}(AB)}{\text{sup}(A)} + \frac{\text{sup}(AB)}{\text{sup}(B)}\right)$: trung bình confidence 2 chiều, **bất biến null** (không bị nhiễu bởi giao dịch không chứa $A, B$).
  - $\text{IR}(A, B) = \frac{|\text{sup}(A) - \text{sup}(B)|}{\text{sup}(A) + \text{sup}(B) - \text{sup}(AB)}$: đo độ lệch tần suất giữa $A$ và $B$ (`0` = cân bằng, `1` = rất lệch). Nếu `Kulc` cao mà `IR` cũng cao, mối liên hệ chỉ mạnh theo một chiều (phim hiếm kéo theo phim phổ biến).

### 3.2. Phân lớp: Lỗi rò rỉ nhãn cũ, cách `fit_transform_past` khắc phục & Độ đo đánh giá
- **Rò rỉ dữ liệu (Data Leakage) là gì?** Là việc đưa thông tin từ nhãn mục tiêu hoặc từ tương lai (những dữ liệu chưa xảy ra tại thời điểm dự đoán) vào đặc trưng đầu vào hoặc bước chọn mô hình/siêu tham số, làm điểm huấn luyện/CV cao giả tạo nhưng sai lệch khi đánh giá thật.
- **Lỗi rò rỉ nhãn cũ ở Notebook 04 và hậu quả:**
  - Trước đây, `TrainStatsFeatureBuilder` gọi `.fit(train_df)` trên toàn bộ tập `train` rồi gọi `.transform(train_df)` để tạo `X_train`. Khi đó, các đặc trưng tổng hợp (`user_mean_rating`, `user_like_rate`, `movie_mean_rating`, `movie_like_rate`, `u_like_<genre>`) của một dòng $i$ trong `train` **đã tính cả chính nhãn `Rating[i]` của dòng $i$ đó lẫn các đánh giá tương lai trong `train`**.
  - Đồng thời, `cross_val_score` chạy trực tiếp trên `X_train` đã bị rò rỉ đó (thay vì fit thống kê riêng trên phần train của từng fold). Hậu quả là điểm CV bị đội ảo lên tới **`0,8240–0,8311`**, trong khi điểm test thực tế tụt xuống **`0,7132–0,7390`**; ngoài ra mô hình tốt nhất lại bị chọn bằng cách nhìn `ROC-AUC` trên tập `test`.
- **Cách `fit_transform_past` và CV theo thời gian khắc phục (`src/features.py`, `04_phan_lop.ipynb`, `tests/test_no_leakage.py`):**
  1. **Chia tập theo `Timestamp` trước tiên:** 80% đánh giá cũ nhất làm `train_df`, 20% mới nhất làm `test_df`.
  2. **Đặc trưng nhân quả quá khứ (`fit_transform_past`):** Sắp xếp `train_df` theo `Timestamp` tăng dần, gom nhóm theo `(UserID, Timestamp)`, `(MovieID, Timestamp)` và `Timestamp`, rồi tính tổng tích lũy (`cumsum`) **trừ đi chính nhóm hiện tại**. Nhờ vậy, mọi đặc trưng của dòng $i$ **chỉ dùng các dòng có `Timestamp_j < Timestamp_i`** — tuyệt đối không dùng chính nhãn `Rating[i]` hay các dòng cùng/sau `Timestamp[i]`.
  3. **CV fit riêng từng fold:** Trong `TimeSeriesSplit(5)` trên `train_df`, mỗi fold tạo một `TrainStatsFeatureBuilder` mới, chỉ gọi `fit_transform_past` trên `fold_train` rồi `transform` trên `fold_val`. Toàn bộ siêu tham số (ngưỡng cơ sở b, `C` của Logistic, `(max_depth, min_samples_leaf)` của Random Forest, `k` của k-NN) và **mô hình tốt nhất** đều được chọn trên train/validation; tập `test` chỉ dùng đúng một lần ở cuối.
  4. **Kết quả sau sửa:** Điểm CV trở về thực chất (**`0,7331–0,7335`**) và nhờ không còn quá khớp vào nhãn nội mẫu, cả Logistic lẫn Random Forest đều tổng quát hóa lên tập test tốt hơn (**`0,7460`** và **`0,7461`**). Quy trình được kiểm chứng tự động bởi 4 test trong `tests/test_no_leakage.py`.
- **Vì sao không chỉ báo Accuracy?** Khi dữ liệu mất cân bằng (tập test có `56,12%` lớp 1), mô hình đoán tất cả là lớp 1 vẫn đạt `Accuracy = 56,12%` và `Recall = 1,00` nhưng vô dụng (`ROC-AUC = 0,50`). Cần dùng **F1-score** (cân bằng Precision & Recall) và **ROC-AUC / PR-AUC** (đo khả năng xếp hạng xác suất ở mọi ngưỡng).
- **k-NN tự cài (`src/knn_scratch.py`):** Dùng hằng đẳng thức $\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2ab^\top$ tính theo từng **lô (`batch_size = 512`)** để không tràn RAM, kết hợp `np.argpartition` ($O(N)$) thay vì `np.argsort` ($O(N \log N)$).

### 3.3. Phân cụm & Đồ thị phim
- **Vì sao phải chuẩn hóa (`StandardScaler`) trước KMeans?** Vì KMeans dùng khoảng cách Euclidean; nếu không chuẩn hóa, chiều thể loại có độ phân tán lớn sẽ chi phối hoàn toàn khoảng cách giữa các người dùng.
- **Elbow vs Silhouette vs Davies–Bouldin vs ARI:**
  - **Elbow:** Tìm điểm "khuỷu tay" nơi Inertia giảm chậm lại khi tăng $k$.
  - **Silhouette** ($\in [-1, 1]$, càng cao càng tốt): Đo mức độ một điểm gần cụm của mình hơn cụm lân cận gần nhất.
  - **Davies–Bouldin** ($\ge 0$, càng nhỏ càng tốt): Tỉ lệ giữa độ phân tán trong cụm và khoảng cách giữa các tâm cụm.
  - **ARI (Adjusted Rand Index):** Đo độ tương đồng giữa 2 kết quả phân cụm (KMeans vs Agglomerative) có hiệu chỉnh yếu tố ngẫu nhiên.
- **Độ trung tâm đồ thị (NetworkX):**
  - **Degree:** Số phim liên kết trực tiếp qua luật mạnh.
  - **PageRank:** Phim quan trọng nếu liên kết với nhiều phim quan trọng khác (trọng số `Lift`).
  - **Betweenness (xấp xỉ `k = 100`):** Tần suất một phim nằm trên đường đi ngắn nhất giữa các cặp phim khác → nhận diện phim "cầu nối".
  - **Louvain:** Tối ưu hóa *modularity* để chia đồ thị thành các cộng đồng gắn kết chặt bên trong và thưa liên kết ra ngoài.

---

## 4. Bộ câu hỏi ôn tập vấn đáp nhanh

1. **Tại sao phải lọc phim `< 200` lượt thích trước khi chạy Apriori?**
   → Vì phân phối MovieLens 1M có đuôi dài (`20%` phim chiếm `65,16%` lượt đánh giá); giữ hàng nghìn phim chỉ có vài lượt thích sẽ làm bùng nổ số lượng cột/ứng viên và sinh ra luật nhiễu.
2. **Tại sao chọn ngưỡng thích là `Rating >= 4` thay vì `Rating > user_mean`?**
   → Tỉ lệ nhãn cân bằng hơn (`57,52%` vs `54,30%`), dễ giải thích nghiệp vụ và **không phụ thuộc vào các đánh giá tương lai của user**, tránh rò rỉ dữ liệu khi chia tập theo thời gian.
3. **Nếu `Lift > 1` nhưng `Kulczynski` thấp hoặc `IR` cao thì sao?**
   → Đó là tương quan lệch một chiều (một phim rất hiếm đi kèm phim rất phổ biến); cần cẩn trọng khi gợi ý chiều ngược lại.
4. **Cách chống rò rỉ nhãn ở Notebook 04 được thiết kế như thế nào?**
   → Chia theo `Timestamp` (80/20) trước; trong train dùng `fit_transform_past` chỉ tính thống kê từ `Timestamp_j < Timestamp_i`; trong CV fit riêng từng fold; chọn mô hình và siêu tham số trên train; test chỉ dùng báo cáo cuối (`tests/test_no_leakage.py` kiểm chứng tự động).
5. **Tại sao Q2 và Q3 lại kết luận `Chưa đạt` trong `b7_1.csv`?**
   → Vì đối chiếu trung thực với đúng ngưỡng đã đặt ở D1: Q2 có `Silhouette = 0,1013 < 0,2` (do sở thích 18 thể loại giao thoa liên tục); Q3 có `Random Forest ROC-AUC = 0,7461 < 0,75` và `F1 = 0,7387` chưa vượt được `F1 = 0,7517` của mô hình cơ sở (b) điểm TB phim (do 47,7% tập test là user mới cold-start và cơ sở (b) có Recall rất cao `0,8903`).
