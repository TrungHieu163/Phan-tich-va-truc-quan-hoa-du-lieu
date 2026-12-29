# Diễn giải kết quả, nhận xét từng chương và khuyến nghị nghiệp vụ (PT10 — MovieLens 1M)

> Tài liệu tổng hợp phần nhận xét, diễn giải nghiệp vụ, chân dung cụm, phân tích lỗi và khuyến nghị dựa trên số liệu thực tế trong `results/summary.json` và `outputs/tables/b*.csv`. Các phần nhận xét cũ không còn đúng với số liệu mới được đánh dấu `[sinh viên viết]`.

---

## 1. Chương 2 — Nhận xét Hiểu dữ liệu
- **Chất lượng dữ liệu gốc rất tốt:** Trong 1.000.209 đánh giá của 6.040 người dùng trên 3.883 phim, không có giá trị thiếu, không trùng cặp `(UserID, MovieID)`, không lỗi khóa ngoại và toàn bộ mốc thời gian nằm đúng giai đoạn 2000–2003. Tuy nhiên có **177 phim (4,56%) chưa có bất kỳ đánh giá nào**, cần tách khỏi danh mục khai phá tương tác.
- **Thiên lệch tích cực (positivity bias):** Điểm trung bình đạt **3,582** (trung vị 4,0), trong đó điểm 4 sao chiếm cao nhất (**34,89%**) và nhóm "thích" (`Rating ≥ 4`) chiếm **57,52%**. Điều này phản ánh thói quen người dùng thường chọn xem những phim họ kỳ vọng thích từ trước.
- **Hiệu ứng đuôi dài (long-tail):** Chỉ **20% phim phổ biến nhất (741 phim) đã chiếm tới 65,16%** tổng số lượt đánh giá. Đây là căn cứ trực tiếp để lọc bỏ phim quá ít lượt thích trước khi khai phá luật kết hợp nhằm tránh nhiễu và bùng nổ tổ hợp.
- **Khác biệt theo nhân khẩu học:** Nhóm tuổi lớn hơn (đặc biệt 56+) có xu hướng chấm điểm trung bình cao hơn nhóm trẻ (<18 và 18–24), cho thấy độ tuổi là yếu tố hành vi đáng lưu ý khi cá nhân hóa gợi ý.

## 2. Chương 3 — Nhận xét Chuẩn bị dữ liệu
- **Lựa chọn ngưỡng "thích" (`Rating >= 4` so với `Rating > user_mean`):** Dù hai cách cho tỉ lệ thích khá gần nhau (**57,52%** vs **54,30%**), ngưỡng cố định `Rating >= 4` được chọn vì: (i) có ý nghĩa nghiệp vụ rõ ràng (4–5 sao là hài lòng), và (ii) **không phụ thuộc vào các đánh giá tương lai của người dùng**, đảm bảo không gây rò rỉ dữ liệu khi chia tập theo thời gian ở bài toán phân lớp.
- **Kiểm tra dư thừa:** Kiểm định $\chi^2$ giữa nhóm tuổi (`AgeGroup`) và nghề nghiệp (`Occupation`) cho **Cramér's V = 0,4353** ($p < 10^{-300}$), thể hiện mối liên hệ trung bình–mạnh hợp lý về mặt thực tế (ví dụ học sinh K-12 tập trung ở nhóm <18, sinh viên ĐH ở nhóm 18–24, nghỉ hưu ở nhóm 56+). Hai thuộc tính này bổ trợ nhưng không hoàn toàn trùng lặp.
- **Giảm chiều TruncatedSVD:** Trên ma trận thưa đã khử trung bình người dùng, 20 thành phần đầu giữ **14,83%** phương sai và 50 thành phần giữ **22,09%** phương sai — đặc trưng phổ biến của ma trận tương tác người dùng–phim có độ thưa rất cao (~95,5%).

## 3. Chương 4 — Diễn giải Luật kết hợp (Q1)
- **Đối chiếu thuật toán tự cài:** Hàm `apriori_scratch` tự cài đặt cho **số tập phổ biến và giá trị support khớp 100%** với `mlxtend.apriori` trên mọi mốc `min_sup` từ 0,20 xuống 0,10 (tại `min_sup = 0,10` cả hai đều tìm được 3.202 tập phổ biến trong 0,349 giây), khẳng định tính đúng đắn của logic sinh ứng viên (Join) và tỉa (Prune).
- **Lựa chọn ngưỡng:** Lọc phim có ≥ 200 lượt thích giữ lại **827 phim** nhưng bảo toàn phần lớn tương tác của **6.037 giao dịch**. Mốc `min_sup = 0,08` và `min_conf = 0,60` tạo ra **10.445 luật**, sau khi lọc `Lift ≥ 1,2` và `Kulczynski ≥ 0,5` còn **4.520 luật mạnh** (trong đó **319 luật 1→1**).
- **Ý nghĩa nghiệp vụ của top luật mạnh (`b4_4.csv`):**
  1. *Hiệu ứng chuỗi phim / franchise:* Nổi bật nhất là cặp hoạt hình *Wallace & Gromit* (`A Close Shave` ↔ `The Wrong Trousers`, `Lift = 6,20`, `Kulc = 0,735`, `IR = 0,226`), kế đến là *Lethal Weapon 2 → Lethal Weapon* (`Conf = 88,3%`, `Lift = 4,56`), *Star Trek IV → Star Trek II* (`Lift = 4,45`) và *Indiana Jones* (`Lift = 3,56`).
  2. *Hiệu ứng đạo diễn / nhóm sáng tạo:* Hai luật của đạo diễn Alfred Hitchcock (`Vertigo → Rear Window`, `Lift = 4,47`; `Vertigo → North by Northwest`, `Lift = 3,30`) và nhóm hài *Monty Python* (`Life of Brian → Holy Grail`, `Conf = 83,9%`, `Lift = 3,72`) cho thấy người dùng gắn bó mạnh với phong cách đạo diễn/tác giả.
  3. *Hiệu ứng gu tinh tế vượt ngoài franchise:* Cặp `Rushmore (1998) → Election (1999)` (`Lift = 3,27`, `IR = 0,215`) cùng dòng hài châm biếm học đường độc lập cuối thập niên 1990 — minh chứng giá trị khám phá của luật kết hợp.
- **Minh họa luật giả (vì sao cần Lift & Kulczynski):** Luật `Who Framed Roger Rabbit? (1988) → American Beauty (1999)` có `Confidence = 60,04%` nhưng `Lift` chỉ đạt **1,27** (với `IR = 0,528`, `Kulczynski = 0,417`). Nguyên nhân là *American Beauty (1999)* vốn quá phổ biến trong toàn bộ dữ liệu nên xác suất người dùng bất kỳ thích phim này đã rất cao; nếu chỉ lọc theo `Confidence` sẽ dẫn đến gợi ý lặp lại phim bom tấn thay vì gợi ý đúng gu.

## 4. Chương 5 — Nhận xét Phân lớp, Phân tích lỗi & Hit-Rate@N (Q3)
- **Chia tập theo thời gian & chống rò rỉ:** Khi chia 80% cũ nhất làm train (800.167 dòng) và 20% mới nhất làm test (200.042 dòng), tập test xuất hiện tới **95.502 dòng (47,7%) từ người dùng mới chưa có trong train** và **115 dòng từ phim mới**. `[sinh viên viết]`
- **So sánh các mô hình (`b5_2.csv`):**
  - **Random Forest (depth=8, leaf=50)** được chọn là mô hình tốt nhất theo CV trên train (`CV ROC-AUC = 0,7335 ± 0,0082`), đạt trên tập test **ROC-AUC = 0,7461**, **PR-AUC = 0,7704**, **F1 = 0,7387**, **Accuracy = 0,6916**, **Precision = 0,7040** (`Cơ sở (a) lớp đa số`: `ROC-AUC = 0,5000`, `Accuracy = 0,5612`, `F1 = 0,7189`; `Cơ sở (b) điểm TB phim ≥ 3,2`: `ROC-AUC = 0,7335`, `F1 = 0,7517`). `[sinh viên viết]`
  - **Hồi quy Logistic (C=0,01)** đạt `CV ROC-AUC = 0,7331 ± 0,0082`, trên test đạt `ROC-AUC = 0,7460`, `PR-AUC = 0,7689`, `Precision = 0,7018`, `F1 = 0,7398`, `Accuracy = 0,6913`. `[sinh viên viết]`
  - **k-NN tự cài đặt (`k=25`, mẫu 20k/5k)** khớp **100,0%** với `KNeighborsClassifier` của `scikit-learn` trên mọi chỉ số (`Accuracy = 0,6688`, `F1 = 0,7324`, `ROC-AUC = 0,7224`, `val = 0,7064`).
- **Phân tích lỗi (`b5_error_analysis.csv`):** Theo độ phổ biến phim trong train, tỉ lệ lỗi cao nhất ở phim chưa gặp (`43,48%` trên 115 mẫu) và phim ít đánh giá 1–20 lượt (`36,27%` trên 2.691 mẫu), so với phim 21–200 lượt (`29,68%`) và >200 lượt (`31,06%`). Theo lịch sử người dùng trong train, tỉ lệ lỗi lần lượt là: user mới (`31,85%` trên 95.502 mẫu), ít 1–20 lượt (`28,60%` trên 11.236 mẫu), trung bình 21–100 lượt (`30,21%` trên 26.939 mẫu), nhiều >100 lượt (`30,04%` trên 66.365 mẫu). `[sinh viên viết]`
- **Đánh giá gợi ý Top-N (`Hit-Rate@10`):** Trên 1.120 người dùng có lịch sử ở cả train và test, gợi ý theo luật kết hợp (kèm fallback phổ biến) đạt **Hit-Rate@10 = 0,6438**, tương đương đường cơ sở Top-10 phim phổ biến (**0,6518**). Điều này cho thấy ở ngưỡng `min_sup = 0,08`, luật kết hợp tạo ra gợi ý **cá nhân hóa và đa dạng hơn** (nhiều phim franchise/cùng đạo diễn), nhưng bị giới hạn độ phủ ở các phim ít phổ biến; cần hạ `min_sup` cục bộ hoặc kết hợp với mô hình xếp hạng (Random Forest / Matrix Factorization) để vượt trội cả về độ chính xác lẫn độ phủ.

## 5. Chương 6 — Nhận xét Phân cụm khán giả & Đồ thị phim (Q2)
- **Đánh giá thuật toán phân cụm (`b6_1.csv`):** Trên 6.040 người dùng đã chuẩn hóa theo 18 thể loại tại `k = 5`, **KMeans** vượt trội **Agglomerative Ward** ở cả hai chỉ số nội tại (`Silhouette = 0,1013` vs `0,0427`; `Davies–Bouldin = 2,3595` vs `2,9779`), với mức đồng thuận giữa hai thuật toán `ARI = 0,2619`. Giá trị Silhouette ở mức thấp (~0,10) là đặc trưng bình thường của dữ liệu hành vi 18 chiều vì sở thích điện ảnh giao thoa liên tục thay vì tách rời thành các đảo biệt lập (theo ngưỡng D1 `Silhouette ≥ 0,2`, Q2 ở mức `Chưa đạt`).
- **5 chân dung khán giả (`b6_2.csv`):**
  - **Cụm 0 (21,6%) — Khán giả khó tính / chọn lọc:** Điểm TB thấp nhất (3,188), tỉ lệ thích thấp đều các thể loại.
  - **Cụm 1 (23,3%) — Khán giả phim kinh điển & chiều sâu:** Nổi bật ở *Film-Noir* (73,2%), *Drama*, *War*, tỉ lệ nam cao (74,6%), điểm TB 3,589.
  - **Cụm 2 (14,4%) — Khán giả gia đình & cảm xúc:** Tỉ lệ nữ cao nhất (38,3%), yêu thích mạnh *Children's* (74,7%) cùng *Drama/War*, điểm TB 3,864.
  - **Cụm 3 (16,6%) — Khán giả kịch tính & giật gân:** Nổi bật ở *Thriller* (72,7%), *War*, *Drama*, điểm TB 3,823.
  - **Cụm 4 (24,1%) — Khán giả dễ tính & yêu chính kịch–hình sự:** Cụm đông nhất, điểm TB cao nhất (4,096), tỉ lệ thích > 82% ở *War*, *Drama*, *Crime*.
- **Đồ thị phim & cộng đồng Louvain (`b6_3.csv`, `b6_communities.csv`):** Đồ thị gồm **113 phim** và **307 cạnh mạnh**, phân rã thành **10 cộng đồng Louvain** bám sát các dòng phim lớn. Phim trung tâm nhất theo PageRank là **Star Wars: Episode V - The Empire Strikes Back (1980)** (`PageRank = 0,05407`, `Degree = 46`, `Betweenness = 0,27643`), đóng vai trò "cầu nối" kết nối lượng lớn khán giả khoa học viễn tưởng – phiêu lưu sang các dòng phim kinh điển khác.

## 6. Chương 7 — Khuyến nghị nghiệp vụ & Hạn chế
### Khuyến nghị triển khai cho dịch vụ xem phim
1. **Xây dựng kệ "Xem tiếp theo bộ / cùng đạo diễn" bằng luật kết hợp mạnh (Lift ≥ 1,2, Kulc ≥ 0,5):** Tận dụng ngay 319 luật 1→1 (như *Wallace & Gromit*, *Lethal Weapon*, *Star Trek*, *Alfred Hitchcock*) ở màn hình kết thúc phim để tăng tỉ lệ xem liên tiếp mà không gây nhàm chán bằng các phim quá đại trà.
2. **Cá nhân hóa trang chủ theo 5 cụm khán giả:** Đẩy phim kinh điển/*Film-Noir* cho Cụm 1, phim gia đình/*Children's* cho Cụm 2, phim *Thriller* cho Cụm 3; riêng Cụm 0 (khán giả khó tính) chỉ gợi ý các phim có điểm TB và xác suất dự đoán từ Random Forest ở ngưỡng cao.
3. **Kết hợp mô hình lai (Hybrid):** Dùng **Luật kết hợp** để tạo ứng viên (candidate generation) khi phim nằm trong 113 phim lõi, kết hợp **Random Forest** để xếp hạng xác suất thích, và dùng **Top phổ biến theo cụm tuổi/giới tính** làm phương án dự phòng cho 47,7% trường hợp người dùng mới (cold-start).

### Hạn chế và hướng phát triển
- Dữ liệu MovieLens 1M thu thập giai đoạn 2000–2003, thiếu dữ liệu ngữ cảnh thời gian thực (thiết bị, thời lượng xem thực tế, tỉ lệ bỏ dở).
- Ngưỡng `min_sup = 0,08` tập trung vào nhóm phim phổ biến (827/3.706 phim), chưa phủ hết phim đuôi dài.
- Hướng mở rộng: thử nghiệm lọc cộng tác phân rã ma trận (ALS/SVD++) kết hợp đặc trưng nội dung (diễn viên, đạo diễn, tóm tắt phim) để xử lý tốt hơn bài toán cold-start.
