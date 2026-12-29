# Quan sát số liệu thô (KHÔNG kèm diễn giải nghiệp vụ)

> Tệp này chỉ tổng hợp các con số đo được từ dữ liệu thật. Sinh viên tự viết phần nhận xét, diễn giải ý nghĩa nghiệp vụ và khuyến nghị trong báo cáo.

## Chương 2 — Hiểu dữ liệu (số liệu thô)
- Tổng số đánh giá: 1,000,209; số người dùng: 6,040; số phim trong movies.dat: 3,883, trong đó 3,706 phim có đánh giá và 177 phim chưa có đánh giá.
- Không có giá trị thiếu, không có trùng cặp (UserID, MovieID), không có lỗi khóa ngoại, không có Rating ngoài 1–5, không có Timestamp ngoài 2000–2003.
- Điểm trung bình toàn tập: 3.582 (ĐLC 1.117, trung vị 4.0); điểm 4 sao chiếm 34.9%; tỉ lệ Rating ≥ 4 là 57.52%.
- Số đánh giá/người dùng có trung vị 96 (min 20, max 2314).
- Top 20% phim (741 phim) chiếm 65.16% tổng lượt đánh giá; trung vị lượt đánh giá/phim là 124.

## Chương 3 — Chuẩn bị dữ liệu (số liệu thô)
- Sau khi lọc phim chưa có đánh giá, còn 3,706 phim hoạt động (loại 177 phim); 100% phim có ReleaseYear.
- Cách A (Rating ≥ 4) cho 575,281 lượt thích (57.52%); Cách B (Rating > TB user) cho 543,158 lượt thích (54.30%).
- Kiểm định χ² giữa AgeGroup và Occupation cho Cramér's V = 0.4353 (p = 0.00e+00).
- TruncatedSVD trên ma trận thưa RatingCentered: k = 20 giữ 14.83% phương sai, k = 50 giữ 22.09% phương sai.

## Chương 4 — Luật kết hợp (số liệu thô)
- CSDL giao dịch sau lọc phim ≥ 200 lượt thích: 6,037 giao dịch, 827 phim, độ dài TB 73.71 phim/giao dịch.
- Tại min_sup=0.08, min_conf=0.60: thu được 8,986 tập phổ biến và 10,445 luật; sau lọc Lift≥1.2 & Kulc≥0.5 còn 4,520 luật (319 luật 1→1).
- Luật 1→1 có Lift cao nhất: 'Close Shave, A (1995)' → 'Wrong Trousers, The (1993)' (sup=0.085, conf=0.842, lift=6.20, Kulc=0.735).

## Chương 5 — Phân lớp & dự đoán (số liệu thô)
- Chia tập theo thời gian 80/20: train=800,167 dòng (tỉ lệ thích 57.87%), test=200,042 dòng (tỉ lệ thích 56.12%). Trong test có 95,502 dòng từ user mới và 115 dòng từ phim mới.
- Mô hình tốt nhất trên toàn bộ test là Random Forest (depth=8, leaf=50): ROC-AUC = 0.7461, F1 = 0.7387 (so với Cơ sở lớp đa số: Accuracy=0.5612, ROC-AUC=0.5000).
- Hit-Rate@10 trên 1,120 user có lịch sử ở cả train & test: Luật kết hợp = 0.6438, Phổ biến nhất = 0.6518.

## Chương 6 — Phân cụm & Đồ thị phim (số liệu thô)
- Phân cụm 6,040 người dùng với k=5: KMeans đạt Silhouette=0.1013, Davies-Bouldin=2.3595; Agglomerative Ward đạt Silhouette=0.0427, DB=2.9779; ARI giữa hai thuật toán = 0.2619.
- Đồ thị phim từ luật mạnh (Lift≥1.2, Kulc≥0.5): 113 nút, 307 cạnh, chia thành 10 cộng đồng Louvain.
- Phim có PageRank cao nhất: 'Star Wars: Episode V - The Empire Strikes Back (1980)' (PageRank=0.05407, Degree=46).
