# AGENTS.md — Hướng dẫn cho AI Coding Agent

> Dự án: **PT10 — Phân tích hành vi xem phim và gợi ý dựa trên luật kết hợp** (MovieLens 1M)
> Học phần: Phân tích và trực quan hóa dữ liệu (004759) — Trường ĐH Điện lực
> Sản phẩm đi kèm: `BaoCao_PT10_MovieLens.docx` (khung báo cáo, các ô vàng `[…]` chờ số liệu)

Đọc toàn bộ file này **trước khi làm bất cứ việc gì**. Khi có mâu thuẫn, thứ tự ưu tiên là: (1) Yêu cầu của người dùng trong phiên làm việc, (2) Liêm chính, (3) phần còn lại của file.

---

## 0. Bối cảnh ngắn

- Đây là **bài thi báo cáo chuyên đề** tính 70% điểm học phần, chấm theo phiếu A1–A7 + trình bày + vấn đáp cá nhân. Vấn đáp sẽ hỏi trực tiếp vào code và quyết định xử lý dữ liệu của từng thành viên.
- Nhóm đóng vai nhóm phân tích của một dịch vụ xem phim trực tuyến, đi theo CRISP-DM: câu hỏi nghiệp vụ → dữ liệu → mẫu/luật → phân lớp → phân cụm/đồ thị → dashboard → khuyến nghị.
- Ba câu hỏi nghiệp vụ (đã đặt trong báo cáo, Bảng 1.1):
  - **Q1.** Phim nào thường được thích cùng nhau? (luật kết hợp)
  - **Q2.** Có những nhóm khán giả nào? (phân cụm, đồ thị phim)
  - **Q3.** Có dự đoán được người dùng thích một phim không? (phân lớp)
- Máy người dùng: CPU AMD Ryzen AI 7 H 350, 32 GB RAM, **không có GPU rời** → dùng ma trận thưa (`scipy.sparse`), lấy mẫu phân tầng khi cần, không dùng deep learning.

---

## 1. QUY TẮC LIÊM CHÍNH HỌC THUẬT (BẮT BUỘC)

Đề cương cho phép dùng AI để giải thích khái niệm, gỡ lỗi, rà văn phong, **nhưng cấm dùng AI sinh toàn bộ phần phải tự lập trình và phần diễn giải kết quả**, và bắt buộc khai báo. Agent phải tuân thủ như sau.

### 1.1. Agent KHÔNG được tự viết hoàn chỉnh

| Phần | Lý do | Agent được làm gì thay thế |
|---|---|---|
| **Thuật toán Apriori hoặc FP-growth tự cài** (`src/apriori_scratch.py`) | Mục 3.1 đề cương: bắt buộc tự lập trình | Tạo **khung file**: chữ ký hàm, docstring, `# TODO(sinh viên)`, và bộ **test đối chiếu** với `mlxtend`. Giải thích nguyên lý/giả mã khi được hỏi. Review, chỉ ra lỗi khi sinh viên tự viết xong. |
| **Thuật toán phân lớp tự cài** (k-NN, `src/knn_scratch.py`) | Mục 3.1 đề cương | Như trên: khung + test đối chiếu `KNeighborsClassifier`. |
| **Nhận xét/diễn giải kết quả** (đoạn “Diễn giải”, “Nhận xét” trong báo cáo, ý nghĩa nghiệp vụ của luật, chân dung cụm, khuyến nghị) | Mục 3.5 đề cương | Xuất **số liệu, bảng, hình** và một file gợi ý các **quan sát số liệu thô** (`results/observations_raw.md`: “cụm 2 có tỉ lệ Drama 41%”, không kèm kết luận nghiệp vụ). Sinh viên tự viết nhận xét. |

Nếu người dùng yêu cầu agent “viết luôn” các phần trên: **từ chối nhẹ nhàng**, nhắc rằng đề cương cấm và vấn đáp sẽ hỏi trực tiếp, rồi chuyển sang chế độ hướng dẫn (giải thích từng bước, đặt câu hỏi gợi mở, review code sinh viên viết). Không viết “bản mẫu gần hoàn chỉnh” để sinh viên chép.

### 1.2. Agent ĐƯỢC làm (và nên làm)

- Tải/đọc dữ liệu, tiền xử lý, báo cáo sức khỏe dữ liệu, thống kê mô tả.
- Dùng **thư viện** cho phần còn lại: `mlxtend` (đối chiếu), `scikit-learn` (logistic, KMeans, Agglomerative, SVD, metrics), `NetworkX`, `matplotlib/seaborn/plotly`.
- Vẽ biểu đồ, xuất bảng, dựng dashboard Streamlit, viết README/requirements, notebook chạy lại được.
- Viết test, kiểm tra rò rỉ dữ liệu, kiểm tra tái lập.
- Điền **số liệu thuần túy** vào các ô vàng của báo cáo (mục 9) — không điền câu nhận xét.

### 1.3. Nhật ký sử dụng AI

Mỗi lần agent đóng góp, ghi một dòng vào `docs/AI_USAGE.md`:

```
| Ngày | Công cụ/agent | Mục đích | File/phần bị ảnh hưởng | Ghi chú (sinh viên đã xem/sửa) |
```

Nội dung này là nguồn cho **Phụ lục C — Khai báo sử dụng công cụ AI** của báo cáo. Không được che giấu hay ghi thiếu.

### 1.4. Không bịa số liệu

- Mọi con số trong báo cáo/dashboard phải sinh ra từ code chạy trên dữ liệu thật. **Không điền số ước chừng, số “hợp lý”, số lấy từ trí nhớ.**
- Nếu chưa chạy được, để nguyên ô vàng và nói rõ chưa có số liệu.
- Mọi số được ghi vào `results/summary.json` cùng tên khóa (mục 9) để truy vết.

---

## 2. Môi trường & quy ước chung

- Python **3.11** (hoặc 3.10+). Tạo môi trường ảo `.venv`.
- Thư viện: `pandas`, `numpy`, `scipy`, `scikit-learn`, `mlxtend`, `statsmodels`, `networkx`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `pyarrow`, `jupyter`, `nbconvert`, `pytest`.
- **Ghim phiên bản** vào `requirements.txt` (`pip freeze` sau khi chạy ổn). API `mlxtend.association_rules` thay đổi giữa các phiên bản (một số bản yêu cầu thêm tham số `num_itemsets`) → **kiểm tra chữ ký hàm của phiên bản đã cài** (`help(association_rules)`) trước khi gọi, không đoán.
- **`random_state = 42`** ở mọi nơi có ngẫu nhiên (`numpy`, `sklearn`, `KMeans`, `train_test_split`, `networkx` seed…). Khai báo một hằng `SEED = 42` trong `src/config.py`.
- Ngôn ngữ: code/biến/tên hàm bằng tiếng Anh; **comment, docstring, tiêu đề biểu đồ, nhãn trục bằng tiếng Việt**.
- Đường dẫn dùng `pathlib`, không hard-code đường dẫn tuyệt đối.
- Không commit dữ liệu gốc (giấy phép GroupLens cấm phân phối lại): thêm `data/raw/` vào `.gitignore`, chỉ nộp **script tải**.

---

## 3. Cấu trúc repo (tạo đúng như sau)

```
BCCD_004759_<Lop>_Nhom<XX>_PT10/
├── AGENTS.md
├── README.md                  # hướng dẫn chạy từ đầu đến cuối
├── requirements.txt
├── .gitignore
├── data/
│   ├── download_ml1m.py       # tải + giải nén ml-1m vào data/raw/
│   ├── raw/                   # (không commit) ratings.dat, users.dat, movies.dat
│   └── processed/             # parquet đã xử lý (có thể nộp)
├── src/
│   ├── config.py              # SEED, đường dẫn, ngưỡng, hằng
│   ├── io_utils.py            # đọc 3 tệp, ánh xạ mã tuổi/nghề/thể loại
│   ├── features.py            # thuộc tính mới (CHỈ fit trên train)
│   ├── metrics_rules.py       # lift, Kulczynski, cosine, IR (tính từ support)
│   ├── apriori_scratch.py     # ★ SINH VIÊN TỰ VIẾT (agent chỉ tạo khung)
│   ├── knn_scratch.py         # ★ SINH VIÊN TỰ VIẾT (agent chỉ tạo khung)
│   └── plotting.py            # style chung cho biểu đồ
├── notebooks/
│   ├── 01_hieu_du_lieu.ipynb
│   ├── 02_chuan_bi_du_lieu.ipynb
│   ├── 03_luat_ket_hop.ipynb
│   ├── 04_phan_lop.ipynb
│   ├── 05_phan_cum_do_thi.ipynb
│   └── 06_danh_gia_trien_khai.ipynb
├── tests/
│   ├── test_apriori_vs_mlxtend.py
│   └── test_knn_vs_sklearn.py
├── app.py                     # dashboard Streamlit
├── outputs/
│   ├── tables/                # b2_3.csv, b4_4.csv ... (xem mục 9)
│   └── figures/               # h2_1.png, h4_2.png ...
├── results/
│   ├── summary.json           # mọi con số chính (nguồn cho báo cáo)
│   └── observations_raw.md    # quan sát số liệu thô, KHÔNG diễn giải nghiệp vụ
└── docs/
    └── AI_USAGE.md
```

Mỗi notebook chạy **độc lập theo thứ tự**, đọc đầu vào từ `data/processed/` hoặc `outputs/`, ghi đầu ra rõ ràng. Có thể `Restart & Run All` không lỗi.

---

## 4. Dữ liệu MovieLens 1M

- Nguồn: GroupLens, tải tại `https://files.grouplens.org/datasets/movielens/ml-1m.zip` (trang mô tả: `https://grouplens.org/datasets/movielens/1m/`). Chỉ dùng cho học tập; ghi nguồn và trích dẫn Harper & Konstan (2015).
- 3 tệp, phân cách bằng `::`:

```python
ratings = pd.read_csv(p/"ratings.dat", sep="::", engine="python",
                      names=["UserID","MovieID","Rating","Timestamp"])
users   = pd.read_csv(p/"users.dat", sep="::", engine="python",
                      names=["UserID","Gender","Age","Occupation","Zip"])
movies  = pd.read_csv(p/"movies.dat", sep="::", engine="python",
                      names=["MovieID","Title","Genres"], encoding="latin-1")
```

- `Rating`: 1–5 (nguyên). `Timestamp`: giây Unix. Mỗi người dùng có ≥ 20 đánh giá.
- `Age` là **mã**: 1 (<18), 18 (18–24), 25 (25–34), 35 (35–44), 45 (45–49), 50 (50–55), 56 (56+).
- `Occupation` là mã 0–20: 0 khác, 1 học thuật/giáo dục, 2 nghệ sĩ, 3 văn phòng/hành chính, 4 sinh viên đại học/sau đại học, 5 chăm sóc khách hàng, 6 bác sĩ/y tế, 7 quản lý/điều hành, 8 nông dân, 9 nội trợ, 10 học sinh K-12, 11 luật sư, 12 lập trình viên, 13 nghỉ hưu, 14 bán hàng/marketing, 15 nhà khoa học, 16 tự kinh doanh, 17 kỹ thuật viên/kỹ sư, 18 thợ thủ công, 19 thất nghiệp, 20 nhà văn.
- `Genres` đa trị ngăn cách bởi `|`, 18 thể loại: Action, Adventure, Animation, Children's, Comedy, Crime, Documentary, Drama, Fantasy, Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller, War, Western.
- Năm phát hành nằm cuối `Title` dạng `(1995)` → tách bằng regex `\((\d{4})\)\s*$`.
- **Không giả định** số dòng/số phim: luôn đếm bằng code và ghi vào `results/summary.json` (ví dụ `n_ratings`, `n_users`, `n_movies_file`, `n_movies_rated`).

---

## 5. Pipeline theo giai đoạn

Mỗi giai đoạn liệt kê **việc**, **đầu ra** và **tiêu chí chấp nhận**. Mã bảng/hình (`b2_3`, `h4_2`…) khớp số thứ tự trong báo cáo `.docx` (mục 9).

### 5.1. Notebook 01 — Hiểu dữ liệu (Chương 2, D2)

Việc:
- Đọc 3 tệp; đếm số dòng/cột; kiểu dữ liệu; thang đo.
- **Báo cáo sức khỏe dữ liệu TRƯỚC xử lý** (Bảng 2.3): thiếu theo cột, dòng trùng, trùng cặp (UserID, MovieID), Rating ngoài 1–5, khóa ngoại không khớp, phim chưa có đánh giá, Genres rỗng/không hợp lệ, Timestamp ngoài 2000–2003.
- Thống kê mô tả (Bảng 2.4): trung bình, trung vị, độ lệch chuẩn, Q1, Q3 cho điểm, số đánh giá/người dùng, số đánh giá/phim.
- Hình 2.1 (phân bố điểm), 2.2 (đuôi dài số lượt đánh giá/phim, trục log), 2.3 (điểm TB theo nhóm tuổi × giới tính).

Chấp nhận: mọi ô số liệu có giá trị thật; không ngầm sửa dữ liệu ở bước này.

### 5.2. Notebook 02 — Chuẩn bị dữ liệu (Chương 3, D3)

Việc:
- Làm sạch (Bảng 3.1: vấn đề – cách xử lý – lý do – **số liệu trước/sau**).
- **So sánh 2 cách xử lý ở cột quan trọng** (Bảng 3.2): ngưỡng “thích” (A) `Rating >= 4` và (B) cao hơn trung bình của chính người dùng; so số giao dịch, độ dài giao dịch TB, số tập phổ biến ở cùng `min_sup`, tỉ lệ nhãn “thích”.
- Tích hợp 3 bảng, kiểm tra bảo toàn số dòng sau khi nối; kiểm tra dư thừa bằng Pearson (thuộc tính số dẫn xuất) và χ² + Cramér’s V (nhóm tuổi × nghề).
- Chuyển hóa: khử thói quen chấm điểm (trừ TB/z-score theo user), rời rạc hóa, tách năm phát hành → thập niên, multi-hot thể loại, vector tỉ lệ thích theo thể loại.
- Giảm chiều bằng `TruncatedSVD` trên ma trận thưa user × movie; vẽ phương sai tích lũy (Hình 3.1) và chọn số thành phần có căn cứ.
- **Báo cáo sức khỏe SAU xử lý** (Bảng 3.3) đối chiếu với Bảng 2.3.

Chấp nhận: mỗi quyết định xử lý có lý do bằng văn bản trong notebook và số liệu trước/sau.

### 5.3. Notebook 03 — Luật kết hợp (Chương 4, D4a) — trọng tâm 0,75 điểm

Việc:
- Dựng CSDL giao dịch: **mỗi user = 1 giao dịch, item = phim user chấm ≥ 4** (theo cách đã chọn ở 5.2). Lọc phim có ≥ N lượt thích (N chọn bằng khảo sát; ghi vào `config.py`). Bảng 4.1 thống kê CSDL giao dịch.
- **Chỉ tạo khung** `src/apriori_scratch.py`:

```python
def apriori_scratch(transactions, min_sup):
    """Trả về dict {frozenset(itemset): support}.
    TODO(sinh viên): tự cài đặt Apriori (join + tỉa theo tính chất Apriori + đếm support).
    """
    raise NotImplementedError
```

- Test đối chiếu `tests/test_apriori_vs_mlxtend.py`: cùng dữ liệu, cùng `min_sup` → **tập phổ biến và support khớp** với `mlxtend.apriori` và `fpgrowth` (sai số float < 1e-9); in số tập phổ biến mỗi bên.
- Bảng 4.2: số tập phổ biến (tự cài / mlxtend) và **thời gian chạy** của Apriori tự cài, `mlxtend.apriori`, `fpgrowth` theo từng `min_sup`.
- Khảo sát `min_sup` (lưới ví dụ 5–20%) và `min_conf` (0,5–0,9): đồ thị số tập phổ biến/số luật theo ngưỡng (Hình 4.1). Ghi lại ngưỡng được chọn và dữ liệu làm căn cứ (điểm khuỷu).
- `src/metrics_rules.py`: tự tính **lift, cosine, Kulczynski, IR** từ `support(A)`, `support(B)`, `support(A∪B)`:
  - `lift = sup(AB) / (sup(A)·sup(B))`
  - `cosine = sup(AB) / sqrt(sup(A)·sup(B))`
  - `Kulc = 0.5·(sup(AB)/sup(A) + sup(AB)/sup(B))`
  - `IR = |sup(A) − sup(B)| / (sup(A) + sup(B) − sup(AB))`
  - Đối chiếu chéo với cột tương ứng của `mlxtend` nếu phiên bản có.
- Lọc luật bằng lift và Kulczynski; Bảng 4.3 (số luật trước/sau từng bước lọc); Hình 4.2 (scatter support–confidence tô màu lift); Bảng 4.4 (≥ 5 luật cho sinh viên diễn giải — agent chỉ xuất số, cột “Diễn giải nghiệp vụ” để trống); Hình 4.3 (mạng luật).
- Kiểm định χ² cho các luật được chọn (tùy chọn nhưng nên có).

Chấp nhận: bản tự cài **khớp 100%** với `mlxtend`; có ≥ 5 luật thỏa lift/Kulc; có ít nhất 1–2 ví dụ luật confidence cao nhưng lift ≈ 1 (luật giả do phim phổ biến) để sinh viên minh họa.

### 5.4. Notebook 04 — Phân lớp & dự đoán (Chương 5, D4b)

Bài toán: dự đoán `y = 1` nếu `Rating >= 4` cho cặp (user, movie).

**Chống rò rỉ dữ liệu là tiêu chí sống còn** (rò rỉ ⇒ A4 “Chưa đạt”):
1. **Chia train/test theo thời gian trước tiên** (ví dụ 80% đánh giá cũ nhất làm train, 20% mới nhất làm test) — dựa trên `Timestamp`.
2. **Mọi thống kê tổng hợp** (điểm TB phim, điểm TB user, tỉ lệ thích theo thể loại, độ phổ biến phim) **chỉ tính trên train** rồi áp sang test. Phim/người dùng chưa gặp trong train → giá trị mặc định tính từ train (và ghi lại số lượng).
3. Chuẩn hóa, mã hóa, chọn đặc trưng: `fit` trên train, `transform` test (dùng `Pipeline`/`ColumnTransformer`).
4. Chọn tham số bằng **k-fold (k=5) trên train** (với dữ liệu có thứ tự thời gian, ưu tiên `TimeSeriesSplit` hoặc ghi rõ lý do dùng `StratifiedKFold`). **Tuyệt đối không dùng test để chọn tham số.**
5. Viết một `tests/test_no_leakage.py` kiểm tra: `max(train.Timestamp) <= min(test.Timestamp)` và các thống kê train không chứa thông tin từ test.

Mô hình:
- **Cơ sở (a)**: luôn đoán lớp đa số. **Cơ sở (b)**: đoán “thích” nếu điểm TB phim (từ train) vượt ngưỡng.
- **k-NN tự cài** (`src/knn_scratch.py`, ★ sinh viên tự viết; agent chỉ tạo khung + test đối chiếu `KNeighborsClassifier`, dự đoán khớp ≥ ngưỡng chấp nhận được ghi rõ). Chạy trên **mẫu phân tầng theo nhãn** từ train (kích thước ghi vào `config.py`), tính khoảng cách theo **lô** để không tràn RAM.
- **Hồi quy logistic** (`scikit-learn`, điều chuẩn L2, chọn `C` bằng CV).
- Tùy chọn: cây quyết định/Random Forest.

Đánh giá (Bảng 5.1 thiết kế tập, Bảng 5.2 kết quả): accuracy, precision, recall, F1, ROC–AUC, CV (TB ± độ lệch). **Không chỉ báo accuracy.** Hình 5.1 (ma trận nhầm lẫn), 5.2 (ROC và PR), 5.3 (tầm quan trọng/hệ số). Phân tích lỗi: tỉ lệ lỗi theo nhóm (phim ít đánh giá, user ít lịch sử, thể loại) — xuất bảng số liệu thô.

Mở rộng (Bảng 5.3): luật khai phá trên đánh giá cũ → gợi ý top-N → **hit-rate@N** (N = 5, 10, 20) trên đánh giá mới; đường cơ sở là N phim phổ biến nhất.

### 5.5. Notebook 05 — Phân cụm & đồ thị (Chương 6, D4c)

- Vector người dùng = tỉ lệ thích theo 18 thể loại (chỉ giữ user có ≥ m đánh giá). **Chuẩn hóa trước khi phân cụm.**
- Chọn k bằng **elbow + silhouette** (Hình 6.1); so sánh **≥ 2 thuật toán**: KMeans và Agglomerative (Ward); chỉ số: silhouette, Davies–Bouldin, ARI giữa hai kết quả (Bảng 6.1). Có thể thêm DBSCAN.
- Chân dung cụm (Bảng 6.2): quy mô, thể loại nổi bật, nhóm tuổi/giới tính chủ đạo, điểm TB; Hình 6.2 (heatmap cụm × thể loại). Agent chỉ xuất số; **đặt tên/diễn giải cụm do sinh viên làm**.
- Đồ thị phim bằng NetworkX: nút = phim thuộc CSDL giao dịch; cạnh = luật mạnh (ngưỡng lift/Kulc đã chọn) hoặc cosine cao; trọng số = lift. Độ trung tâm: bậc, PageRank, độ trung gian **xấp xỉ** (`k=` mẫu nút). Louvain: `nx.community.louvain_communities(G, weight="weight", seed=SEED)`. Bảng 6.3 (top 10 phim theo PageRank), Hình 6.3 (đồ thị tô màu theo cộng đồng; với đồ thị lớn vẽ đồ thị con).
- Đối chiếu cộng đồng phim với thể loại (xuất số liệu thô).

### 5.6. Notebook 06 + `app.py` — Đánh giá & triển khai (Chương 7, D5–D6)

- Tổng hợp số liệu từng câu hỏi Q1–Q3 vào Bảng 7.1 (cột “Kết quả (số liệu)” và đối chiếu số với tiêu chí đã đặt; cột “Kết luận Đạt/chưa đạt” do sinh viên chốt).
- **Dashboard Streamlit, một màn hình** (`streamlit run app.py`), dành cho người không chuyên:
  - 3–5 chỉ số chính (số người dùng, số phim, tỉ lệ “thích”, số luật mạnh, F1/AUC của mô hình tốt nhất).
  - Bộ lọc: nhóm tuổi, giới tính, thể loại, ngưỡng lift (và `min_conf` nếu cần).
  - Biểu đồ trả lời Q1–Q3: bảng/biểu đồ top luật, heatmap thể loại × nhóm tuổi, đồ thị lân cận của một phim.
  - Ô “chọn một phim → danh sách phim nên gợi ý kèm” từ bảng luật đã lọc.
  - **Đọc dữ liệu đã tính sẵn** (`data/processed/*.parquet`, `outputs/*`) và dùng `st.cache_data`; không khai phá lại từ đầu mỗi lần tương tác.
  - Có ảnh chụp màn hình và (tùy chọn) video ≤ 3 phút lưu ở `docs/`.

---

## 6. Quy ước biểu đồ (≥ 10 biểu đồ, vẽ bằng code)

- Mỗi biểu đồ trả lời **một câu hỏi**; **tiêu đề nêu kết luận có số liệu** (ví dụ “Điểm 4 sao chiếm tỉ lệ cao nhất (35%)”), **sinh từ số liệu thật** trong code (f-string), không gõ tay một kết luận chưa kiểm chứng.
- Chọn loại biểu đồ theo câu hỏi: so sánh → cột; phân phối → histogram/boxplot; tương quan → scatter/heatmap; cơ cấu ≤ 5–6 phần → tròn, nhiều hơn → cột ngang; quan hệ → đồ thị mạng.
- **Tránh:** biểu đồ 3D, trục tung bị cắt không ghi chú, biểu đồ tròn quá nhiều phần, màu khó phân biệt, thiếu nhãn trục và đơn vị.
- Thiết lập chung trong `src/plotting.py`: font hỗ trợ tiếng Việt (DejaVu Sans), `figsize` thống nhất (khoảng 8×4,5 inch), lưu PNG `dpi=200` vào `outputs/figures/` đúng tên mã hình (`h2_1.png`…), bảng màu dễ phân biệt (có thể đọc được khi in đen trắng).
- Với dữ liệu lớn (đồ thị, scatter), lấy mẫu/vẽ đồ thị con và ghi chú rõ trong hình.

---

## 7. Kiểm thử & chất lượng

- `pytest -q` phải xanh: so khớp Apriori tự cài ↔ `mlxtend`, k-NN tự cài ↔ `sklearn`, không rò rỉ dữ liệu.
- Chạy lại toàn bộ: `jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb` thành công trên máy sạch (không phụ thuộc đường dẫn cá nhân, không cần mạng sau khi đã tải dữ liệu).
- Kết quả **tái lập được**: chạy 2 lần cho cùng số liệu trong `results/summary.json` (cố định `SEED`).
- Dòng đầu mỗi notebook ghi mục tiêu, đầu vào, đầu ra; cuối notebook ghi số liệu chính vào `summary.json`.
- Code ngắn gọn, có type hint ở các hàm trong `src/`. Đoạn mã tự cài khi đưa vào báo cáo **không quá 30 dòng** → viết hàm gọn, tách hàm phụ nếu cần.

---

## 8. Lỗi bị trừ điểm nặng — agent phải chủ động ngăn

- **Rò rỉ dữ liệu** (chuẩn hóa/mã hóa/chọn đặc trưng/thống kê theo phim-user trên toàn bộ dữ liệu trước khi chia; dùng test để chọn tham số) → tiêu chí A4 “Chưa đạt”.
- **Thiếu phần tự lập trình** (Apriori/FP-growth; ≥ 1 thuật toán phân lớp) → tiêu chí tương ứng không vượt “Đạt”.
- **Bỏ trống chương** D4a/D4b/D4c → 0 điểm tiêu chí đó.
- **Kết quả không tái lập được từ mã nộp** → trừ tối đa 2,0 điểm phần A.
- **Phân cụm không chuẩn hóa** khi thang đo khác nhau.
- **Chỉ báo accuracy** khi dữ liệu mất cân bằng.
- **Biểu đồ mặc định, thiếu nhãn** hoặc gây hiểu lầm.
- Nộp muộn: trừ 0,5 điểm mỗi ngày.

---

## 9. Liên kết với báo cáo `BaoCao_PT10_MovieLens.docx`

Quy ước đặt tên: bảng → `outputs/tables/b<chương>_<số>.csv`; hình → `outputs/figures/h<chương>_<số>.png`.

| Mã | Nội dung | Notebook |
|---|---|---|
| b2_1…b2_4 | Tệp dữ liệu; thang đo; sức khỏe dữ liệu trước xử lý; thống kê mô tả | 01 |
| h2_1…h2_3 | Phân bố điểm; đuôi dài số lượt/phim; điểm TB theo tuổi × giới | 01 |
| b3_1…b3_3 | Quyết định làm sạch; so sánh 2 ngưỡng “thích”; sức khỏe sau xử lý | 02 |
| h3_1 | Phương sai tích lũy SVD | 02 |
| b4_1…b4_4 | CSDL giao dịch; đối chiếu & thời gian chạy; số luật trước/sau lọc; luật cho diễn giải | 03 |
| h4_1…h4_3 | Số tập phổ biến theo min_sup; scatter luật (màu lift); mạng luật | 03 |
| b5_1…b5_3 | Thiết kế tập; kết quả mô hình; hit-rate@N | 04 |
| h5_1…h5_3 | Ma trận nhầm lẫn; ROC/PR; tầm quan trọng thuộc tính | 04 |
| b6_1…b6_3 | So sánh phân cụm; chân dung cụm; top 10 phim trung tâm | 05 |
| h6_1…h6_3 | Elbow/silhouette; heatmap cụm × thể loại; đồ thị phim | 05 |
| b7_1, h7_1 | Đối chiếu Q1–Q3; ảnh dashboard | 06 |

Quy tắc điền báo cáo:
1. Agent xuất bảng/hình/số vào `outputs/` và `results/summary.json`.
2. Agent **được điền số liệu thuần túy** vào các ô vàng `[…]` của bảng nếu người dùng yêu cầu, và chèn hình đúng vị trí `[Chèn Hình …]`.
3. Agent **không viết** các ô vàng dạng “Diễn giải…”, “Nhận xét…”, khuyến nghị, kết luận Đạt/chưa đạt — để nguyên cho sinh viên.
4. Sau khi chèn hình, **cập nhật tiêu đề hình** thành câu kết luận dựa trên số liệu thật (sinh viên duyệt).
5. Phụ lục B (đoạn mã tự cài ≤ 30 dòng) do sinh viên dán từ code của chính mình.

Tên tệp nén nộp: `BCCD_004759_<Lớp>_Nhom<XX>_PT10.zip` gồm: báo cáo `.docx` + `.pdf`, mã nguồn, dữ liệu đã xử lý (+ script tải dữ liệu gốc), dashboard (+ ảnh/video ≤ 3 phút), slide ≤ 15 trang, bảng phân công.

---

## 10. Cách agent làm việc

1. **Đọc file này và `README.md`, kiểm tra trạng thái repo** (`git status`, notebook nào đã xong) trước khi bắt đầu.
2. Làm **từng giai đoạn nhỏ**, mỗi giai đoạn: chạy thử → kiểm tra số liệu hợp lý → ghi `summary.json` → báo cáo ngắn gọn cho người dùng (đã làm gì, ra số liệu nào, có gì bất thường).
3. Khi gặp điểm mơ hồ (ngưỡng, N lọc phim, số cụm…), **đưa ra 2–3 phương án kèm số liệu khảo sát** và để sinh viên chọn; ghi quyết định cùng lý do vào notebook.
4. Khi sinh viên hỏi “vì sao”, giải thích nguyên lý bằng ví dụ nhỏ để họ tự trả lời được ở vấn đáp (đề cương sẽ hỏi: tính chất Apriori, FP-growth khác Apriori ở đâu, lift vs Kulczynski, vai trò IR, accuracy đánh lừa khi mất cân bằng, rò rỉ dữ liệu, elbow/silhouette, PageRank…).
5. Không làm việc ngoài phạm vi (không sửa báo cáo ngoài các ô số liệu, không đổi cấu trúc báo cáo, không thêm thư viện nặng không cần thiết).
6. Ghi `docs/AI_USAGE.md` sau mỗi phiên làm việc.

---

## 11. Definition of Done (đối chiếu Phụ lục C đề cương)

- [ ] D1: ≥ 3 câu hỏi nghiệp vụ, tiêu chí thành công định lượng (đã có trong báo cáo).
- [ ] D2–D3: báo cáo sức khỏe dữ liệu trước/sau; mỗi quyết định có lý do và số liệu.
- [ ] D4a: Apriori **tự cài** khớp `mlxtend`; ngưỡng có căn cứ; lift + Kulczynski + IR; ≥ 5 luật để diễn giải.
- [ ] D4b: ≥ 2 phương pháp khác họ, ≥ 1 **tự cài**; chia tập trước tiền xử lý có học; k-fold; độ đo phù hợp; trực quan hóa kết quả; phân tích lỗi.
- [ ] D4c: ≥ 2 thuật toán phân cụm, chọn k có căn cứ, chân dung cụm; đồ thị phim + độ trung tâm.
- [ ] ≥ 10 biểu đồ vẽ bằng code, tiêu đề nêu kết luận; dashboard 1 màn hình.
- [ ] Trả lời đủ Q1–Q3 bằng số liệu; khuyến nghị và hạn chế (do sinh viên viết).
- [ ] Notebook chạy lại từ đầu không lỗi; có `README.md`, `requirements.txt`; `pytest` xanh.
- [ ] `docs/AI_USAGE.md` đầy đủ → Phụ lục C báo cáo.
- [ ] Mỗi thành viên giải thích được phần mình phụ trách.
