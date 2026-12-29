# PT10 — Phân tích hành vi xem phim và gợi ý dựa trên luật kết hợp (MovieLens 1M)

> Học phần: **Phân tích và trực quan hóa dữ liệu (004759)** — Trường Đại học Điện lực  
> Quy trình: CRISP-DM (Câu hỏi nghiệp vụ → Hiểu dữ liệu → Chuẩn bị dữ liệu → Luật kết hợp → Phân lớp → Phân cụm & Đồ thị → Đánh giá & Dashboard)

## 1. Câu hỏi nghiệp vụ
- **Q1.** Phim nào thường được thích cùng nhau? *(Luật kết hợp — Apriori / FP-growth)*
- **Q2.** Có những nhóm khán giả và cộng đồng phim nào? *(Phân cụm KMeans/Agglomerative & Đồ thị phim NetworkX)*
- **Q3.** Có dự đoán được người dùng thích một phim (`Rating >= 4`) hay không? *(Phân lớp k-NN & Hồi quy Logistic, chia tập theo thời gian chống rò rỉ)*

## 2. Nguồn dữ liệu & trích dẫn
- Bộ dữ liệu **MovieLens 1M** của GroupLens (`https://grouplens.org/datasets/movielens/1m/`), chỉ dùng cho mục đích học tập và không phân phối lại tệp gốc (`data/raw/` nằm trong `.gitignore`).
- Trích dẫn: *F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19.*

## 3. Hướng dẫn cài đặt và chạy từ đầu đến cuối

### Bước 1: Tạo môi trường ảo và cài thư viện
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
> **Lưu ý:** Toàn bộ các lệnh bên dưới đều gọi qua `.\.venv\Scripts\python.exe -m ...` (hoặc kích hoạt `.\.venv\Scripts\Activate.ps1` trước) để tránh chạy nhầm Python tổng của máy gây lỗi thiếu thư viện (`ModuleNotFoundError`).

### Bước 2: Tải dữ liệu gốc MovieLens 1M
```powershell
.\.venv\Scripts\python.exe data/download_ml1m.py
```
Lệnh này tải và giải nén `ratings.dat`, `users.dat`, `movies.dat` vào thư mục `data/raw/`.

### Bước 3: Kiểm thử đối chiếu & chống rò rỉ dữ liệu
Chạy bộ kiểm thử cho `src/apriori_scratch.py` (đối chiếu `mlxtend`), `src/knn_scratch.py` (đối chiếu `scikit-learn`) và kiểm tra chống rò rỉ dữ liệu:
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Bước 4: Chạy toàn bộ 6 notebook theo thứ tự
```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_hieu_du_lieu.ipynb notebooks/02_chuan_bi_du_lieu.ipynb notebooks/03_luat_ket_hop.ipynb notebooks/04_phan_lop.ipynb notebooks/05_phan_cum_do_thi.ipynb notebooks/06_danh_gia_trien_khai.ipynb
```
Mọi bảng (`outputs/tables/b*.csv`), hình (`outputs/figures/h*.png`), chỉ số tổng hợp (`results/summary.json`) và quan sát số liệu thô (`results/observations_raw.md`) sẽ được sinh tự động với `SEED = 42`.

### Bước 5: Chạy Dashboard Streamlit (1 màn hình)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 4. Cấu trúc thư mục chính
- `data/download_ml1m.py`: script tải MovieLens 1M.
- `data/processed/`: tệp Parquet đã tiền xử lý và chia tập train/test theo thời gian.
- `src/`: cấu hình (`config.py`), đọc dữ liệu (`io_utils.py`), đặc trưng chống rò rỉ (`features.py`), độ đo luật (`metrics_rules.py`), kiểu biểu đồ (`plotting.py`), khung tự cài (`apriori_scratch.py`, `knn_scratch.py`).
- `notebooks/01..06_*.ipynb`: 6 notebook chạy độc lập theo thứ tự.
- `tests/`: kiểm thử đối chiếu Apriori ↔ `mlxtend`, k-NN ↔ `scikit-learn` và chống rò rỉ dữ liệu.
- `app.py`: dashboard Streamlit đọc dữ liệu đã tính sẵn.
- `outputs/tables/`, `outputs/figures/`: bảng và biểu đồ khớp mã bảng/hình trong `BaoCao_PT10_MovieLens.docx`.
- `results/summary.json`, `results/observations_raw.md`: số liệu truy vết và quan sát thô.
- `docs/AI_USAGE.md`: nhật ký sử dụng công cụ AI (nguồn cho Phụ lục C).
