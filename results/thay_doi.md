# Nhật ký thay đổi phương pháp & số liệu (29/12/2026)

> Tài liệu ghi nhận toàn bộ thay đổi khi khắc phục 4 lỗi phương pháp ở Notebook 03–06, `src/config.py`, `src/features.py`, `app.py`, `tests/test_no_leakage.py` và chạy lại toàn bộ pipeline (`SEED = 42`, `pytest`: 10/10 pass).

---

## 1. Bảng đối chiếu Số cũ → Số mới

### Bước 1 & 2 — Sửa rò rỉ nhãn ở Notebook 04 & chọn mô hình/siêu tham số bằng validation theo thời gian trên train

| Hạng mục | Số cũ (trước sửa) | Số mới (sau sửa) | Ghi chú phương pháp |
|---|---|---|---|
| Cách tạo đặc trưng trên `train` | `fit` toàn bộ `train` rồi `transform(train)` (rò rỉ chính dòng đó & tương lai) | `fit_transform_past` chỉ dùng `Timestamp_j < Timestamp_i` | Loại bỏ rò rỉ nhãn in-sample |
| Cross-validation (5-fold) | `cross_val_score` trên ma trận đã fit toàn `train` | Mỗi fold `TimeSeriesSplit` chỉ fit thống kê trên `fold_train` | Kiểm chứng bằng `tests/test_no_leakage.py` |
| Hồi quy Logistic — `C` chọn (CV) | `C = 0.1` (`CV ROC-AUC = 0.8311 ± 0.0028`) | `C = 0.01` (`CV ROC-AUC = 0.7331 ± 0.0082`) | CV hết ảo do không còn rò rỉ |
| Hồi quy Logistic — Test | `Acc=0.6657, F1=0.7051, ROC-AUC=0.7132` | `Acc=0.6913, F1=0.7398, ROC-AUC=0.7460, PR-AUC=0.7689` | Tổng quát hóa lên test tốt hơn |
| Random Forest — Tham số (CV) | Cố định `depth=12, leaf=50` (`CV=0.8240 ± 0.0031`) | Chọn theo CV: `depth=8, leaf=50` (`CV=0.7335 ± 0.0082`) | Chọn bằng 5-fold CV theo thời gian |
| Random Forest — Test | `Acc=0.6875, F1=0.7427, ROC-AUC=0.7390` | `Acc=0.6916, F1=0.7387, ROC-AUC=0.7461, PR-AUC=0.7704` | — |
| k-NN — `k` chọn & Test (mẫu 20k/5k) | Cố định `k=15` (`Acc=0.6612, F1=0.7351, ROC-AUC=0.7083`) | Chọn trên val thời gian `k=25` (`val=0.7064`, `Acc=0.6688, F1=0.7324, ROC-AUC=0.7224`) | Vẫn khớp `sklearn` 100.0% |
| Chọn mô hình tốt nhất (`best_model`) | Chọn theo `ROC-AUC` trên **tập test** | Chọn theo **`CV ROC-AUC` trên train** (`0.7335 >= 0.7331` → `Random Forest (depth=8, leaf=50)`) | Test chỉ dùng báo cáo cuối |

### Bước 3 — Áp dụng đúng ngưỡng D1 (`lift >= 1.2`, `Kulczynski >= 0.5`) ở `config.py`, NB 03, 05, 06, `app.py`

| Hạng mục | Số cũ (`Lift≥1.5, Kulc≥0.4`) | Số mới (`Lift≥1.2, Kulc≥0.5`) |
|---|---|---|
| `MIN_LIFT_STRONG` / `MIN_KULC_STRONG` | `1.50` / `0.40` | `1.20` / `0.50` |
| Số luật mạnh (`n_rules_strong`, NB03) | `9,980` | `4,520` |
| Số luật 1→1 mạnh (`n_rules_strong_1to1`, NB03) | `731` | `319` |
| Đồ thị phim — số nút (`graph_nodes`, NB05) | `186` | `113` |
| Đồ thị phim — số cạnh (`graph_edges`, NB05) | `719` | `307` |
| Số cộng đồng Louvain (`louvain_communities`, NB05) | `6` | `10` |
| Top 1 PageRank (`Star Wars: Episode V`) | `PageRank=0.05139, Degree=97, Betw=0.28806` | `PageRank=0.05407, Degree=46, Betw=0.27643` |
| Top 2–3 PageRank (`b6_3.csv`) | #2 `Raiders of the Lost Ark`, #3 `Star Wars IV` | #2 `Star Wars IV (0.05201)`, #3 `Raiders of the Lost Ark (0.03510)` |

### Bước 4 — Đối chiếu kết luận `b7_1.csv` theo đúng tiêu chí D1

| Câu hỏi | Tiêu chí D1 | Kết luận cũ (`b7_1.csv`) | Kết luận mới (`b7_1.csv`) |
|---|---|---|---|
| **Q1** | `≥ 5` luật `Lift ≥ 1.2, Kulc ≥ 0.5`; Apriori khớp 100% `mlxtend` | `Đạt` (nhưng ghi nhầm ngưỡng `1.5/0.4`) | **`Đạt`** (`4,520` luật mạnh `Lift≥1.2, Kulc≥0.5`, `319` luật 1→1) |
| **Q2** | `Silhouette ≥ 0.2`; chân dung diễn giải được | `Đạt một phần` (tự nới tiêu chí) | **`Chưa đạt`** (`KMeans Sil = 0.1013 < 0.2`; `Agg Sil = 0.0427 < 0.2`) |
| **Q3** | `ROC-AUC ≥ 0.75` và `F1` hơn **cả hai** mô hình cơ sở (a), (b) | `Đạt phần lớn` (chỉ so với cơ sở a) | **`Chưa đạt`** (`ROC-AUC = 0.7461 < 0.75`; `F1 = 0.7387` > Cơ sở (a) `0.7189` nhưng < Cơ sở (b) `0.7517`) |

---

## 2. Chỗ cần sửa trong `BaoCao_PT10_MovieLens.docx` & các câu nhận xét cũ không còn đúng với số mới

> Ghi chú: File `BaoCao_PT10_MovieLens.docx` chưa được chỉnh sửa ở lượt này (theo giới hạn). Các vị trí dưới đây cần cập nhật lại bảng/hình từ `outputs/` và thay câu nhận xét cũ bằng `[sinh viên viết]`:

1. **Tóm tắt dành cho lãnh đạo (P072–P076):**
   - *Không còn đúng:* Con số `9.980 luật mạnh`, `731 luật 1→1`, `Lift ≥ 1,5; Kulczynski ≥ 0,4` → sửa thành `4.520 luật mạnh`, `319 luật 1→1`, `Lift ≥ 1,2; Kulczynski ≥ 0,5`.
   - *Không còn đúng:* `ROC–AUC = 0,7390 và F1 = 0,7427`, `Logistic ROC–AUC = 0,7132`, `k-NN k=15 ROC–AUC = 0,7083` → cập nhật số mới (`RF depth=8, leaf=50: ROC-AUC = 0,7461, F1 = 0,7387`; `Logistic C=0,01: ROC-AUC = 0,7460, F1 = 0,7398`; `k-NN k=25: ROC-AUC = 0,7224, F1 = 0,7324`).
   - *Không còn đúng:* `186 phim và 719 cạnh mạnh, chia thành 6 cộng đồng Louvain`, `bậc 97, độ trung gian 0,28806` → sửa thành `113 phim, 307 cạnh, 10 cộng đồng Louvain`, `Star Wars V: PageRank 0,05407, bậc 46, độ trung gian 0,27643`.
   - Phần diễn giải/khuyến nghị ở đây: `[sinh viên viết]`.

2. **Chương 4 (P172, Bảng 4.3, Hình 4.3, Bảng 4.4):**
   - *P172 không còn đúng:* Câu nhắc `lọc chặt Lift ≥ 1,5, Kulc ≥ 0,4 còn 9.980 luật, trong đó 731 luật 1→1` → thay bằng kết quả từ `outputs/tables/b4_3.csv` (`4.520` luật và `319` luật 1→1).
   - Thay **Hình 4.3** (`outputs/figures/h4_3.png`) và rà lại **Bảng 4.4** (`outputs/tables/b4_4.csv`). Cột diễn giải: `[sinh viên viết]`.

3. **Chương 5 (P189, P193, Bảng 5.1, Bảng 5.2, Hình 5.1–5.3, P201, P203):**
   - *P193, P201 không còn đúng:* Các câu ghi `k = 15`, `C = 0,1`, `max_depth = 12`, `ROC-AUC = 0,7390`, `CV 0,824–0,831` và nhận xét `vượt xa/nhỉnh hơn cơ sở...` (vì thực tế `F1 = 0,7387` của RF thấp hơn `F1 = 0,7517` của Cơ sở (b)!).
   - Cập nhật **Bảng 5.2** từ `outputs/tables/b5_2.csv` và chèn lại **Hình 5.1–5.3** (`outputs/figures/h5_1.png`–`h5_3.png`).
   - Cập nhật số liệu phân tích lỗi từ `outputs/tables/b5_error_analysis.csv` (P203) và viết lại đoạn diễn giải P201, P203: `[sinh viên viết]`.

4. **Chương 6 (P220, Bảng 6.3, Hình 6.3, P224):**
   - *P220, P224 không còn đúng:* Câu ghi `Lift ≥ 1,5; Kulczynski ≥ 0,4`, `186 nút và 719 cạnh`, `6 cộng đồng Louvain`, thứ tự và chỉ số Top 10 PageRank cũ.
   - Cập nhật **Bảng 6.3** từ `outputs/tables/b6_3.csv` và chèn lại **Hình 6.3** (`outputs/figures/h6_3.png`). Viết lại diễn giải P218, P224: `[sinh viên viết]`.

5. **Chương 7 & Kết luận (Bảng 7.1, P230, P235, P242):**
   - Cập nhật **Bảng 7.1** từ `outputs/tables/b7_1.csv` (đặc biệt kết luận **`Chưa đạt`** cho Q2 và Q3 theo đúng ngưỡng D1).
   - *P230 (Dashboard) không còn đúng:* `9.980 luật mạnh, AUC/F1 = 0,739/0,743` → sửa thành `4.520 luật mạnh, AUC/F1 = 0,746/0,739`.
   - *P235, P242 không còn đúng:* Con số `9.980`, `731`, `186 phim`, `6 cộng đồng`, `ROC-AUC = 0,7390`, `F1 = 0,7427` → cập nhật theo số mới và viết lại nhận xét/kết luận: `[sinh viên viết]`.
