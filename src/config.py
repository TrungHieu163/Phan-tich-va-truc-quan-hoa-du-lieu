"""Cấu hình chung: hằng số ngẫu nhiên, đường dẫn thư mục và các ngưỡng phân tích."""

from pathlib import Path

# Hằng số cố định tính tái lập
SEED: int = 42

# Đường dẫn tương đối từ thư mục gốc dự án
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
RESULTS_DIR: Path = ROOT_DIR / "results"
DOCS_DIR: Path = ROOT_DIR / "docs"
SUMMARY_PATH: Path = RESULTS_DIR / "summary.json"
OBSERVATIONS_PATH: Path = RESULTS_DIR / "observations_raw.md"

# Ngưỡng nghiệp vụ & tiền xử lý
LIKE_THRESHOLD: int = 4  # Rating >= 4 được xem là "thích"

# Luật kết hợp (Notebook 03)
MIN_MOVIE_LIKES: int = 200  # Lọc phim có ít nhất N lượt thích để giảm nhiễu đuôi dài
DEFAULT_MIN_SUP: float = 0.08
DEFAULT_MIN_CONF: float = 0.60
MIN_LIFT_STRONG: float = 1.20
MIN_KULC_STRONG: float = 0.50

# Phân lớp (Notebook 04)
TRAIN_TIME_RATIO: float = 0.80  # 80% đánh giá cũ nhất làm train, 20% mới nhất làm test
KNN_SAMPLE_SIZE: int = 20_000  # Mẫu phân tầng trên train cho k-NN tự cài (tiết kiệm RAM)
KNN_TEST_SAMPLE_SIZE: int = 5_000
KNN_K: int = 15
KNN_BATCH_SIZE: int = 512

# Phân cụm & đồ thị (Notebook 05)
MIN_USER_RATINGS_CLUSTER: int = 20
K_CLUSTER_RANGE: range = range(2, 11)
DEFAULT_N_CLUSTERS: int = 5
BETWEENNESS_K_SAMPLE: int = 100


def ensure_dirs() -> None:
    """Tạo sẵn các thư mục đầu ra nếu chưa tồn tại."""
    for d in [RAW_DIR, PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, RESULTS_DIR, DOCS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
