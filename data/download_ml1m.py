"""Script tải và giải nén bộ dữ liệu MovieLens 1M từ GroupLens vào data/raw/."""

from __future__ import annotations

import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
REQUIRED_FILES = ("ratings.dat", "users.dat", "movies.dat")


def _build_ssl_context() -> ssl.SSLContext:
    """Tạo SSLContext ưu tiên bộ chứng chỉ của certifi nếu đã cài đặt."""
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download_ml1m(force: bool = False) -> Path:
    """Tải và giải nén ml-1m.zip vào data/raw/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not force and all((RAW_DIR / f).exists() for f in REQUIRED_FILES):
        print(f"Đã có sẵn đủ 3 tệp dữ liệu tại: {RAW_DIR}")
        return RAW_DIR

    zip_path = RAW_DIR / "ml-1m.zip"
    print(f"Đang tải MovieLens 1M từ {ML1M_URL} ...")
    ctx = _build_ssl_context()
    with urllib.request.urlopen(ML1M_URL, context=ctx) as resp, zip_path.open("wb") as out:
        shutil.copyfileobj(resp, out)
    print(f"Đã tải xong ({zip_path.stat().st_size / 1_048_576:.2f} MB). Đang giải nén...")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)

    extracted_dir = RAW_DIR / "ml-1m"
    if extracted_dir.exists():
        for item in extracted_dir.iterdir():
            target = RAW_DIR / item.name
            if target.exists():
                target.unlink()
            shutil.move(str(item), str(target))
        extracted_dir.rmdir()

    zip_path.unlink(missing_ok=True)
    missing = [f for f in REQUIRED_FILES if not (RAW_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu tệp sau khi giải nén: {missing}")

    print(f"Hoàn tất! Các tệp đã sẵn sàng trong {RAW_DIR}")
    return RAW_DIR


if __name__ == "__main__":
    download_ml1m()
