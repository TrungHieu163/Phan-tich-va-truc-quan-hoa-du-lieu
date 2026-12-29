"""Tiện ích đọc dữ liệu MovieLens 1M, ánh xạ mã tuổi/nghề/thể loại và lưu summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import RAW_DIR, SUMMARY_PATH, ensure_dirs

AGE_MAP: dict[int, str] = {
    1: "<18",
    18: "18–24",
    25: "25–34",
    35: "35–44",
    45: "45–49",
    50: "50–55",
    56: "56+",
}

AGE_ORDER: list[str] = ["<18", "18–24", "25–34", "35–44", "45–49", "50–55", "56+"]

OCCUPATION_MAP: dict[int, str] = {
    0: "Khác",
    1: "Học thuật/giáo dục",
    2: "Nghệ sĩ",
    3: "Văn phòng/hành chính",
    4: "Sinh viên ĐH/SĐH",
    5: "Chăm sóc khách hàng",
    6: "Bác sĩ/y tế",
    7: "Quản lý/điều hành",
    8: "Nông dân",
    9: "Nội trợ",
    10: "Học sinh K-12",
    11: "Luật sư",
    12: "Lập trình viên",
    13: "Nghỉ hưu",
    14: "Bán hàng/marketing",
    15: "Nhà khoa học",
    16: "Tự kinh doanh",
    17: "Kỹ thuật viên/kỹ sư",
    18: "Thợ thủ công",
    19: "Thất nghiệp",
    20: "Nhà văn",
}

ALL_GENRES: list[str] = [
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


def load_raw_data(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc 3 tệp gốc ratings.dat, users.dat, movies.dat."""
    ratings = pd.read_csv(
        raw_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=["UserID", "MovieID", "Rating", "Timestamp"],
    )
    users = pd.read_csv(
        raw_dir / "users.dat",
        sep="::",
        engine="python",
        names=["UserID", "Gender", "Age", "Occupation", "Zip"],
    )
    movies = pd.read_csv(
        raw_dir / "movies.dat",
        sep="::",
        engine="python",
        names=["MovieID", "Title", "Genres"],
        encoding="latin-1",
    )
    return ratings, users, movies


def add_user_labels(users: pd.DataFrame) -> pd.DataFrame:
    """Thêm cột nhãn nhóm tuổi và nghề nghiệp tiếng Việt."""
    df = users.copy()
    df["AgeGroup"] = df["Age"].map(AGE_MAP)
    df["OccupationLabel"] = df["Occupation"].map(OCCUPATION_MAP)
    return df


def extract_release_year(movies: pd.DataFrame) -> pd.DataFrame:
    """Tách năm phát hành và thập niên từ cuối chuỗi Title dạng '(1995)'."""
    df = movies.copy()
    df["ReleaseYear"] = (
        df["Title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("Int64")
    )
    df["Decade"] = ((df["ReleaseYear"] // 10) * 10).astype("Int64")
    return df


def build_genre_multihot(movies: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng multi-hot 18 thể loại theo MovieID."""
    dummies = movies["Genres"].str.get_dummies(sep="|")
    for g in ALL_GENRES:
        if g not in dummies.columns:
            dummies[g] = 0
    dummies = dummies[ALL_GENRES].astype("int8")
    dummies.insert(0, "MovieID", movies["MovieID"].values)
    return dummies


def update_summary(updates: dict[str, Any], path: Path = SUMMARY_PATH) -> dict[str, Any]:
    """Cập nhật khóa-giá trị vào results/summary.json theo kiểu gộp an toàn."""
    ensure_dirs()
    data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    data.update(updates)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def append_observation_section(title: str, lines: list[str], path: Path | None = None) -> None:
    """Ghi hoặc cập nhật một mục quan sát số liệu thô vào results/observations_raw.md."""
    from src.config import OBSERVATIONS_PATH

    ensure_dirs()
    target = path or OBSERVATIONS_PATH
    header = f"## {title}\n"
    section_body = header + "\n".join(f"- {line}" for line in lines) + "\n"

    if not target.exists():
        intro = (
            "# Quan sát số liệu thô (KHÔNG kèm diễn giải nghiệp vụ)\n\n"
            "> Tệp này chỉ tổng hợp các con số đo được từ dữ liệu thật. "
            "Sinh viên tự viết phần nhận xét, diễn giải ý nghĩa nghiệp vụ và khuyến nghị trong báo cáo.\n\n"
        )
        target.write_text(intro + section_body, encoding="utf-8")
        return

    content = target.read_text(encoding="utf-8")
    if header in content:
        start = content.index(header)
        next_idx = content.find("\n## ", start + len(header))
        if next_idx == -1:
            new_content = content[:start] + section_body
        else:
            new_content = content[:start] + section_body + "\n" + content[next_idx + 1 :]
        target.write_text(new_content, encoding="utf-8")
    else:
        sep = "" if content.endswith("\n\n") else ("\n" if content.endswith("\n") else "\n\n")
        target.write_text(content + sep + section_body, encoding="utf-8")
