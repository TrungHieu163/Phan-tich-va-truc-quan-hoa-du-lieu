"""Kiểm thử chống rò rỉ dữ liệu cho quy trình chia tập theo thời gian và tạo đặc trưng."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.features import TrainStatsFeatureBuilder
from src.io_utils import ALL_GENRES


def test_feature_builder_no_test_leakage() -> None:
    """Thống kê fit trên train không được thay đổi khi dữ liệu test thay đổi."""
    train = pd.DataFrame(
        {
            "UserID": [1, 1, 2, 2, 3],
            "MovieID": [10, 20, 10, 30, 20],
            "Rating": [5, 2, 4, 1, 5],
            "Timestamp": [100, 110, 120, 130, 140],
        }
    )
    test_a = pd.DataFrame(
        {
            "UserID": [1, 4],
            "MovieID": [30, 40],
            "Rating": [5, 5],
            "Timestamp": [200, 210],
        }
    )
    test_b = test_a.copy()
    test_b["Rating"] = [1, 1]

    users = pd.DataFrame(
        {
            "UserID": [1, 2, 3, 4],
            "Gender": ["M", "F", "M", "F"],
            "Age": [25, 18, 35, 25],
            "Occupation": [4, 1, 12, 0],
        }
    )
    movies = pd.DataFrame(
        {
            "MovieID": [10, 20, 30, 40],
            "ReleaseYear": [1995, 1998, 1990, 2000],
        }
    )
    genre_rows = []
    for mid in [10, 20, 30, 40]:
        row = {"MovieID": mid, **{g: 0 for g in ALL_GENRES}}
        row["Drama"] = 1
        genre_rows.append(row)
    movie_genres = pd.DataFrame(genre_rows)

    builder = TrainStatsFeatureBuilder(like_threshold=4).fit(train, movie_genres)
    X_a = builder.transform(test_a, users, movies, movie_genres)
    X_b = builder.transform(test_b, users, movies, movie_genres)

    assert np.allclose(X_a.to_numpy(dtype=float), X_b.to_numpy(dtype=float)), (
        "Đặc trưng test bị thay đổi theo nhãn Rating của test → có rò rỉ dữ liệu!"
    )
    assert builder.unseen_users_last_transform_ == 1
    assert builder.unseen_movies_last_transform_ == 1


def test_processed_time_split_order() -> None:
    """Nếu đã sinh tập train/test theo thời gian, max(train.Timestamp) <= min(test.Timestamp)."""
    train_path = PROCESSED_DIR / "train_ratings.parquet"
    test_path = PROCESSED_DIR / "test_ratings.parquet"
    if not (train_path.exists() and test_path.exists()):
        return

    train_df = pd.read_parquet(train_path, columns=["Timestamp"])
    test_df = pd.read_parquet(test_path, columns=["Timestamp"])
    assert int(train_df["Timestamp"].max()) <= int(test_df["Timestamp"].min()), (
        "Rò rỉ thời gian: tồn tại bản ghi train mới hơn bản ghi test!"
    )
