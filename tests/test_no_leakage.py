"""Kiểm thử chống rò rỉ dữ liệu cho quy trình chia tập theo thời gian, đặc trưng quá khứ và CV."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from src.config import PROCESSED_DIR
from src.features import TrainStatsFeatureBuilder
from src.io_utils import ALL_GENRES


def _make_toy_metadata() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    return users, movies, movie_genres


def test_feature_builder_no_test_leakage() -> None:
    """Thống kê fit trên train không được thay đổi khi dữ liệu test thay đổi."""
    users, movies, movie_genres = _make_toy_metadata()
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

    builder = TrainStatsFeatureBuilder(like_threshold=4).fit(train, movie_genres)
    X_a = builder.transform(test_a, users, movies, movie_genres)
    X_b = builder.transform(test_b, users, movies, movie_genres)

    assert np.allclose(X_a.to_numpy(dtype=float), X_b.to_numpy(dtype=float)), (
        "Đặc trưng test bị thay đổi theo nhãn Rating của test → có rò rỉ dữ liệu!"
    )
    assert builder.unseen_users_last_transform_ == 1
    assert builder.unseen_movies_last_transform_ == 1


def test_past_only_no_self_or_future_leakage() -> None:
    """Đặc trưng của dòng i trong train không được dùng chính Rating[i] hay dòng Timestamp >= Timestamp[i]."""
    users, movies, movie_genres = _make_toy_metadata()
    # Dòng 2 và 3 có cùng Timestamp=120 để kiểm tra không rò rỉ trong cùng một giây
    train_a = pd.DataFrame(
        {
            "UserID": [1, 1, 1, 2, 1],
            "MovieID": [10, 20, 30, 10, 40],
            "Rating": [5, 2, 5, 4, 5],
            "Timestamp": [100, 110, 120, 120, 150],
        }
    )
    train_b = train_a.copy()
    # Thay đổi nhãn dòng 2 (Timestamp=120): không được ảnh hưởng tới dòng 0, 1, 2, 3!
    train_b.loc[2, "Rating"] = 1

    fb_a = TrainStatsFeatureBuilder(like_threshold=4)
    X_a = fb_a.fit_transform_past(train_a, users, movies, movie_genres)

    fb_b = TrainStatsFeatureBuilder(like_threshold=4)
    X_b = fb_b.fit_transform_past(train_b, users, movies, movie_genres)

    assert list(X_a.columns) == list(
        fb_a.transform(train_a.iloc[-1:], users, movies, movie_genres).columns
    ), "Cột của fit_transform_past và transform phải khớp thứ tự!"

    # Dòng 0, 1, 2, 3 (Timestamp <= 120) phải giống hệt nhau
    assert np.allclose(
        X_a.iloc[:4].to_numpy(dtype=float),
        X_b.iloc[:4].to_numpy(dtype=float),
    ), "Phát hiện rò rỉ nhãn từ chính dòng i hoặc từ dòng cùng/tương lai Timestamp!"

    # Dòng 4 (Timestamp=150 > 120) phải phản ánh sự khác biệt của quá khứ (dòng 2)
    assert not np.allclose(
        X_a.iloc[4].to_numpy(dtype=float),
        X_b.iloc[4].to_numpy(dtype=float),
    ), "Dòng tương lai (Timestamp=150) phải sử dụng thông tin quá khứ (Timestamp=120)!"


def test_cv_fold_no_leakage() -> None:
    """Trong cross-validation theo thời gian, chỉ fit thống kê trên phần train của từng fold."""
    users, movies, movie_genres = _make_toy_metadata()
    train = pd.DataFrame(
        {
            "UserID": [1, 2, 1, 3, 2, 1, 3, 4],
            "MovieID": [10, 20, 20, 10, 30, 30, 20, 40],
            "Rating": [5, 2, 4, 5, 1, 5, 4, 5],
            "Timestamp": [10, 20, 30, 40, 50, 60, 70, 80],
        }
    )
    tscv = TimeSeriesSplit(n_splits=2)
    for tr_idx, val_idx in tscv.split(train):
        fold_tr = train.iloc[tr_idx].copy()
        fold_val_a = train.iloc[val_idx].copy()
        fold_val_b = fold_val_a.copy()
        fold_val_b["Rating"] = 1

        fb_a = TrainStatsFeatureBuilder(like_threshold=4)
        X_tr_a = fb_a.fit_transform_past(fold_tr, users, movies, movie_genres)
        X_val_a = fb_a.transform(fold_val_a, users, movies, movie_genres)

        fb_b = TrainStatsFeatureBuilder(like_threshold=4)
        X_tr_b = fb_b.fit_transform_past(fold_tr, users, movies, movie_genres)
        X_val_b = fb_b.transform(fold_val_b, users, movies, movie_genres)

        assert np.allclose(X_tr_a.to_numpy(dtype=float), X_tr_b.to_numpy(dtype=float))
        assert np.allclose(X_val_a.to_numpy(dtype=float), X_val_b.to_numpy(dtype=float)), (
            "Đặc trưng validation của fold bị phụ thuộc vào nhãn của chính fold validation!"
        )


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
