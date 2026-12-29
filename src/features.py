"""Tạo đặc trưng cho bài toán phân lớp — CHỈ fit thống kê trên tập train để chống rò rỉ dữ liệu."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.io_utils import ALL_GENRES


@dataclass
class TrainStatsFeatureBuilder:
    """Tính thống kê tổng hợp CHỈ từ tập train rồi ánh xạ sang train/test.

    Mọi phim hoặc người dùng chưa xuất hiện trong train sẽ nhận giá trị mặc định
    (global mean / 0) được tính duy nhất từ tập train.
    """

    like_threshold: int = 4
    global_rating_mean_: float = field(init=False, default=0.0)
    global_like_rate_: float = field(init=False, default=0.0)
    user_stats_: pd.DataFrame = field(init=False, repr=False)
    movie_stats_: pd.DataFrame = field(init=False, repr=False)
    user_genre_like_: pd.DataFrame = field(init=False, repr=False)
    unseen_users_last_transform_: int = field(init=False, default=0)
    unseen_movies_last_transform_: int = field(init=False, default=0)

    def fit(
        self,
        train_ratings: pd.DataFrame,
        movie_genres: pd.DataFrame,
    ) -> "TrainStatsFeatureBuilder":
        """Học các thống kê người dùng, phim và mức độ thích thể loại trên tập train."""
        df = train_ratings[["UserID", "MovieID", "Rating"]].copy()
        df["IsLike"] = (df["Rating"] >= self.like_threshold).astype(np.float32)

        self.global_rating_mean_ = float(df["Rating"].mean())
        self.global_like_rate_ = float(df["IsLike"].mean())

        # Thống kê theo người dùng (chỉ từ train)
        u_grp = df.groupby("UserID", as_index=False).agg(
            user_mean_rating=("Rating", "mean"),
            user_std_rating=("Rating", "std"),
            user_rating_count=("Rating", "count"),
            user_like_rate=("IsLike", "mean"),
        )
        u_grp["user_std_rating"] = u_grp["user_std_rating"].fillna(0.0)
        u_grp["user_log_count"] = np.log1p(u_grp["user_rating_count"])
        self.user_stats_ = u_grp

        # Thống kê theo phim (chỉ từ train)
        m_grp = df.groupby("MovieID", as_index=False).agg(
            movie_mean_rating=("Rating", "mean"),
            movie_std_rating=("Rating", "std"),
            movie_rating_count=("Rating", "count"),
            movie_like_rate=("IsLike", "mean"),
        )
        m_grp["movie_std_rating"] = m_grp["movie_std_rating"].fillna(0.0)
        m_grp["movie_log_count"] = np.log1p(m_grp["movie_rating_count"])
        self.movie_stats_ = m_grp

        # Tỉ lệ thích theo 18 thể loại của từng người dùng (chỉ từ train)
        mg = df[["UserID", "MovieID", "IsLike"]].merge(movie_genres, on="MovieID", how="left")
        g_cols = [c for c in ALL_GENRES if c in mg.columns]
        g_mat = mg[g_cols].fillna(0).to_numpy(dtype=np.float32)
        liked_mat = g_mat * mg["IsLike"].to_numpy(dtype=np.float32)[:, None]

        user_ids = mg["UserID"].to_numpy()
        g_df = pd.DataFrame(g_mat, columns=g_cols)
        g_df["UserID"] = user_ids
        l_df = pd.DataFrame(liked_mat, columns=g_cols)
        l_df["UserID"] = user_ids

        seen_sum = g_df.groupby("UserID")[g_cols].sum()
        like_sum = l_df.groupby("UserID")[g_cols].sum()
        # Làm mượt Laplace nhẹ theo global_like_rate để tránh chia 0
        rate = (like_sum + self.global_like_rate_) / (seen_sum + 1.0)
        rate.columns = [f"u_like_{c}" for c in g_cols]
        self.user_genre_like_ = rate.reset_index()

        return self

    def transform(
        self,
        ratings_df: pd.DataFrame,
        users: pd.DataFrame,
        movies: pd.DataFrame,
        movie_genres: pd.DataFrame,
    ) -> pd.DataFrame:
        """Tạo ma trận đặc trưng cho một tập đánh giá sử dụng thống kê đã fit trên train."""
        base = ratings_df[["UserID", "MovieID"]].copy()

        # Đếm số người dùng / phim chưa từng gặp trong train
        known_users = set(self.user_stats_["UserID"].tolist())
        known_movies = set(self.movie_stats_["MovieID"].tolist())
        self.unseen_users_last_transform_ = int((~base["UserID"].isin(known_users)).sum())
        self.unseen_movies_last_transform_ = int((~base["MovieID"].isin(known_movies)).sum())

        # Nối đặc trưng tĩnh của user & movie
        u_static = users[["UserID", "Gender", "Age", "Occupation"]].copy()
        u_static["GenderMale"] = (u_static["Gender"] == "M").astype(np.int8)
        u_static = u_static.drop(columns=["Gender"])

        m_static = movies[["MovieID", "ReleaseYear"]].copy()
        median_year = float(movies["ReleaseYear"].median())
        m_static["ReleaseYear"] = m_static["ReleaseYear"].fillna(median_year).astype(np.float32)

        feat = (
            base.merge(u_static, on="UserID", how="left")
            .merge(m_static, on="MovieID", how="left")
            .merge(self.user_stats_, on="UserID", how="left")
            .merge(self.movie_stats_, on="MovieID", how="left")
            .merge(movie_genres, on="MovieID", how="left")
        )

        # Điền giá trị mặc định tính từ train cho user/movie mới
        feat["user_mean_rating"] = feat["user_mean_rating"].fillna(self.global_rating_mean_)
        feat["user_std_rating"] = feat["user_std_rating"].fillna(0.0)
        feat["user_rating_count"] = feat["user_rating_count"].fillna(0.0)
        feat["user_log_count"] = feat["user_log_count"].fillna(0.0)
        feat["user_like_rate"] = feat["user_like_rate"].fillna(self.global_like_rate_)

        feat["movie_mean_rating"] = feat["movie_mean_rating"].fillna(self.global_rating_mean_)
        feat["movie_std_rating"] = feat["movie_std_rating"].fillna(0.0)
        feat["movie_rating_count"] = feat["movie_rating_count"].fillna(0.0)
        feat["movie_log_count"] = feat["movie_log_count"].fillna(0.0)
        feat["movie_like_rate"] = feat["movie_like_rate"].fillna(self.global_like_rate_)

        # Đặc trưng tương tác: mức độ hợp gu thể loại giữa user và phim (chỉ từ train)
        ug = feat[["UserID"]].merge(self.user_genre_like_, on="UserID", how="left")
        u_g_cols = [f"u_like_{c}" for c in ALL_GENRES]
        ug_mat = ug[u_g_cols].fillna(self.global_like_rate_).to_numpy(dtype=np.float32)
        m_g_mat = feat[ALL_GENRES].fillna(0).to_numpy(dtype=np.float32)
        n_genres = np.maximum(m_g_mat.sum(axis=1), 1.0)
        feat["user_movie_genre_affinity"] = (ug_mat * m_g_mat).sum(axis=1) / n_genres
        feat["movie_n_genres"] = m_g_mat.sum(axis=1)

        # Hiệu kỳ vọng điểm (tương tác user-movie)
        feat["expected_rating_sum"] = (
            feat["user_mean_rating"] + feat["movie_mean_rating"] - self.global_rating_mean_
        )

        return feat.drop(columns=["UserID", "MovieID"])
