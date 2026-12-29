"""Tạo đặc trưng cho bài toán phân lớp — CHỈ dùng dữ liệu quá khứ theo Timestamp để chống rò rỉ nhãn."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.io_utils import ALL_GENRES


def _compute_past_std(sum_r: np.ndarray, sum_r2: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Tính độ lệch chuẩn mẫu (ddof=1) từ tổng tích lũy quá khứ; trả về 0 khi cnt < 2."""
    out = np.zeros_like(sum_r, dtype=np.float64)
    mask = cnt >= 2
    if np.any(mask):
        c = cnt[mask]
        var = (sum_r2[mask] - (sum_r[mask] ** 2) / c) / (c - 1.0)
        out[mask] = np.sqrt(np.maximum(var, 0.0))
    return out


@dataclass
class TrainStatsFeatureBuilder:
    """Tính thống kê tổng hợp từ dữ liệu huấn luyện (chỉ quá khứ nghiêm ngặt theo Timestamp).

    - `fit(train_ratings, movie_genres)` học thống kê cuối cùng trên toàn bộ `train_ratings`
      để dùng cho `transform(future_ratings, ...)` (validation/test tương lai).
    - `fit_transform_past(train_ratings, users, movies, movie_genres)` tạo đặc trưng cho
      chính `train_ratings` sao cho mỗi dòng i CHỈ dùng các dòng có `Timestamp < Timestamp[i]`
      (không bao giờ dùng chính dòng i hay các dòng tương lai/cùng Timestamp), đồng thời
      gọi `fit` trên `train_ratings` để sẵn sàng transform tập tương lai.
    """

    like_threshold: int = 4
    global_rating_mean_: float = field(init=False, default=3.0)
    global_like_rate_: float = field(init=False, default=0.5)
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

    def _build_static_frame(
        self,
        ratings_df: pd.DataFrame,
        users: pd.DataFrame,
        movies: pd.DataFrame,
        movie_genres: pd.DataFrame,
    ) -> pd.DataFrame:
        """Nối các đặc trưng tĩnh (nhân khẩu học, năm phát hành, multi-hot thể loại)."""
        base = ratings_df[["UserID", "MovieID"]].copy()
        u_static = users[["UserID", "Gender", "Age", "Occupation"]].copy()
        u_static["GenderMale"] = (u_static["Gender"] == "M").astype(np.int8)
        u_static = u_static.drop(columns=["Gender"])

        m_static = movies[["MovieID", "ReleaseYear"]].copy()
        median_year = float(movies["ReleaseYear"].median())
        m_static["ReleaseYear"] = m_static["ReleaseYear"].fillna(median_year).astype(np.float32)

        return (
            base.merge(u_static, on="UserID", how="left")
            .merge(m_static, on="MovieID", how="left")
            .merge(movie_genres, on="MovieID", how="left")
        )

    def fit_transform_past(
        self,
        train_ratings: pd.DataFrame,
        users: pd.DataFrame,
        movies: pd.DataFrame,
        movie_genres: pd.DataFrame,
    ) -> pd.DataFrame:
        """Tạo đặc trưng nhân quả (chỉ dùng dữ liệu có Timestamp < Timestamp[i]) cho tập train.

        Đồng thời gọi `self.fit(train_ratings, movie_genres)` để dùng cho validation/test sau này.
        """
        self.fit(train_ratings, movie_genres)

        df = train_ratings[["UserID", "MovieID", "Rating", "Timestamp"]].copy()
        df["_orig_idx"] = np.arange(len(df), dtype=np.int64)
        df["Rating"] = df["Rating"].astype(np.float64)
        df["Rating_sq"] = df["Rating"] ** 2
        df["IsLike"] = (df["Rating"] >= self.like_threshold).astype(np.float64)

        # Sắp xếp ổn định theo Timestamp tăng dần
        df = df.sort_values(["Timestamp", "UserID", "MovieID"], kind="mergesort").reset_index(drop=True)

        # 1. Thống kê toàn cục quá khứ nghiêm ngặt (Timestamp_j < Timestamp_i)
        g_ts = df.groupby("Timestamp", sort=False, as_index=False).agg(
            cnt=("Rating", "count"),
            sum_r=("Rating", "sum"),
            sum_l=("IsLike", "sum"),
        )
        cum_cnt = (g_ts["cnt"].cumsum() - g_ts["cnt"]).to_numpy(dtype=np.float64)
        cum_r = (g_ts["sum_r"].cumsum() - g_ts["sum_r"]).to_numpy(dtype=np.float64)
        cum_l = (g_ts["sum_l"].cumsum() - g_ts["sum_l"]).to_numpy(dtype=np.float64)
        g_ts["past_global_mean"] = np.where(cum_cnt > 0, cum_r / np.maximum(cum_cnt, 1.0), 3.0)
        g_ts["past_global_like"] = np.where(cum_cnt > 0, cum_l / np.maximum(cum_cnt, 1.0), 0.5)
        df = df.merge(g_ts[["Timestamp", "past_global_mean", "past_global_like"]], on="Timestamp", how="left")

        # 2. Thống kê User quá khứ nghiêm ngặt (Timestamp_j < Timestamp_i)
        u_ts = df.groupby(["UserID", "Timestamp"], sort=False, as_index=False).agg(
            cnt=("Rating", "count"),
            sum_r=("Rating", "sum"),
            sum_r2=("Rating_sq", "sum"),
            sum_l=("IsLike", "sum"),
        )
        u_cum = u_ts.groupby("UserID", sort=False)[["cnt", "sum_r", "sum_r2", "sum_l"]].cumsum() - u_ts[
            ["cnt", "sum_r", "sum_r2", "sum_l"]
        ]
        u_ts["u_cnt"] = u_cum["cnt"].to_numpy(dtype=np.float64)
        u_ts["u_sum_r"] = u_cum["sum_r"].to_numpy(dtype=np.float64)
        u_ts["u_sum_r2"] = u_cum["sum_r2"].to_numpy(dtype=np.float64)
        u_ts["u_sum_l"] = u_cum["sum_l"].to_numpy(dtype=np.float64)
        df = df.merge(
            u_ts[["UserID", "Timestamp", "u_cnt", "u_sum_r", "u_sum_r2", "u_sum_l"]],
            on=["UserID", "Timestamp"],
            how="left",
        )

        # 3. Thống kê Movie quá khứ nghiêm ngặt (Timestamp_j < Timestamp_i)
        m_ts = df.groupby(["MovieID", "Timestamp"], sort=False, as_index=False).agg(
            cnt=("Rating", "count"),
            sum_r=("Rating", "sum"),
            sum_r2=("Rating_sq", "sum"),
            sum_l=("IsLike", "sum"),
        )
        m_cum = m_ts.groupby("MovieID", sort=False)[["cnt", "sum_r", "sum_r2", "sum_l"]].cumsum() - m_ts[
            ["cnt", "sum_r", "sum_r2", "sum_l"]
        ]
        m_ts["m_cnt"] = m_cum["cnt"].to_numpy(dtype=np.float64)
        m_ts["m_sum_r"] = m_cum["sum_r"].to_numpy(dtype=np.float64)
        m_ts["m_sum_r2"] = m_cum["sum_r2"].to_numpy(dtype=np.float64)
        m_ts["m_sum_l"] = m_cum["sum_l"].to_numpy(dtype=np.float64)
        df = df.merge(
            m_ts[["MovieID", "Timestamp", "m_cnt", "m_sum_r", "m_sum_r2", "m_sum_l"]],
            on=["MovieID", "Timestamp"],
            how="left",
        )

        # 4. Thống kê User × Genre quá khứ nghiêm ngặt (Timestamp_j < Timestamp_i)
        g_cols = [c for c in ALL_GENRES if c in movie_genres.columns]
        mg = df[["UserID", "Timestamp", "MovieID", "IsLike"]].merge(movie_genres, on="MovieID", how="left")
        m_g_mat = mg[g_cols].fillna(0).to_numpy(dtype=np.float32)
        liked_g_mat = m_g_mat * mg["IsLike"].to_numpy(dtype=np.float32)[:, None]

        seen_cols = [f"_s_{c}" for c in g_cols]
        like_cols = [f"_l_{c}" for c in g_cols]
        ug_raw = pd.DataFrame(
            np.hstack([m_g_mat, liked_g_mat]),
            columns=seen_cols + like_cols,
        )
        ug_raw["UserID"] = df["UserID"].to_numpy()
        ug_raw["Timestamp"] = df["Timestamp"].to_numpy()
        ug_ts = ug_raw.groupby(["UserID", "Timestamp"], sort=False, as_index=False)[seen_cols + like_cols].sum()
        ug_cum = ug_ts.groupby("UserID", sort=False)[seen_cols + like_cols].cumsum() - ug_ts[seen_cols + like_cols]
        ug_ts[seen_cols + like_cols] = ug_cum

        df_ug = df[["UserID", "Timestamp"]].merge(ug_ts, on=["UserID", "Timestamp"], how="left")
        past_seen_g = df_ug[seen_cols].to_numpy(dtype=np.float32)
        past_like_g = df_ug[like_cols].to_numpy(dtype=np.float32)
        pg_like = df["past_global_like"].to_numpy(dtype=np.float32)[:, None]
        ug_rate = (past_like_g + pg_like) / (past_seen_g + 1.0)
        n_genres = np.maximum(m_g_mat.sum(axis=1), 1.0)
        affinity = (ug_rate * m_g_mat).sum(axis=1) / n_genres

        # Nối đặc trưng tĩnh theo đúng thứ tự đã sắp xếp
        feat = self._build_static_frame(df, users, movies, movie_genres)

        pg_mean = df["past_global_mean"].to_numpy(dtype=np.float64)
        pg_like_1d = df["past_global_like"].to_numpy(dtype=np.float64)

        u_cnt = df["u_cnt"].to_numpy(dtype=np.float64)
        u_sr = df["u_sum_r"].to_numpy(dtype=np.float64)
        u_sr2 = df["u_sum_r2"].to_numpy(dtype=np.float64)
        u_sl = df["u_sum_l"].to_numpy(dtype=np.float64)
        feat["user_mean_rating"] = np.where(u_cnt > 0, u_sr / np.maximum(u_cnt, 1.0), pg_mean)
        feat["user_std_rating"] = _compute_past_std(u_sr, u_sr2, u_cnt)
        feat["user_rating_count"] = u_cnt
        feat["user_like_rate"] = np.where(u_cnt > 0, u_sl / np.maximum(u_cnt, 1.0), pg_like_1d)
        feat["user_log_count"] = np.log1p(u_cnt)

        m_cnt = df["m_cnt"].to_numpy(dtype=np.float64)
        m_sr = df["m_sum_r"].to_numpy(dtype=np.float64)
        m_sr2 = df["m_sum_r2"].to_numpy(dtype=np.float64)
        m_sl = df["m_sum_l"].to_numpy(dtype=np.float64)
        feat["movie_mean_rating"] = np.where(m_cnt > 0, m_sr / np.maximum(m_cnt, 1.0), pg_mean)
        feat["movie_std_rating"] = _compute_past_std(m_sr, m_sr2, m_cnt)
        feat["movie_rating_count"] = m_cnt
        feat["movie_like_rate"] = np.where(m_cnt > 0, m_sl / np.maximum(m_cnt, 1.0), pg_like_1d)
        feat["movie_log_count"] = np.log1p(m_cnt)

        feat["user_movie_genre_affinity"] = affinity
        feat["movie_n_genres"] = m_g_mat.sum(axis=1)
        feat["expected_rating_sum"] = (
            feat["user_mean_rating"] + feat["movie_mean_rating"] - pg_mean
        )

        # Khôi phục lại đúng thứ tự dòng của train_ratings
        feat["_orig_idx"] = df["_orig_idx"].to_numpy()
        feat = feat.sort_values("_orig_idx").drop(columns=["_orig_idx", "UserID", "MovieID"]).reset_index(drop=True)
        return feat

    def transform(
        self,
        ratings_df: pd.DataFrame,
        users: pd.DataFrame,
        movies: pd.DataFrame,
        movie_genres: pd.DataFrame,
    ) -> pd.DataFrame:
        """Tạo ma trận đặc trưng cho một tập đánh giá tương lai sử dụng thống kê đã fit trên train."""
        base = ratings_df[["UserID", "MovieID"]].copy()

        # Đếm số người dùng / phim chưa từng gặp trong train
        known_users = set(self.user_stats_["UserID"].tolist())
        known_movies = set(self.movie_stats_["MovieID"].tolist())
        self.unseen_users_last_transform_ = int((~base["UserID"].isin(known_users)).sum())
        self.unseen_movies_last_transform_ = int((~base["MovieID"].isin(known_movies)).sum())

        feat = (
            self._build_static_frame(ratings_df, users, movies, movie_genres)
            .merge(self.user_stats_, on="UserID", how="left")
            .merge(self.movie_stats_, on="MovieID", how="left")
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

        # Bảo đảm thứ tự cột đồng nhất giữa fit_transform_past và transform
        col_order = [
            "Age",
            "Occupation",
            "GenderMale",
            "ReleaseYear",
            *ALL_GENRES,
            "user_mean_rating",
            "user_std_rating",
            "user_rating_count",
            "user_like_rate",
            "user_log_count",
            "movie_mean_rating",
            "movie_std_rating",
            "movie_rating_count",
            "movie_like_rate",
            "movie_log_count",
            "user_movie_genre_affinity",
            "movie_n_genres",
            "expected_rating_sum",
        ]
        return feat[col_order]
