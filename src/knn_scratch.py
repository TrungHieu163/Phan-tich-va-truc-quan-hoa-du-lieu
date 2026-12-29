"""Thuật toán phân lớp k-NN tự cài đặt bằng NumPy (tính khoảng cách Euclidean theo lô)."""

from __future__ import annotations

import numpy as np


class KNNClassifierScratch:
    """Bộ phân lớp k-láng giềng gần nhất (k-NN) tự cài đặt bằng NumPy."""

    def __init__(self, n_neighbors: int = 5, batch_size: int = 512) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors phải >= 1")
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self._x_train_sq_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifierScratch":
        """Lưu tập huấn luyện đã chuẩn hóa và bình phương chuẩn hàng."""
        self.X_train_ = np.asarray(X, dtype=np.float32)
        self.y_train_ = np.asarray(y, dtype=np.int64)
        self._x_train_sq_ = np.sum(self.X_train_ ** 2, axis=1)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất thuộc lớp dương (y = 1) bằng bầu chọn k láng giềng theo lô."""
        if self.X_train_ is None or self.y_train_ is None or self._x_train_sq_ is None:
            raise RuntimeError("Cần gọi fit() trước khi dự đoán.")

        X_arr = np.asarray(X, dtype=np.float32)
        n_samples = len(X_arr)
        probs = np.empty(n_samples, dtype=np.float64)
        k = self.n_neighbors

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            Xb = X_arr[start:end]
            xb_sq = np.sum(Xb ** 2, axis=1, keepdims=True)
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b^T
            dists = np.maximum(xb_sq + self._x_train_sq_[None, :] - 2.0 * (Xb @ self.X_train_.T), 0.0)
            nn_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]
            probs[start:end] = self.y_train_[nn_idx].mean(axis=1)

        return probs

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Dự đoán nhãn nhị phân (0 hoặc 1) từ xác suất lớp 1."""
        return (self.predict_proba(X) >= threshold).astype(np.int64)
