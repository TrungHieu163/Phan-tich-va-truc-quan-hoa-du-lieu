"""Kiểm thử đối chiếu bộ phân lớp k-NN tự cài đặt với scikit-learn KNeighborsClassifier."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.knn_scratch import KNNClassifierScratch


@pytest.mark.parametrize("k", [3, 5, 11])
def test_knn_scratch_matches_sklearn(k: int) -> None:
    """Dự đoán nhãn và xác suất của KNNClassifierScratch phải khớp KNeighborsClassifier."""
    X, y = make_classification(
        n_samples=600,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        random_state=SEED,
    )
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    ref = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    ref.fit(X_train_s, y_train)
    ref_pred = ref.predict(X_test_s)
    ref_prob = ref.predict_proba(X_test_s)[:, 1]

    scratch = KNNClassifierScratch(n_neighbors=k, batch_size=64)
    scratch.fit(X_train_s, y_train)
    got_pred = scratch.predict(X_test_s)
    got_prob = scratch.predict_proba(X_test_s)

    agree_rate = float(np.mean(got_pred == ref_pred))
    assert agree_rate >= 0.99, f"Tỉ lệ khớp nhãn quá thấp ({agree_rate:.4f}) với k={k}"
    assert np.allclose(got_prob, ref_prob, atol=1e-6), f"Sai lệch xác suất dự đoán với k={k}"
