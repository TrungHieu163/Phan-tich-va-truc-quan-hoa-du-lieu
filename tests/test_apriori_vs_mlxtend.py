"""Kiểm thử đối chiếu thuật toán Apriori tự cài đặt với mlxtend (apriori & fpgrowth)."""

from __future__ import annotations

import pandas as pd
import pytest
from mlxtend.frequent_patterns import apriori, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from src.apriori_scratch import apriori_scratch


SAMPLE_TRANSACTIONS: list[list[str]] = [
    ["M1", "M2", "M3", "M5"],
    ["M1", "M2", "M4"],
    ["M1", "M3", "M4", "M5"],
    ["M2", "M3", "M5"],
    ["M1", "M2", "M3", "M4"],
    ["M1", "M3", "M5"],
    ["M2", "M4", "M5"],
    ["M1", "M2", "M3", "M5"],
    ["M1", "M2", "M5"],
    ["M3", "M4", "M5"],
]


def _mlxtend_to_dict(df: pd.DataFrame) -> dict[frozenset[str], float]:
    return {frozenset(row["itemsets"]): float(row["support"]) for _, row in df.iterrows()}


@pytest.mark.parametrize("min_sup", [0.2, 0.3, 0.5])
def test_apriori_scratch_matches_mlxtend(min_sup: float) -> None:
    """Tập phổ biến và support của apriori_scratch phải khớp 100% với mlxtend."""
    te = TransactionEncoder()
    encoded = te.fit(SAMPLE_TRANSACTIONS).transform(SAMPLE_TRANSACTIONS)
    df_tx = pd.DataFrame(encoded, columns=te.columns_)

    ref_apriori = _mlxtend_to_dict(apriori(df_tx, min_support=min_sup, use_colnames=True))
    ref_fpgrowth = _mlxtend_to_dict(fpgrowth(df_tx, min_support=min_sup, use_colnames=True))
    assert ref_apriori.keys() == ref_fpgrowth.keys()

    got = apriori_scratch(SAMPLE_TRANSACTIONS, min_sup=min_sup)
    assert isinstance(got, dict), "apriori_scratch phải trả về dict[frozenset, float]"
    assert set(got.keys()) == set(ref_apriori.keys()), (
        f"Khác tập phổ biến ở min_sup={min_sup}: "
        f"tự cài={len(got)}, mlxtend={len(ref_apriori)}"
    )
    for itemset, expected_sup in ref_apriori.items():
        assert abs(got[itemset] - expected_sup) < 1e-9, (
            f"Sai lệch support tại {itemset}: tự cài={got[itemset]}, mlxtend={expected_sup}"
        )
