"""Thuật toán Apriori tự cài đặt (Join + Prune theo tính chất Apriori + đếm support)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations
from typing import TypeVar

T = TypeVar("T")


def apriori_scratch(
    transactions: Sequence[Iterable[T]],
    min_sup: float,
    max_len: int | None = None,
) -> dict[frozenset[T], float]:
    """Khai phá tập phổ biến bằng thuật toán Apriori tự cài đặt.

    Trả về từ điển {frozenset(itemset): support} khớp 100% với mlxtend.
    """
    n_tx = len(transactions)
    if n_tx == 0:
        return {}
    min_count = min_sup * n_tx

    # Bước 1: Tạo bitmask giao dịch cho từng mục đơn và lọc L_1
    item_bits: dict[T, int] = {}
    for idx, tx in enumerate(transactions):
        bit = 1 << idx
        for item in set(tx):
            item_bits[item] = item_bits.get(item, 0) | bit

    level_bits: dict[frozenset[T], int] = {
        frozenset([item]): mask
        for item, mask in item_bits.items()
        if mask.bit_count() >= min_count
    }
    frequent: dict[frozenset[T], float] = {
        fs: mask.bit_count() / n_tx for fs, mask in level_bits.items()
    }

    # Bước 2 & 3: Lặp Join + Prune (tính chất Apriori) + đếm support cho k = 2, 3, ...
    k = 2
    while level_bits and (max_len is None or k <= max_len):
        prev_sets = list(level_bits.keys())
        next_bits: dict[frozenset[T], int] = {}
        seen_cands: set[frozenset[T]] = set()

        for a, b in combinations(prev_sets, 2):
            cand = a | b
            if len(cand) != k or cand in seen_cands:
                continue
            seen_cands.add(cand)
            # Tỉa theo tính chất Apriori: mọi tập con cỡ k-1 phải thuộc L_{k-1}
            if all((cand - {x}) in level_bits for x in cand):
                mask = level_bits[a] & level_bits[b]
                if mask.bit_count() >= min_count:
                    next_bits[cand] = mask

        for fs, mask in next_bits.items():
            frequent[fs] = mask.bit_count() / n_tx
        level_bits = next_bits
        k += 1

    return frequent
