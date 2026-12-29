"""Tính các độ đo chất lượng luật kết hợp từ support(A), support(B), support(A∪B)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rule_metrics(
    sup_a: pd.Series | np.ndarray,
    sup_b: pd.Series | np.ndarray,
    sup_ab: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Tính confidence, lift, cosine, Kulczynski và Imbalance Ratio (IR) từ support.

    Công thức:
    - confidence = sup(AB) / sup(A)
    - lift       = sup(AB) / (sup(A) * sup(B))
    - cosine     = sup(AB) / sqrt(sup(A) * sup(B))
    - Kulc       = 0.5 * (sup(AB)/sup(A) + sup(AB)/sup(B))
    - IR         = |sup(A) - sup(B)| / (sup(A) + sup(B) - sup(AB))
    """
    a = np.asarray(sup_a, dtype=np.float64)
    b = np.asarray(sup_b, dtype=np.float64)
    ab = np.asarray(sup_ab, dtype=np.float64)

    confidence = np.divide(ab, a, out=np.zeros_like(ab), where=a > 0)
    lift = np.divide(ab, a * b, out=np.zeros_like(ab), where=(a * b) > 0)
    cosine = np.divide(ab, np.sqrt(a * b), out=np.zeros_like(ab), where=(a * b) > 0)
    conf_ab = np.divide(ab, a, out=np.zeros_like(ab), where=a > 0)
    conf_ba = np.divide(ab, b, out=np.zeros_like(ab), where=b > 0)
    kulczynski = 0.5 * (conf_ab + conf_ba)
    denom_ir = a + b - ab
    ir = np.divide(np.abs(a - b), denom_ir, out=np.zeros_like(ab), where=denom_ir > 0)

    return pd.DataFrame(
        {
            "confidence_calc": confidence,
            "lift_calc": lift,
            "cosine_calc": cosine,
            "kulczynski_calc": kulczynski,
            "ir_calc": ir,
        }
    )


def enrich_rules_dataframe(rules: pd.DataFrame) -> pd.DataFrame:
    """Bổ sung các cột độ đo tự tính vào DataFrame luật của mlxtend."""
    df = rules.copy()
    metrics = compute_rule_metrics(
        df["antecedent support"],
        df["consequent support"],
        df["support"],
    )
    for col in metrics.columns:
        df[col] = metrics[col].values
    return df
