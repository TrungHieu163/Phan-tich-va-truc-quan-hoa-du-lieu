"""Cấu hình kiểu dáng thống nhất cho toàn bộ biểu đồ tiếng Việt của dự án."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from src.config import FIGURES_DIR, ensure_dirs

# Bảng màu phân biệt tốt cả khi nhìn màu lẫn in đen trắng (Colorblind-safe Okabe-Ito)
PALETTE: list[str] = [
    "#0072B2",  # Xanh dương đậm
    "#D55E00",  # Cam đỏ
    "#009E73",  # Xanh lục
    "#CC79A7",  # Tím hồng
    "#E69F00",  # Vàng cam
    "#56B4E9",  # Xanh da trời
    "#F0E442",  # Vàng nhạt
    "#333333",  # Xám đậm
]


def setup_plot_style() -> None:
    """Thiết lập font hỗ trợ tiếng Việt (DejaVu Sans) và giao diện biểu đồ thống nhất."""
    sns.set_theme(style="whitegrid", context="notebook", palette=PALETTE)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
            "axes.unicode_minus": False,
            "figure.figsize": (8.5, 4.8),
            "figure.dpi": 120,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(fig: plt.Figure, filename: str, figures_dir: Path = FIGURES_DIR) -> Path:
    """Lưu biểu đồ PNG dpi=200 vào outputs/figures/."""
    ensure_dirs()
    out_path = figures_dir / filename
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
