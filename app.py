"""Dashboard Streamlit một màn hình — PT10 Phân tích hành vi xem phim & gợi ý (MovieLens 1M).

Đọc dữ liệu đã tính sẵn từ data/processed/, outputs/tables/ và results/summary.json
với st.cache_data; không khai phá lại từ đầu mỗi lần người dùng tương tác.
"""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    MIN_KULC_STRONG,
    MIN_LIFT_STRONG,
    PROCESSED_DIR,
    SUMMARY_PATH,
    TABLES_DIR,
)
from src.io_utils import AGE_ORDER, ALL_GENRES

st.set_page_config(
    page_title="PT10 — Phân tích hành vi xem phim MovieLens 1M",
    page_icon="🎬",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, object]:
    """Nạp toàn bộ dữ liệu đã tính sẵn vào bộ nhớ đệm."""
    summary: dict[str, object] = {}
    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    rules_path = PROCESSED_DIR / "rules_all.parquet"
    rules_df = pd.read_parquet(rules_path) if rules_path.exists() else pd.DataFrame()

    user_genre_age_path = PROCESSED_DIR / "genre_age_gender_stats.parquet"
    genre_age_df = (
        pd.read_parquet(user_genre_age_path) if user_genre_age_path.exists() else pd.DataFrame()
    )

    movies_path = PROCESSED_DIR / "movies_clean.parquet"
    movies_df = pd.read_parquet(movies_path) if movies_path.exists() else pd.DataFrame()

    cls_path = TABLES_DIR / "b5_2.csv"
    cls_df = pd.read_csv(cls_path) if cls_path.exists() else pd.DataFrame()

    return {
        "summary": summary,
        "rules": rules_df,
        "genre_age": genre_age_df,
        "movies": movies_df,
        "cls": cls_df,
    }


def build_ego_network_figure(rules_df: pd.DataFrame, selected_movie: str) -> go.Figure:
    """Vẽ đồ thị lân cận (ego graph) của một phim từ bảng luật đã lọc."""
    sub = rules_df[
        (rules_df["antecedent_str"] == selected_movie)
        | (rules_df["consequent_str"] == selected_movie)
    ].head(15)

    G = nx.Graph()
    G.add_node(selected_movie, is_center=True)
    for _, row in sub.iterrows():
        src = str(row["antecedent_str"])
        dst = str(row["consequent_str"])
        G.add_edge(src, dst, lift=float(row["lift"]), conf=float(row["confidence"]))

    if G.number_of_nodes() <= 1:
        fig = go.Figure()
        fig.add_annotation(
            text="Không có luật kết hợp nào khớp bộ lọc hiện tại cho phim này.",
            showarrow=False,
            font=dict(size=13),
        )
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
        return fig

    pos = nx.spring_layout(G, seed=42, k=1.2)
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.5, color="#888888"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        node_text.append(n)
        if n == selected_movie:
            node_color.append("#D55E00")
            node_size.append(22)
        else:
            node_color.append("#0072B2")
            node_size.append(14)

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[t if len(t) <= 26 else t[:24] + "…" for t in node_text],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(color=node_color, size=node_size, line=dict(width=1, color="white")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title=f"Đồ thị lân cận của phim: {selected_movie}",
        showlegend=False,
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def main() -> None:
    data = load_dashboard_data()
    summary: dict[str, object] = data["summary"]  # type: ignore[assignment]
    rules_df: pd.DataFrame = data["rules"]  # type: ignore[assignment]
    genre_age_df: pd.DataFrame = data["genre_age"]  # type: ignore[assignment]
    movies_df: pd.DataFrame = data["movies"]  # type: ignore[assignment]
    cls_df: pd.DataFrame = data["cls"]  # type: ignore[assignment]

    st.title("🎬 PT10 — Dashboard Phân tích Hành vi Xem phim & Gợi ý (MovieLens 1M)")

    if not summary:
        st.warning(
            "Chưa có dữ liệu tổng hợp. Hãy chạy các notebook 01 → 06 trước khi mở dashboard."
        )
        return

    # 1. Hàng KPI chính (5 chỉ số)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Số người dùng", f"{int(summary.get('n_users', 0)):,}")
    c2.metric("Số phim được đánh giá", f"{int(summary.get('n_movies_rated', 0)):,}")
    like_rate = float(summary.get("like_rate_ge4", 0.0)) * 100
    c3.metric("Tỉ lệ thích (≥ 4 sao)", f"{like_rate:.1f}%")
    c4.metric("Số luật kết hợp mạnh", f"{int(summary.get('n_rules_strong', 0)):,}")
    best_auc = float(summary.get("best_model_roc_auc", 0.0))
    best_f1 = float(summary.get("best_model_f1", 0.0))
    c5.metric("Mô hình tốt nhất (AUC / F1)", f"{best_auc:.3f} / {best_f1:.3f}")

    # 2. Thanh bộ lọc bên trái
    with st.sidebar:
        st.header("Bộ lọc tương tác")
        age_options = ["Tất cả"] + AGE_ORDER
        sel_ages = st.multiselect("Nhóm tuổi", AGE_ORDER, default=AGE_ORDER)
        sel_gender = st.radio("Giới tính", ["Tất cả", "Nam (M)", "Nữ (F)"], horizontal=True)
        sel_genre = st.selectbox("Thể loại phim (lọc luật)", ["Tất cả"] + ALL_GENRES)
        min_lift = st.slider("Ngưỡng Lift tối thiểu", 1.0, 5.0, float(MIN_LIFT_STRONG), 0.1)
        min_kulc = st.slider("Ngưỡng Kulczynski tối thiểu", 0.1, 0.95, float(MIN_KULC_STRONG), 0.05)
        min_conf = st.slider("Ngưỡng Confidence tối thiểu", 0.3, 0.95, 0.60, 0.05)

    # Lọc bảng luật
    filtered_rules = rules_df.copy()
    if not filtered_rules.empty:
        filtered_rules = filtered_rules[
            (filtered_rules["lift"] >= min_lift)
            & (filtered_rules["kulczynski_calc"] >= min_kulc)
            & (filtered_rules["confidence"] >= min_conf)
        ]
        if sel_genre != "Tất cả" and "genres_combined" in filtered_rules.columns:
            filtered_rules = filtered_rules[
                filtered_rules["genres_combined"].str.contains(sel_genre, na=False, regex=False)
            ]

    # 3. Hàng giữa: Gợi ý phim (Q1) + Đồ thị lân cận
    left, right = st.columns([1.15, 1.0])

    with left:
        st.subheader("Q1. Gợi ý phim kèm theo từ luật kết hợp")
        if not filtered_rules.empty:
            single_ant = filtered_rules[filtered_rules["antecedent_len"] == 1]
            movie_choices = sorted(single_ant["antecedent_str"].unique().tolist())
            if not movie_choices:
                movie_choices = sorted(filtered_rules["antecedent_str"].unique().tolist())
            selected_movie = st.selectbox("Chọn một phim đã thích:", movie_choices)

            recs = filtered_rules[filtered_rules["antecedent_str"] == selected_movie].sort_values(
                ["lift", "confidence"], ascending=False
            )
            if not recs.empty:
                st.dataframe(
                    recs[["consequent_str", "support", "confidence", "lift", "kulczynski_calc"]]
                    .head(10)
                    .rename(
                        columns={
                            "consequent_str": "Phim gợi ý kèm",
                            "support": "Support",
                            "confidence": "Confidence",
                            "lift": "Lift",
                            "kulczynski_calc": "Kulczynski",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("Không có phim gợi ý nào thỏa ngưỡng lọc cho phim này.")
        else:
            selected_movie = ""
            st.info("Không có luật nào thỏa ngưỡng lọc hiện tại. Hãy giảm Lift hoặc Confidence.")

    with right:
        st.subheader("Mạng lân cận phim (từ luật đã lọc)")
        if selected_movie and not filtered_rules.empty:
            fig_net = build_ego_network_figure(filtered_rules, selected_movie)
            st.plotly_chart(fig_net, use_container_width=True)
        else:
            st.info("Chọn một phim ở bên trái để xem đồ thị lân cận.")

    # 4. Hàng dưới: Heatmap Thể loại × Nhóm tuổi (Q2) + Kết quả mô hình phân lớp (Q3)
    b_left, b_right = st.columns([1.25, 1.0])

    with b_left:
        st.subheader("Q2. Tỉ lệ thích theo Thể loại × Nhóm tuổi")
        if not genre_age_df.empty:
            gdf = genre_age_df[genre_age_df["AgeGroup"].isin(sel_ages)].copy()
            if sel_gender == "Nam (M)":
                gdf = gdf[gdf["Gender"] == "M"]
            elif sel_gender == "Nữ (F)":
                gdf = gdf[gdf["Gender"] == "F"]

            if not gdf.empty:
                piv = (
                    gdf.groupby(["Genre", "AgeGroup"], as_index=False)
                    .agg(likes=("likes", "sum"), total=("total", "sum"))
                    .assign(like_rate=lambda d: d["likes"] / d["total"].clip(lower=1))
                    .pivot(index="Genre", columns="AgeGroup", values="like_rate")
                )
                cols_present = [a for a in AGE_ORDER if a in piv.columns]
                piv = piv[cols_present]
                fig_hm = px.imshow(
                    piv,
                    color_continuous_scale="YlGnBu",
                    aspect="auto",
                    labels=dict(x="Nhóm tuổi", y="Thể loại", color="Tỉ lệ thích"),
                    zmin=0.35,
                    zmax=0.80,
                )
                fig_hm.update_layout(height=380, margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(fig_hm, use_container_width=True)
            else:
                st.info("Không có dữ liệu khớp bộ lọc tuổi/giới tính.")

    with b_right:
        st.subheader("Q3. So sánh mô hình dự đoán thích phim")
        if not cls_df.empty:
            st.dataframe(cls_df, use_container_width=True, hide_index=True)
        if not filtered_rules.empty:
            top_r = filtered_rules.sort_values("lift", ascending=False).head(8).copy()
            top_r["rule"] = top_r["antecedent_str"].str.slice(0, 18) + " → " + top_r["consequent_str"].str.slice(0, 18)
            fig_bar = px.bar(
                top_r,
                x="lift",
                y="rule",
                orientation="h",
                color="confidence",
                color_continuous_scale="Blues",
                labels={"lift": "Lift", "rule": "Luật", "confidence": "Confidence"},
                title="Top 8 luật mạnh nhất theo bộ lọc",
            )
            fig_bar.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=35, b=10),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    _ = movies_df  # giữ sẵn trong cache nếu cần mở rộng tra cứu nhanh


if __name__ == "__main__":
    main()
