"""Stock health triage and Min/Max audit view."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st


def render_stock_health_view(df: pd.DataFrame) -> None:
    """Render stock health status breakdown, trapped capital chart, and Min/Max audit."""
    st.subheader("Stock Health & Min/Max Audit")

    if df.empty:
        st.info("No records match the current filters.")
        return

    health_tbl = (
        df.groupby("stock_health_status", as_index=False)
        .agg(
            rows=("sku_id", "count"),
            on_hand_units=("on_hand_units", "sum"),
            avg_age_days=("inventory_age_days", "mean"),
            trapped_capital_aed=("trapped_capital_aed", "sum"),
            weekly_carrying_cost_aed=("weekly_carrying_cost_aed", "sum"),
        )
        .round(2)
        .sort_values("trapped_capital_aed", ascending=False)
    )

    left, right = st.columns(2)
    with left:
        fig_health = px.bar(
            health_tbl,
            x="stock_health_status",
            y="trapped_capital_aed",
            color="stock_health_status",
            title="Trapped Capital (AED) by Stock Health Status",
        )
        fig_health.update_layout(template="plotly_dark", height=360, showlegend=False)
        st.plotly_chart(fig_health, use_container_width=True)

    with right:
        if "minmax_status" in df.columns:
            mm_tbl = (
                df.groupby(["country", "minmax_status"], as_index=False)["sku_id"]
                .count()
                .rename(columns={"sku_id": "rows"})
            )
            fig_mm = px.bar(
                mm_tbl,
                x="country",
                y="rows",
                color="minmax_status",
                barmode="group",
                title="Min/Max Status by Country",
            )
            fig_mm.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(fig_mm, use_container_width=True)

    st.dataframe(health_tbl, use_container_width=True, hide_index=True)

    audit_cols = [
        c
        for c in [
            "week_start",
            "store_name",
            "country",
            "sku_id",
            "lifecycle_tier",
            "on_hand_units",
            "inventory_age_days",
            "stock_health_status",
            "trapped_capital_aed",
            "current_min_units",
            "recommended_min_units",
            "current_max_units",
            "recommended_max_units",
            "minmax_status",
        ]
        if c in df.columns
    ]
    st.markdown("#### Detail Audit Table")
    st.dataframe(df[audit_cols].head(250), use_container_width=True, hide_index=True)