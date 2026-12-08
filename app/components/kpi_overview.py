"""Executive KPI cards and country/boutique cover & exposure charts."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from src.kpis import compute_executive_kpis, summarize_by_dimension


def render_kpi_overview(
    df: pd.DataFrame,
    transfers_df: Optional[pd.DataFrame] = None,
) -> None:
    """Render core KPI metrics and country/boutique charts."""
    st.subheader("Executive Overview")

    if df.empty:
        st.warning("No records match the current filters.")
        return

    kpis = compute_executive_kpis(df=df, transfers_df=transfers_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Actionable Stockout Rate", f"{kpis.get('KPI_02', 0.0):.1f}%")
    c2.metric("Avoided Stockout Value", f"AED {kpis.get('KPI_10', 0.0):,.0f}")
    c3.metric("Trapped Capital", f"AED {kpis.get('KPI_15', 0.0):,.0f}")
    c4.metric("Crisis Replenishment", f"{kpis.get('KPI_17', 0.0):,.0f} units")

    country_tbl = summarize_by_dimension(df, "country")
    store_tbl = summarize_by_dimension(df, "store_name")

    if not store_tbl.empty and "store_name" in df.columns and "country" in df.columns:
        country_map = (
            df[["store_name", "country"]]
            .dropna()
            .drop_duplicates("store_name")
            .set_index("store_name")["country"]
            .to_dict()
        )
        store_tbl = store_tbl.copy()
        store_tbl["country"] = store_tbl["store_name"].map(country_map).fillna("GCC")

    left, right = st.columns(2)
    with left:
        if not country_tbl.empty:
            fig_country = px.bar(
                country_tbl,
                x="country",
                y="avoided_stockout_aed",
                color="country",
                title="Avoided Stockout Value (AED) by Country",
            )
            fig_country.update_layout(template="plotly_dark", height=360, showlegend=False)
            st.plotly_chart(fig_country, use_container_width=True)

    with right:
        if not store_tbl.empty:
            color_col = "country" if "country" in store_tbl.columns else "store_name"
            fig_store = px.bar(
                store_tbl.sort_values("avg_forward_cover_wks", ascending=True),
                x="avg_forward_cover_wks",
                y="store_name",
                orientation="h",
                color=color_col,
                title="Average Forward Cover (Weeks) by Boutique",
            )
            fig_store.update_layout(template="plotly_dark", height=360)
            st.plotly_chart(fig_store, use_container_width=True)

    st.markdown("#### Country Summary")
    st.dataframe(country_tbl, use_container_width=True, hide_index=True)