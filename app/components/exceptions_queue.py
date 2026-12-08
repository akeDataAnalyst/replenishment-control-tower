"""Reason-coded replenishment & transfer queue with planner status editor."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st


def render_exceptions_queue(
    df: pd.DataFrame,
    transfers_df: Optional[pd.DataFrame] = None,
) -> None:
    """Render reason-coded replenishment rows, planner editor, and transfer legs."""
    st.subheader("Replenishment & Transfer Queue")

    if df.empty:
        st.info("No records match the current filters.")
        return

    reason_options = sorted(df["reason_code"].dropna().unique().tolist()) if "reason_code" in df.columns else []
    selected_reasons = st.multiselect("Reason Code", options=reason_options, default=[], key="q_reasons")

    work = df.copy()
    if selected_reasons and "reason_code" in work.columns:
        work = work[work["reason_code"].isin(selected_reasons)]

    if "planner_status" not in work.columns:
        work["planner_status"] = "Pending Review"
    if "planner_notes" not in work.columns:
        work["planner_notes"] = ""

    cols = [
        c
        for c in [
            "week_start",
            "store_name",
            "country",
            "sku_id",
            "lifecycle_tier",
            "on_hand_units",
            "forward_cover_weeks",
            "requested_replenishment_units",
            "approved_replenishment_units",
            "unfulfilled_supply_units",
            "stockout_root_cause",
            "reason_code",
            "avoided_stockout_value_aed",
            "planner_status",
            "planner_notes",
        ]
        if c in work.columns
    ]

    edited = st.data_editor(
        work[cols].head(250),
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        column_config={
            "planner_status": st.column_config.SelectboxColumn(
                "Planner Status",
                options=["Pending Review", "Approved", "Expedite LDC", "Hold"],
                required=True,
            ),
            "planner_notes": st.column_config.TextColumn("Planner Notes"),
        },
        key="q_editor",
    )

    approved_n = int((edited["planner_status"] == "Approved").sum()) if "planner_status" in edited.columns else 0
    st.caption(f"Rows displayed: {len(edited):,} · Approved in view: {approved_n}")

    st.markdown("#### Boutique Transfers")
    if transfers_df is not None and not transfers_df.empty:
        t_df = transfers_df.copy()
        if "store_name" in df.columns:
            stores_in_view = set(df["store_name"].dropna().unique().tolist())
            t_df = t_df[
                t_df.get("to_store_name", pd.Series(dtype=str)).isin(stores_in_view)
                | t_df.get("from_store_name", pd.Series(dtype=str)).isin(stores_in_view)
            ]
        st.dataframe(t_df.head(200), use_container_width=True, hide_index=True)
    else:
        st.info("No boutique transfer legs for the selected scope.")