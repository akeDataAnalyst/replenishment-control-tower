"""Crisis shock simulator and Protect/Reduce/Redirect/Hold/Exit Review board."""

from __future__ import annotations

from typing import Dict

import pandas as pd
import plotly.express as px
import streamlit as st

from src.crisis_playbook import apply_crisis_playbook


def render_crisis_control(
    df: pd.DataFrame,
    crisis_cfg: Dict,
    policy_cfg: Dict,
) -> None:
    """Render shock controls and playbook action summary."""
    st.subheader("Crisis Playbook Simulator")

    if df.empty:
        st.info("No records match the current filters.")
        return

    defaults = crisis_cfg.get("default_shock_scenario", {})
    init_t = int(round(float(defaults.get("tourism_change_pct", -0.40)) * 100))
    init_m = int(round(float(defaults.get("mall_footfall_change_pct", -0.30)) * 100))

    col1, col2 = st.columns(2)
    with col1:
        tourism_pct = st.slider("Tourism Shock (%)", min_value=-80, max_value=20, value=init_t, step=5)
    with col2:
        footfall_pct = st.slider("Mall Footfall Shock (%)", min_value=-70, max_value=20, value=init_m, step=5)

    sim_df = apply_crisis_playbook(
        df=df,
        crisis_cfg=crisis_cfg,
        policy_cfg=policy_cfg,
        tourism_shock_pct=tourism_pct / 100.0,
        mall_footfall_pct=footfall_pct / 100.0,
    )

    pb_tbl = (
        sim_df.groupby("crisis_playbook_action", as_index=False)
        .agg(
            rows=("sku_id", "count"),
            avg_shock_index=("sim_shock_index", "mean"),
            avg_stressed_cover_wks=("stressed_forward_cover_weeks", "mean"),
            base_approved_units=("approved_replenishment_units", "sum"),
            crisis_repl_units=("crisis_adjusted_replenishment_units", "sum"),
        )
        .round(2)
        .sort_values("rows", ascending=False)
    )

    actions = ["Protect", "Reduce", "Redirect", "Hold", "Exit Review"]
    lookup = pb_tbl.set_index("crisis_playbook_action").to_dict(orient="index")
    cards = st.columns(len(actions))
    for col, act in zip(cards, actions):
        row = lookup.get(act, {"rows": 0, "crisis_repl_units": 0.0})
        col.metric(act, f"{int(row['rows']):,} rows", f"{row['crisis_repl_units']:,.0f} units")

    fig = px.bar(
        sim_df.groupby(["country", "crisis_playbook_action"], as_index=False)["sku_id"]
        .count()
        .rename(columns={"sku_id": "rows"}),
        x="country",
        y="rows",
        color="crisis_playbook_action",
        barmode="stack",
        title="Playbook Actions by Country",
    )
    fig.update_layout(template="plotly_dark", height=360)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(pb_tbl, use_container_width=True, hide_index=True)