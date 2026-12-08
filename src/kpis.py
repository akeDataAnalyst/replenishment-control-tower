"""
Executive KPI aggregation engine:
Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower.

Computes all 17 luxury replenishment, cover, transfer, stock health, and crisis
resilience KPIs across the GCC boutique network (UAE, Kuwait, Qatar, Bahrain)
and Dubai Logistics Distribution Center (DXB_LDC).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


KPI_DEFINITIONS: List[Dict[str, str]] = [
    {"kpi_id": "KPI_01", "name": "Stockout Rate (%)", "category": "Availability"},
    {"kpi_id": "KPI_02", "name": "Actionable Stockout Rate (%)", "category": "Availability"},
    {"kpi_id": "KPI_03", "name": "Low Forward Cover Rate (%)", "category": "Cover & Min/Max"},
    {"kpi_id": "KPI_04", "name": "High Cover / Overstock Rate (%)", "category": "Cover & Min/Max"},
    {"kpi_id": "KPI_05", "name": "Average Weeks of Supply (WOS)", "category": "Cover & Min/Max"},
    {"kpi_id": "KPI_06", "name": "Average Forward Cover (Weeks)", "category": "Cover & Min/Max"},
    {"kpi_id": "KPI_07", "name": "Min/Max Misalignment Rate (%)", "category": "Cover & Min/Max"},
    {"kpi_id": "KPI_08", "name": "Replenishment Fill Rate (%)", "category": "Replenishment & LDC"},
    {"kpi_id": "KPI_09", "name": "Approved Replenishment Units", "category": "Replenishment & LDC"},
    {"kpi_id": "KPI_10", "name": "Avoided Stockout Value (AED)", "category": "Replenishment & LDC"},
    {"kpi_id": "KPI_11", "name": "Unfulfilled Stockout Risk Value (AED)", "category": "Replenishment & LDC"},
    {"kpi_id": "KPI_12", "name": "Recommended Transfer Units", "category": "Transfers & Network"},
    {"kpi_id": "KPI_13", "name": "Cross-Border Transfer Share (%)", "category": "Transfers & Network"},
    {"kpi_id": "KPI_14", "name": "Slow-Moving & Aged Stock Share (%)", "category": "Stock Health"},
    {"kpi_id": "KPI_15", "name": "Trapped Capital Value (AED)", "category": "Stock Health"},
    {"kpi_id": "KPI_16", "name": "Weekly Carrying Cost Exposure (AED)", "category": "Stock Health"},
    {"kpi_id": "KPI_17", "name": "Crisis-Adjusted Replenishment Units", "category": "Crisis Playbook"},
]


def _safe_rate(numerator: float, denominator: float, scale: float = 100.0) -> float:
    if denominator <= 0:
        return 0.0
    return round((numerator / denominator) * scale, 2)


def compute_executive_kpis(
    df: pd.DataFrame,
    transfers_df: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """
    Compute all 17 luxury replenishment, stock health, transfer, and crisis KPIs
    from the enriched store-SKU control tower DataFrame (and optional transfers table).
    """
    if df is None or df.empty:
        return {item["kpi_id"]: 0.0 for item in KPI_DEFINITIONS}

    total_rows = float(len(df))
    on_hand = df["on_hand_units"].fillna(0).to_numpy(dtype=float) if "on_hand_units" in df.columns else np.zeros(len(df))
    stockout_mask = on_hand <= 0

    root_cause_series = (
        df["stockout_root_cause"].fillna("Healthy / Within Policy").astype(str)
        if "stockout_root_cause" in df.columns
        else pd.Series("Healthy / Within Policy", index=df.index)
    )
    non_actionable_causes = {
        "Intentional Scarcity / Allocation Policy",
        "Stockroom Capacity Block",
        "Delivery / Customs Delay",
    }
    actionable_stockout_mask = stockout_mask & (~root_cause_series.isin(non_actionable_causes).to_numpy())

    low_cover = (
        df["low_cover_flag"].fillna(0).to_numpy(dtype=float).sum()
        if "low_cover_flag" in df.columns
        else 0.0
    )
    high_cover = (
        df["high_cover_flag"].fillna(0).to_numpy(dtype=float).sum()
        if "high_cover_flag" in df.columns
        else 0.0
    )
    avg_wos = (
        float(df["current_wos"].fillna(0).mean())
        if "current_wos" in df.columns
        else 0.0
    )
    avg_fwd_cover = (
        float(df["forward_cover_weeks"].fillna(0).mean())
        if "forward_cover_weeks" in df.columns
        else 0.0
    )
    misaligned_rows = (
        float(df["minmax_misaligned_flag"].fillna(0).sum())
        if "minmax_misaligned_flag" in df.columns
        else 0.0
    )

    req_units = (
        float(df["feasible_requested_units"].fillna(df.get("requested_replenishment_units", 0)).sum())
        if ("feasible_requested_units" in df.columns or "requested_replenishment_units" in df.columns)
        else 0.0
    )
    app_units = (
        float(df["approved_replenishment_units"].fillna(0).sum())
        if "approved_replenishment_units" in df.columns
        else 0.0
    )
    avoided_aed = (
        float(df["avoided_stockout_value_aed"].fillna(0).sum())
        if "avoided_stockout_value_aed" in df.columns
        else 0.0
    )
    unfulfilled_risk_aed = (
        float(df["unfulfilled_risk_value_aed"].fillna(0).sum())
        if "unfulfilled_risk_value_aed" in df.columns
        else 0.0
    )

    if transfers_df is not None and not transfers_df.empty and "transfer_units" in transfers_df.columns:
        xfer_units = float(transfers_df["transfer_units"].fillna(0).sum())
        if "cross_border_flag" in transfers_df.columns:
            xb_units = float(
                transfers_df.loc[transfers_df["cross_border_flag"] == 1, "transfer_units"].fillna(0).sum()
            )
        else:
            xb_units = 0.0
    else:
        xfer_units = (
            float(df["transfer_in_units"].fillna(0).sum())
            if "transfer_in_units" in df.columns
            else 0.0
        )
        xb_units = 0.0

    slow_aged_rows = (
        float(df["slow_or_aged_flag"].fillna(0).sum())
        if "slow_or_aged_flag" in df.columns
        else 0.0
    )
    trapped_aed = (
        float(df["trapped_capital_aed"].fillna(0).sum())
        if "trapped_capital_aed" in df.columns
        else 0.0
    )
    weekly_carry_aed = (
        float(df["weekly_carrying_cost_aed"].fillna(0).sum())
        if "weekly_carrying_cost_aed" in df.columns
        else 0.0
    )
    crisis_repl_units = (
        float(df["crisis_adjusted_replenishment_units"].fillna(app_units).sum())
        if "crisis_adjusted_replenishment_units" in df.columns
        else app_units
    )

    return {
        "KPI_01": _safe_rate(float(stockout_mask.sum()), total_rows),
        "KPI_02": _safe_rate(float(actionable_stockout_mask.sum()), total_rows),
        "KPI_03": _safe_rate(low_cover, total_rows),
        "KPI_04": _safe_rate(high_cover, total_rows),
        "KPI_05": round(avg_wos, 2),
        "KPI_06": round(avg_fwd_cover, 2),
        "KPI_07": _safe_rate(misaligned_rows, total_rows),
        "KPI_08": _safe_rate(app_units, req_units) if req_units > 0 else 100.0,
        "KPI_09": round(app_units, 1),
        "KPI_10": round(avoided_aed, 2),
        "KPI_11": round(unfulfilled_risk_aed, 2),
        "KPI_12": round(xfer_units, 1),
        "KPI_13": _safe_rate(xb_units, xfer_units) if xfer_units > 0 else 0.0,
        "KPI_14": _safe_rate(slow_aged_rows, total_rows),
        "KPI_15": round(trapped_aed, 2),
        "KPI_16": round(weekly_carry_aed, 2),
        "KPI_17": round(crisis_repl_units, 1),
    }


def build_kpi_table(
    df: pd.DataFrame,
    transfers_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Return a clean tabular view of all 17 KPIs with ID, name, category, and value."""
    values = compute_executive_kpis(df=df, transfers_df=transfers_df)
    rows = []
    for item in KPI_DEFINITIONS:
        k_id = item["kpi_id"]
        rows.append(
            {
                "kpi_id": k_id,
                "kpi_name": item["name"],
                "category": item["category"],
                "value": values.get(k_id, 0.0),
            }
        )
    return pd.DataFrame(rows)


def summarize_by_dimension(
    df: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    """Aggregate operational, health, and crisis metrics by country, store, metier, or playbook action."""
    if df is None or df.empty or group_col not in df.columns:
        return pd.DataFrame()

    agg_map = {}
    for col, func in [
        ("sku_id", "count"),
        ("on_hand_units", lambda s: float((s <= 0).mean() * 100.0)),
        ("current_wos", "mean"),
        ("forward_cover_weeks", "mean"),
        ("approved_replenishment_units", "sum"),
        ("avoided_stockout_value_aed", "sum"),
        ("trapped_capital_aed", "sum"),
        ("weekly_carrying_cost_aed", "sum"),
        ("crisis_adjusted_replenishment_units", "sum"),
    ]:
        if col in df.columns:
            agg_map[col] = func

    if not agg_map:
        return pd.DataFrame()

    grouped = df.groupby(group_col, as_index=False).agg(agg_map)
    rename_map = {
        "sku_id": "rows",
        "on_hand_units": "stockout_rate_pct",
        "current_wos": "avg_wos",
        "forward_cover_weeks": "avg_forward_cover_wks",
        "approved_replenishment_units": "approved_units",
        "avoided_stockout_value_aed": "avoided_stockout_aed",
        "trapped_capital_aed": "trapped_capital_aed",
        "weekly_carrying_cost_aed": "weekly_carrying_cost_aed",
        "crisis_adjusted_replenishment_units": "crisis_repl_units",
    }
    grouped = grouped.rename(columns={k: v for k, v in rename_map.items() if k in grouped.columns})
    num_cols = grouped.select_dtypes(include=[np.number]).columns
    grouped[num_cols] = grouped[num_cols].round(2)
    return grouped