"""
Supply-feasible replenishment engine:
Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower.

Computes requested replenishment vs. supply-feasible replenishment across UAE, Kuwait,
Qatar, and Bahrain, enforces LDC availability and store stockroom constraints, assigns
reason codes, and quantifies avoided stockout value in AED.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


REASON_CODES = [
    "low forward cover",
    "high cover",
    "ageing",
    "capacity constraint",
    "delivery delay",
    "allocation policy",
    "tourism shock",
    "forecast change",
]


def generate_replenishment_plan(
    df: pd.DataFrame,
    policy_cfg: Dict,
    stores_cfg: Optional[Dict] = None,
    crisis_cfg: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Evaluate replenishment requirements and allocate supply-feasible units
    per (week_start, sku_id) across Gulf stores without breaching stockroom
    capacity or Dubai LDC available stock.
    """
    work = df.reset_index(drop=True).copy()
    if work.empty:
        return work

    cover_cfg = policy_cfg.get("cover_thresholds", {})
    tiers_cfg = policy_cfg.get("lifecycle_tiers", {})
    health_cfg = policy_cfg.get("stock_health_thresholds", {})
    crisis_thresholds = (crisis_cfg or {}).get("thresholds", {})

    low_cover_thresh = float(cover_cfg.get("low_forward_cover_weeks", 3.0))
    critical_cover_thresh = float(cover_cfg.get("critical_forward_cover_weeks", 1.5))
    high_cover_thresh = float(cover_cfg.get("high_cover_weeks", 8.0))
    aged_days_thresh = float(health_cfg.get("aged_min_age_days", 120))
    severe_shock_thresh = float(crisis_thresholds.get("severe_shock_index", 0.35))

    on_hand = work["on_hand_units"].fillna(0).to_numpy(dtype=float)
    client_res = (
        work["client_reserved_units"].fillna(0).to_numpy(dtype=float)
        if "client_reserved_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    incoming = (
        work["incoming_receipts_units"].fillna(0).to_numpy(dtype=float)
        if "incoming_receipts_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )

    fcst_wk_series = (
        work["forecast_weekly_demand"].fillna(1.0).clip(lower=0.1)
        if "forecast_weekly_demand" in work.columns
        else pd.Series(1.0, index=work.index, dtype=float)
    )
    fcst_wk = fcst_wk_series.to_numpy(dtype=float)

    avg_sales_series = (
        work["avg_weekly_sales"].fillna(fcst_wk_series).clip(lower=0.1)
        if "avg_weekly_sales" in work.columns
        else fcst_wk_series
    )
    avg_sales = avg_sales_series.to_numpy(dtype=float)

    fwd_cover = (
        work["forward_cover_weeks"]
        .fillna(pd.Series(np.round((on_hand + incoming) / fcst_wk, 2), index=work.index))
        .to_numpy(dtype=float)
        if "forward_cover_weeks" in work.columns
        else np.round((on_hand + incoming) / fcst_wk, 2)
    )
    curr_wos = (
        work["current_wos"]
        .fillna(pd.Series(np.round(on_hand / avg_sales, 2), index=work.index))
        .to_numpy(dtype=float)
        if "current_wos" in work.columns
        else np.round(on_hand / avg_sales, 2)
    )
    rec_min = (
        work["recommended_min_units"]
        .fillna(pd.Series(np.ceil(fcst_wk * 2.5), index=work.index))
        .to_numpy(dtype=float)
        if "recommended_min_units" in work.columns
        else np.ceil(fcst_wk * 2.5)
    )
    rec_max = (
        work["recommended_max_units"]
        .fillna(pd.Series(np.maximum(rec_min + 2.0, np.ceil(fcst_wk * 5.0)), index=work.index))
        .to_numpy(dtype=float)
        if "recommended_max_units" in work.columns
        else np.maximum(rec_min + 2.0, np.ceil(fcst_wk * 5.0))
    )
    rem_space = (
        work["remaining_stockroom_units"].fillna(50.0).to_numpy(dtype=float)
        if "remaining_stockroom_units" in work.columns
        else np.full(len(work), 50.0)
    )
    stockroom_blocked = (
        work["stockroom_constrained_flag"].fillna(0).to_numpy(dtype=int)
        if "stockroom_constrained_flag" in work.columns
        else np.zeros(len(work), dtype=int)
    )
    delay_flag = (
        work["delivery_delay_flag"].fillna(0).to_numpy(dtype=int)
        if "delivery_delay_flag" in work.columns
        else np.zeros(len(work), dtype=int)
    )
    age_days = (
        work["inventory_age_days"].fillna(30).to_numpy(dtype=float)
        if "inventory_age_days" in work.columns
        else np.full(len(work), 30.0)
    )
    shock_idx = (
        work["store_demand_shock_index"].fillna(0.0).to_numpy(dtype=float)
        if "store_demand_shock_index" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    shock_mult = (
        work["demand_shock_multiplier"].fillna(1.0).to_numpy(dtype=float)
        if "demand_shock_multiplier" in work.columns
        else np.ones(len(work), dtype=float)
    )
    unit_price = (
        work["unit_price_aed"].fillna(1000.0).to_numpy(dtype=float)
        if "unit_price_aed" in work.columns
        else np.full(len(work), 1000.0)
    )
    strat_w = (
        work["strategic_weight"].fillna(0.85).to_numpy(dtype=float)
        if "strategic_weight" in work.columns
        else np.full(len(work), 0.85)
    )

    tiers_series = (
        work["lifecycle_tier"].fillna("Core_Permanent").astype(str)
        if "lifecycle_tier" in work.columns
        else pd.Series("Core_Permanent", index=work.index)
    )
    auto_repl = np.array(
        [int(bool(tiers_cfg.get(t, {}).get("auto_replenish", True))) for t in tiers_series],
        dtype=int,
    )
    ldc_holdback_share = np.array(
        [float(tiers_cfg.get(t, {}).get("ldc_holdback_share", 0.10)) for t in tiers_series],
        dtype=float,
    )

    # Position vs target Max (net of on-hand + incoming receipts)
    pipeline_units = on_hand + incoming
    raw_gap_to_max = np.maximum(0.0, np.ceil(rec_max - pipeline_units))
    needs_cover_boost = (fwd_cover < low_cover_thresh) | (pipeline_units < rec_min)

    requested_units = np.where(
        (auto_repl == 1) & needs_cover_boost,
        np.maximum(raw_gap_to_max, np.ceil(np.maximum(0.0, fcst_wk * low_cover_thresh - pipeline_units))),
        0.0,
    )
    # Respect remaining stockroom capacity on each store-SKU line
    space_capped_requested = np.minimum(requested_units, np.maximum(0.0, rem_space))
    space_capped_requested = np.where(stockroom_blocked == 1, 0.0, space_capped_requested)

    # Priority score for rationing constrained Dubai LDC stock
    urgency_term = np.maximum(0.0, (low_cover_thresh - fwd_cover) / max(low_cover_thresh, 0.5))
    priority_score = strat_w * (1.0 + urgency_term) * np.maximum(0.4, shock_mult)

    work["_req_units"] = space_capped_requested
    work["_prio"] = priority_score

    # Allocate per (week_start, sku_id) respecting Dubai LDC available stock and holdback
    approved_units = np.zeros(len(work), dtype=float)
    dc_avail_col = (
        work["dc_available_units"].fillna(0).to_numpy(dtype=float)
        if "dc_available_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )

    group_cols = [c for c in ["week_start", "sku_id"] if c in work.columns]
    if group_cols:
        for _, grp in work.groupby(group_cols, sort=False):
            idxs = grp.index.to_numpy()
            dc_pool_raw = float(dc_avail_col[idxs[0]])
            hb_rate = float(ldc_holdback_share[idxs[0]])
            distributable_pool = max(0.0, np.floor(dc_pool_raw * (1.0 - hb_rate)))

            order = idxs[np.argsort(-work.loc[idxs, "_prio"].to_numpy())]
            rem_pool = distributable_pool
            for r_idx in order:
                need = float(work.loc[r_idx, "_req_units"])
                take = min(need, rem_pool)
                approved_units[r_idx] = take
                rem_pool -= take
    else:
        approved_units = space_capped_requested.copy()

    unfulfilled_supply_units = np.maximum(0.0, np.round(space_capped_requested - approved_units, 1))
    projected_post_repl_cover = np.round((on_hand + incoming + approved_units) / fcst_wk, 2)

    # Root-cause classification & standardized reason code assignment
    stockout_root_cause = []
    reason_codes = []
    action_types = []
    stockouts_avoided_units = np.zeros(len(work), dtype=float)

    for i in range(len(work)):
        tier = tiers_series.iloc[i]
        is_low_cov = fwd_cover[i] < low_cover_thresh
        is_crit = fwd_cover[i] < critical_cover_thresh
        is_high_cov = curr_wos[i] > high_cover_thresh
        is_aged = age_days[i] >= aged_days_thresh
        is_blocked = stockroom_blocked[i] == 1
        is_delayed = delay_flag[i] == 1
        is_shocked = shock_idx[i] >= severe_shock_thresh
        req = space_capped_requested[i]
        app = approved_units[i]
        shortfall = unfulfilled_supply_units[i]

        if tier == "Scarce_Icon" and is_low_cov:
            root = "Intentional Scarcity / Allocation Policy"
            reason = "allocation policy"
            act = "Controlled LDC Allocation" if client_res[i] > 0 else "Monitor Exclusivity Cap"
        elif is_blocked and is_low_cov:
            root = "Stockroom Capacity Block"
            reason = "capacity constraint"
            act = "Hold / Clear Backroom"
        elif is_delayed and is_low_cov and incoming[i] > 0:
            root = "Delivery / Customs Delay"
            reason = "delivery delay"
            act = "Expedite / Track Receipt"
        elif app > 0 and shortfall > 0:
            root = "Partially Supply-Constrained Shortage"
            reason = "low forward cover"
            act = "Partial Replenish + Monitor LDC"
        elif shortfall > 0 and req > 0:
            root = "DC Supply-Constrained Shortage"
            reason = "allocation policy"
            act = "Waitlist LDC / Consider Transfer"
        elif app > 0 and is_shocked and (shock_mult[i] > 1.0):
            root = "Actionable Low Forward Cover"
            reason = "tourism shock"
            act = "Replenish (Shock-Adjusted)"
        elif app > 0 and abs(shock_mult[i] - 1.0) >= 0.15:
            root = "Actionable Low Forward Cover"
            reason = "forecast change"
            act = "Replenish (Forecast-Driven)"
        elif app > 0:
            root = "Actionable Low Forward Cover"
            reason = "low forward cover"
            act = "Urgent Replenish" if is_crit else "Standard Replenish"
        elif is_aged and is_high_cov:
            root = "Aged Excess Inventory"
            reason = "ageing"
            act = "Review Stock Health / Destock"
        elif is_high_cov:
            root = "Excess Forward Cover"
            reason = "high cover"
            act = "Pause Replenish / Review Transfer"
        elif is_shocked and shock_mult[i] < 0.90:
            root = "Demand Contraction Under Shock"
            reason = "tourism shock"
            act = "Hold / Reduce Intake"
        else:
            root = "Healthy / Within Policy"
            reason = "forecast change" if abs(shock_mult[i] - 1.0) >= 0.15 else "low forward cover"
            act = "No Action Required"

        stockout_root_cause.append(root)
        reason_codes.append(reason)
        action_types.append(act)

        if app > 0 and is_low_cov:
            demand_at_risk = max(0.0, np.ceil(fcst_wk[i] * low_cover_thresh - (on_hand[i] + incoming[i])))
            stockouts_avoided_units[i] = min(app, demand_at_risk)

    avoided_stockout_value_aed = np.round(stockouts_avoided_units * unit_price, 2)
    unfulfilled_risk_value_aed = np.round(
        np.where(fwd_cover < low_cover_thresh, unfulfilled_supply_units * unit_price, 0.0),
        2,
    )

    work["requested_replenishment_units"] = np.round(requested_units, 1)
    work["feasible_requested_units"] = np.round(space_capped_requested, 1)
    work["approved_replenishment_units"] = np.round(approved_units, 1)
    work["unfulfilled_supply_units"] = unfulfilled_supply_units
    work["projected_post_repl_cover_weeks"] = projected_post_repl_cover
    work["stockout_root_cause"] = stockout_root_cause
    work["reason_code"] = reason_codes
    work["replenishment_action"] = action_types
    work["stockouts_avoided_units"] = np.round(stockouts_avoided_units, 1)
    work["avoided_stockout_value_aed"] = avoided_stockout_value_aed
    work["unfulfilled_risk_value_aed"] = unfulfilled_risk_value_aed

    return work.drop(columns=["_req_units", "_prio"], errors="ignore")