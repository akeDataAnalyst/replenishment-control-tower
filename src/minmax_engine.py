"""
Weeks of supply, forward cover, and dynamic Min/Max calibration engine:
Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def compute_supply_cover_and_minmax(
    df: pd.DataFrame,
    policy_cfg: Dict,
    stores_cfg: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Calculate current/forward weeks of supply, dynamic Min/Max targets,
    and Min/Max parameter misalignment diagnostics per store-SKU row.
    """
    work = df.reset_index(drop=True).copy()
    if work.empty:
        return work

    cover_cfg = policy_cfg.get("cover_thresholds", {})
    minmax_cfg = policy_cfg.get("minmax_rules", {})
    tiers_cfg = policy_cfg.get("lifecycle_tiers", {})
    country_profiles = (stores_cfg or {}).get("country_profiles", {})

    review_weeks = float(
        ((stores_cfg or {}).get("network_hub", {}) or {}).get("review_period_weeks", 1.0)
    )
    min_z = float(minmax_cfg.get("min_service_level_z", 1.65))
    max_cycle_weeks = float(minmax_cfg.get("max_order_cycle_weeks", 4.0))
    low_ratio = float(minmax_cfg.get("misalignment_low_ratio", 0.75))
    high_ratio = float(minmax_cfg.get("misalignment_high_ratio", 1.35))
    low_cover_thresh = float(cover_cfg.get("low_forward_cover_weeks", 3.0))
    high_cover_thresh = float(cover_cfg.get("high_cover_weeks", 8.0))

    on_hand = work["on_hand_units"].fillna(0).to_numpy(dtype=float)
    client_res = (
        work["client_reserved_units"].fillna(0).to_numpy(dtype=float)
        if "client_reserved_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    unreserved_on_hand = np.maximum(0.0, on_hand - client_res)
    incoming = (
        work["incoming_receipts_units"].fillna(0).to_numpy(dtype=float)
        if "incoming_receipts_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )

    avg_sales_series = (
        work["avg_weekly_sales"].fillna(1.0).clip(lower=0.1)
        if "avg_weekly_sales" in work.columns
        else pd.Series(1.0, index=work.index, dtype=float)
    )
    avg_sales = avg_sales_series.to_numpy(dtype=float)

    fcst_wk_series = (
        work["forecast_weekly_demand"].fillna(avg_sales_series).clip(lower=0.1)
        if "forecast_weekly_demand" in work.columns
        else avg_sales_series
    )
    fcst_wk = fcst_wk_series.to_numpy(dtype=float)

    demand_std = (
        work["demand_std"].fillna(fcst_wk_series * 0.3).to_numpy(dtype=float)
        if "demand_std" in work.columns
        else fcst_wk * 0.3
    )
    lead_time = (
        work["lead_time_weeks"].fillna(1.0).clip(lower=0.25).to_numpy(dtype=float)
        if "lead_time_weeks" in work.columns
        else np.ones(len(work), dtype=float)
    )

    # Current Weeks of Supply (on-hand / historical weekly velocity) and Forward Cover
    current_wos = np.round(on_hand / avg_sales, 2)
    unreserved_wos = np.round(unreserved_on_hand / avg_sales, 2)
    forward_cover_weeks = np.round((on_hand + incoming) / fcst_wk, 2)
    net_available_cover_weeks = np.round((unreserved_on_hand + incoming) / fcst_wk, 2)

    # Demand over lead time + review period
    coverage_horizon_wks = lead_time + review_weeks
    expected_lead_demand = fcst_wk * coverage_horizon_wks

    tier_z_arr = np.full(len(work), min_z, dtype=float)
    tier_target_wos = np.full(
        len(work),
        float(cover_cfg.get("target_forward_cover_weeks", 5.0)),
        dtype=float,
    )
    tier_max_wos = np.full(len(work), high_cover_thresh, dtype=float)
    tier_pres_floor = np.ones(len(work), dtype=float)
    auto_repl_flag = np.ones(len(work), dtype=int)
    transfer_elig_flag = np.ones(len(work), dtype=int)

    if "lifecycle_tier" in work.columns:
        for idx, tier_name in enumerate(work["lifecycle_tier"].fillna("Core_Permanent")):
            t_cfg = tiers_cfg.get(str(tier_name), {})
            tier_z_arr[idx] = float(t_cfg.get("service_level_z", min_z))
            tier_target_wos[idx] = float(t_cfg.get("target_wos", 5.0))
            tier_max_wos[idx] = float(t_cfg.get("max_wos", high_cover_thresh))
            tier_pres_floor[idx] = float(t_cfg.get("presentation_floor_units", 1))
            auto_repl_flag[idx] = int(bool(t_cfg.get("auto_replenish", True)))
            transfer_elig_flag[idx] = int(bool(t_cfg.get("transfer_eligible", True)))

    country_mult = np.ones(len(work), dtype=float)
    if "country" in work.columns:
        for idx, c_name in enumerate(work["country"].fillna("UAE")):
            c_prof = country_profiles.get(str(c_name), {})
            country_mult[idx] = float(c_prof.get("default_safety_multiplier", 1.0))

    # Dynamic Safety Stock, Min (Reorder Point), and Max target
    safety_stock = np.maximum(
        tier_pres_floor,
        tier_z_arr * country_mult * demand_std * np.sqrt(coverage_horizon_wks),
    )
    rec_min = np.maximum(tier_pres_floor, np.ceil(expected_lead_demand + safety_stock))
    cycle_buffer = np.maximum(fcst_wk * max_cycle_weeks, fcst_wk * tier_target_wos)
    rec_max = np.maximum(
        rec_min + tier_pres_floor,
        np.ceil(
            np.minimum(
                fcst_wk * tier_max_wos,
                expected_lead_demand + safety_stock + cycle_buffer,
            )
        ),
    )

    curr_min = (
        work["current_min_units"].fillna(pd.Series(rec_min, index=work.index)).to_numpy(dtype=float)
        if "current_min_units" in work.columns
        else rec_min.copy()
    )
    curr_max = (
        work["current_max_units"].fillna(pd.Series(rec_max, index=work.index)).to_numpy(dtype=float)
        if "current_max_units" in work.columns
        else rec_max.copy()
    )

    min_ratio = curr_min / np.maximum(rec_min, 1.0)
    max_ratio = curr_max / np.maximum(rec_max, 1.0)

    is_too_low = (min_ratio < low_ratio) | (max_ratio < low_ratio)
    is_too_high = (min_ratio > high_ratio) | (max_ratio > high_ratio)

    minmax_status = np.where(
        is_too_low,
        "Too Low",
        np.where(is_too_high, "Too High", "Aligned"),
    )
    minmax_misaligned_flag = np.where(minmax_status == "Aligned", 0, 1).astype(int)

    # Stockroom capacity headroom check
    store_cap = (
        work["store_capacity_units"].fillna(800).to_numpy(dtype=float)
        if "store_capacity_units" in work.columns
        else np.full(len(work), 800.0)
    )
    stockroom_util = (
        work["store_stockroom_util"].fillna(0.70).to_numpy(dtype=float)
        if "store_stockroom_util" in work.columns
        else np.full(len(work), 0.70)
    )
    stockroom_block_util = float(minmax_cfg.get("stockroom_block_util", 0.95))
    est_store_total_stock = np.maximum(on_hand, store_cap * stockroom_util)
    remaining_stockroom_units = np.maximum(0.0, np.round(store_cap - est_store_total_stock, 1))
    stockroom_constrained_flag = np.where(
        (stockroom_util >= stockroom_block_util) | (remaining_stockroom_units <= 2.0),
        1,
        0,
    ).astype(int)

    work["unreserved_on_hand_units"] = np.round(unreserved_on_hand, 1)
    work["current_wos"] = current_wos
    work["unreserved_wos"] = unreserved_wos
    work["forward_cover_weeks"] = forward_cover_weeks
    work["net_available_cover_weeks"] = net_available_cover_weeks
    work["safety_stock_units"] = np.round(safety_stock, 1)
    work["recommended_min_units"] = np.round(rec_min, 1)
    work["recommended_max_units"] = np.round(rec_max, 1)
    work["min_delta_units"] = np.round(rec_min - curr_min, 1)
    work["max_delta_units"] = np.round(rec_max - curr_max, 1)
    work["minmax_status"] = minmax_status
    work["minmax_misaligned_flag"] = minmax_misaligned_flag
    work["auto_replenish_flag"] = auto_repl_flag
    work["transfer_eligible_flag"] = transfer_elig_flag
    work["remaining_stockroom_units"] = remaining_stockroom_units
    work["stockroom_constrained_flag"] = stockroom_constrained_flag
    work["low_cover_flag"] = (forward_cover_weeks < low_cover_thresh).astype(int)
    work["high_cover_flag"] = (current_wos > high_cover_thresh).astype(int)

    return work