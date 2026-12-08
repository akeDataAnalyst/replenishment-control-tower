"""
Crisis shock & replenishment playbook engine:
Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower.

Applies regional tourism/footfall/flight shock scenarios and assigns governed
playbook actions (Protect, Reduce, Redirect, Hold, Exit Review) across UAE,
Kuwait, Qatar, and Bahrain boutiques and product metiers.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


PLAYBOOK_ACTIONS = [
    "Protect",
    "Reduce",
    "Redirect",
    "Hold",
    "Exit Review",
]


def apply_crisis_playbook(
    df: pd.DataFrame,
    crisis_cfg: Dict,
    policy_cfg: Optional[Dict] = None,
    tourism_shock_pct: Optional[float] = None,
    mall_footfall_pct: Optional[float] = None,
) -> pd.DataFrame:
    """
    Simulate demand/supply shocks and classify each store-SKU row into a
    crisis playbook action: Protect, Reduce, Redirect, Hold, or Exit Review.
    """
    work = df.reset_index(drop=True).copy()
    if work.empty:
        return work

    default_shock = crisis_cfg.get("default_shock_scenario", {})
    actions_cfg = crisis_cfg.get("playbook_actions", {})
    thresholds_cfg = crisis_cfg.get("thresholds", {})
    resilient_metiers = set(crisis_cfg.get("resilient_metiers", []))
    sensitive_metiers = set(crisis_cfg.get("tourist_sensitive_metiers", []))

    t_shock = (
        float(tourism_shock_pct)
        if tourism_shock_pct is not None
        else float(default_shock.get("tourism_change_pct", -0.40))
    )
    m_shock = (
        float(mall_footfall_pct)
        if mall_footfall_pct is not None
        else float(default_shock.get("mall_footfall_change_pct", -0.30))
    )

    severe_shock_thresh = float(thresholds_cfg.get("severe_shock_index", 0.35))
    high_exposure_wos = float(thresholds_cfg.get("high_exposure_wos", 8.0))
    exit_age_days = float(thresholds_cfg.get("exit_review_age_days", 150))

    t_share = (
        work["tourist_sales_share"].fillna(0.35).to_numpy(dtype=float)
        if "tourist_sales_share" in work.columns
        else np.full(len(work), 0.35)
    )
    l_share = (
        work["local_vip_share"].fillna(0.65).to_numpy(dtype=float)
        if "local_vip_share" in work.columns
        else np.full(len(work), 0.65)
    )
    res_mult = (
        work["local_resilience_factor"].fillna(1.0).to_numpy(dtype=float)
        if "local_resilience_factor" in work.columns
        else np.ones(len(work), dtype=float)
    )
    base_fcst = (
        work["forecast_weekly_demand"].fillna(1.0).clip(lower=0.1).to_numpy(dtype=float)
        if "forecast_weekly_demand" in work.columns
        else np.ones(len(work), dtype=float)
    )
    on_hand = work["on_hand_units"].fillna(0).to_numpy(dtype=float)
    incoming = (
        work["incoming_receipts_units"].fillna(0).to_numpy(dtype=float)
        if "incoming_receipts_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    age_days = (
        work["inventory_age_days"].fillna(30).to_numpy(dtype=float)
        if "inventory_age_days" in work.columns
        else np.full(len(work), 30.0)
    )
    stockroom_blocked = (
        work["stockroom_constrained_flag"].fillna(0).to_numpy(dtype=int)
        if "stockroom_constrained_flag" in work.columns
        else np.zeros(len(work), dtype=int)
    )
    curr_wos = (
        work["current_wos"].fillna(0.0).to_numpy(dtype=float)
        if "current_wos" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    fwd_cover = (
        work["forward_cover_weeks"].fillna(0.0).to_numpy(dtype=float)
        if "forward_cover_weeks" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    surplus_avail = (
        work["surplus_available_units"].fillna(0.0).to_numpy(dtype=float)
        if "surplus_available_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    health_status = (
        work["stock_health_status"].fillna("Active / Healthy").astype(str)
        if "stock_health_status" in work.columns
        else pd.Series("Active / Healthy", index=work.index)
    )
    tiers_series = (
        work["lifecycle_tier"].fillna("Core_Permanent").astype(str)
        if "lifecycle_tier" in work.columns
        else pd.Series("Core_Permanent", index=work.index)
    )
    metiers_series = (
        work["metier"].fillna("General").astype(str)
        if "metier" in work.columns
        else pd.Series("General", index=work.index)
    )

    is_shock_active = (abs(t_shock) > 0.001) or (abs(m_shock) > 0.001)
    sim_shock_idx = np.zeros(len(work), dtype=float)
    sim_demand_mult = np.ones(len(work), dtype=float)
    playbook_action = []
    playbook_mult = np.ones(len(work), dtype=float)

    for i in range(len(work)):
        met = metiers_series.iloc[i]
        tier = tiers_series.iloc[i]
        h_stat = health_status.iloc[i]

        met_sens = 1.25 if met in sensitive_metiers else (0.65 if met in resilient_metiers else 1.0)
        s_idx = float(
            np.clip(
                (abs(t_shock) * t_share[i] * 1.3 + abs(m_shock) * (0.4 + 0.5 * t_share[i])) * met_sens,
                0.0,
                1.0,
            )
        )
        d_mult = float(
            np.clip(
                1.0
                + (t_shock * t_share[i] * 0.75 + m_shock * (0.35 + 0.4 * t_share[i])) * met_sens
                + (0.05 * l_share[i] * (res_mult[i] - 1.0) if is_shock_active else 0.0),
                0.35,
                1.30,
            )
        )

        sim_shock_idx[i] = round(s_idx, 4)
        sim_demand_mult[i] = round(d_mult, 4)

        if h_stat == "EOL" or (age_days[i] >= exit_age_days and curr_wos[i] >= high_exposure_wos):
            act = "Exit Review"
        elif stockroom_blocked[i] == 1 or (s_idx >= severe_shock_thresh and fwd_cover[i] >= high_exposure_wos):
            act = "Hold"
        elif surplus_avail[i] > 0 and (s_idx >= severe_shock_thresh or curr_wos[i] > high_exposure_wos):
            act = "Redirect"
        elif is_shock_active and (met in sensitive_metiers or d_mult < 0.85):
            act = "Reduce"
        else:
            act = "Protect"

        mult_val = float(actions_cfg.get(act, {}).get("replenishment_multiplier", 1.0))
        playbook_action.append(act)
        playbook_mult[i] = mult_val

    stressed_fcst = np.round(base_fcst * sim_demand_mult, 2)
    stressed_cover = np.round((on_hand + incoming) / np.maximum(stressed_fcst, 0.1), 2)
    base_approved = (
        work["approved_replenishment_units"].fillna(0.0).to_numpy(dtype=float)
        if "approved_replenishment_units" in work.columns
        else np.zeros(len(work), dtype=float)
    )
    crisis_adjusted_repl = np.round(base_approved * playbook_mult, 1)

    work["sim_tourism_change_pct"] = round(t_shock, 4)
    work["sim_mall_footfall_change_pct"] = round(m_shock, 4)
    work["sim_shock_index"] = sim_shock_idx
    work["sim_demand_multiplier"] = sim_demand_mult
    work["stressed_weekly_demand"] = stressed_fcst
    work["stressed_forward_cover_weeks"] = stressed_cover
    work["crisis_playbook_action"] = playbook_action
    work["crisis_replenishment_multiplier"] = np.round(playbook_mult, 2)
    work["crisis_adjusted_replenishment_units"] = crisis_adjusted_repl

    return work