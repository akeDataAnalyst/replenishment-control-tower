"""
Inventory health, ageing triage, and carrying cost engine:
Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower.

Classifies boutique stock into Active / Healthy, Slow-Moving, Sleeping, Aged, and
EOL states, estimates carrying cost exposure in AED, and flags slow-moving or
aged stock for commercial and transfer review.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def evaluate_stock_health(
    df: pd.DataFrame,
    policy_cfg: Dict,
) -> pd.DataFrame:
    """
    Score inventory health, assign ageing/velocity status buckets, and compute
    carrying cost and trapped capital metrics per store-SKU row.
    """
    work = df.reset_index(drop=True).copy()
    if work.empty:
        return work

    health_cfg = policy_cfg.get("stock_health_thresholds", {})
    slow_age_days = float(health_cfg.get("slow_moving_min_age_days", 60))
    sleep_age_days = float(health_cfg.get("sleeping_min_age_days", 90))
    aged_age_days = float(health_cfg.get("aged_min_age_days", 120))
    eol_age_days = float(health_cfg.get("eol_min_age_days", 180))
    slow_vel_max = float(health_cfg.get("slow_weekly_sales_max", 0.50))
    sleep_vel_max = float(health_cfg.get("sleeping_weekly_sales_max", 0.10))
    weekly_carry_rate = float(health_cfg.get("weekly_carrying_cost_rate", 0.025))

    on_hand = work["on_hand_units"].fillna(0).to_numpy(dtype=float)
    age_days = (
        work["inventory_age_days"].fillna(30).to_numpy(dtype=float)
        if "inventory_age_days" in work.columns
        else np.full(len(work), 30.0)
    )
    avg_sales = (
        work["avg_weekly_sales"].fillna(1.0).to_numpy(dtype=float)
        if "avg_weekly_sales" in work.columns
        else np.ones(len(work), dtype=float)
    )
    unit_cost = (
        work["unit_cost_aed"].fillna(500.0).to_numpy(dtype=float)
        if "unit_cost_aed" in work.columns
        else np.full(len(work), 500.0)
    )
    unit_price = (
        work["unit_price_aed"].fillna(1200.0).to_numpy(dtype=float)
        if "unit_price_aed" in work.columns
        else np.full(len(work), 1200.0)
    )
    lifecycle_stage = (
        work["lifecycle_stage"].fillna("Core Active").astype(str)
        if "lifecycle_stage" in work.columns
        else pd.Series("Core Active", index=work.index)
    )

    is_eol_stage = lifecycle_stage.str.contains("End-of-Season|EOL|Exit", case=False, na=False).to_numpy()
    is_eol = (on_hand > 0) & ((age_days >= eol_age_days) | is_eol_stage)
    is_aged = (on_hand > 0) & (~is_eol) & (age_days >= aged_age_days)
    is_sleeping = (
        (on_hand > 0)
        & (~is_eol)
        & (~is_aged)
        & ((age_days >= sleep_age_days) | (avg_sales <= sleep_vel_max))
    )
    is_slow = (
        (on_hand > 0)
        & (~is_eol)
        & (~is_aged)
        & (~is_sleeping)
        & ((age_days >= slow_age_days) | (avg_sales <= slow_vel_max))
    )

    health_status = np.where(
        is_eol,
        "EOL",
        np.where(
            is_aged,
            "Aged",
            np.where(
                is_sleeping,
                "Sleeping",
                np.where(is_slow, "Slow-Moving", "Active / Healthy"),
            ),
        ),
    )

    age_weeks = age_days / 7.0
    inventory_cost_value_aed = np.round(on_hand * unit_cost, 2)
    inventory_retail_value_aed = np.round(on_hand * unit_price, 2)
    weekly_carrying_cost_aed = np.round(inventory_cost_value_aed * weekly_carry_rate, 2)
    accrued_carrying_cost_aed = np.round(
        inventory_cost_value_aed * weekly_carry_rate * np.minimum(age_weeks, 26.0),
        2,
    )

    trapped_capital_aed = np.where(
        np.isin(health_status, ["Slow-Moving", "Sleeping", "Aged", "EOL"]),
        inventory_cost_value_aed,
        0.0,
    )

    # Health score (0 to 100, higher is healthier)
    age_penalty = np.clip((age_days / max(eol_age_days, 1.0)) * 45.0, 0.0, 45.0)
    vel_bonus = np.clip((avg_sales / 5.0) * 35.0, 0.0, 35.0)
    base_score = np.where(on_hand > 0, 65.0 + vel_bonus - age_penalty, 50.0)
    health_score = np.round(np.clip(base_score, 5.0, 100.0), 1)

    flagged_slow_aged = np.isin(health_status, ["Slow-Moving", "Sleeping", "Aged", "EOL"]).astype(int)

    work["stock_health_status"] = health_status
    work["stock_health_score"] = health_score
    work["slow_or_aged_flag"] = flagged_slow_aged
    work["inventory_cost_value_aed"] = inventory_cost_value_aed
    work["inventory_retail_value_aed"] = inventory_retail_value_aed
    work["weekly_carrying_cost_aed"] = weekly_carrying_cost_aed
    work["accrued_carrying_cost_aed"] = accrued_carrying_cost_aed
    work["trapped_capital_aed"] = np.round(trapped_capital_aed, 2)

    return work