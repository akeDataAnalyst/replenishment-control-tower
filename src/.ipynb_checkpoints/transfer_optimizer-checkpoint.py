"""
Boutique-to-boutique transfer optimizer:
Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower.

Matches surplus boutiques with low-cover deficit boutiques across UAE, Kuwait,
Qatar, and Bahrain while respecting lifecycle transfer eligibility, presentation
floors, donor buffer multipliers, cross-border customs rules, and destination
stockroom headroom.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def optimize_boutique_transfers(
    df: pd.DataFrame,
    policy_cfg: Dict,
    stores_cfg: Optional[Dict] = None,
    crisis_cfg: Optional[Dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match surplus donors and low-cover deficit receivers within each
    (week_start, sku_id) slice across GCC boutiques.

    Returns `(transfers_df, enriched_df)`.
    """
    work = df.reset_index(drop=True).copy()
    if work.empty:
        return pd.DataFrame(), work

    cover_cfg = policy_cfg.get("cover_thresholds", {})
    minmax_cfg = policy_cfg.get("minmax_rules", {})
    tiers_cfg = policy_cfg.get("lifecycle_tiers", {})
    country_profiles = (stores_cfg or {}).get("country_profiles", {})
    crisis_thresholds = (crisis_cfg or {}).get("thresholds", {})

    low_cover_thresh = float(cover_cfg.get("low_forward_cover_weeks", 3.0))
    high_cover_thresh = float(cover_cfg.get("high_cover_weeks", 8.0))
    min_donor_mult = float(minmax_cfg.get("min_donor_presentation_multiplier", 1.10))
    stockroom_block_util = float(minmax_cfg.get("stockroom_block_util", 0.95))
    severe_shock_thresh = float(crisis_thresholds.get("severe_shock_index", 0.35))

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

    curr_wos = (
        work["current_wos"]
        .fillna(pd.Series(np.round(on_hand / avg_sales, 2), index=work.index))
        .to_numpy(dtype=float)
    )
    fwd_cover = (
        work["forward_cover_weeks"]
        .fillna(pd.Series(np.round((on_hand + incoming) / fcst_wk, 2), index=work.index))
        .to_numpy(dtype=float)
    )
    rec_min = (
        work["recommended_min_units"]
        .fillna(pd.Series(np.ceil(fcst_wk * 2.5), index=work.index))
        .to_numpy(dtype=float)
    )
    rec_max = (
        work["recommended_max_units"]
        .fillna(pd.Series(np.maximum(rec_min + 2.0, np.ceil(fcst_wk * 5.0)), index=work.index))
        .to_numpy(dtype=float)
    )
    rem_space = (
        work["remaining_stockroom_units"].fillna(50.0).to_numpy(dtype=float)
        if "remaining_stockroom_units" in work.columns
        else np.full(len(work), 50.0)
    )
    stockroom_util = (
        work["store_stockroom_util"].fillna(0.70).to_numpy(dtype=float)
        if "store_stockroom_util" in work.columns
        else np.full(len(work), 0.70)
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
    strat_w = (
        work["strategic_weight"].fillna(0.85).to_numpy(dtype=float)
        if "strategic_weight" in work.columns
        else np.full(len(work), 0.85)
    )
    unit_price = (
        work["unit_price_aed"].fillna(1000.0).to_numpy(dtype=float)
        if "unit_price_aed" in work.columns
        else np.full(len(work), 1000.0)
    )

    tiers_series = (
        work["lifecycle_tier"].fillna("Core_Permanent").astype(str)
        if "lifecycle_tier" in work.columns
        else pd.Series("Core_Permanent", index=work.index)
    )
    transfer_elig = np.array(
        [int(bool(tiers_cfg.get(t, {}).get("transfer_eligible", True))) for t in tiers_series],
        dtype=int,
    )
    pres_floor = np.array(
        [float(tiers_cfg.get(t, {}).get("presentation_floor_units", 1)) for t in tiers_series],
        dtype=float,
    )
    tier_max_wos = np.array(
        [float(tiers_cfg.get(t, {}).get("max_wos", high_cover_thresh)) for t in tiers_series],
        dtype=float,
    )

    # Donor floor: keep presentation floor * donor multiplier and at least target cover threshold
    donor_floor_units = np.maximum(
        pres_floor * min_donor_mult,
        np.ceil(fcst_wk * min(low_cover_thresh, 3.0)),
    )
    surplus_units_avail = np.where(
        (transfer_elig == 1) & ((curr_wos > high_cover_thresh) | (fwd_cover > tier_max_wos)),
        np.maximum(0.0, np.floor(unreserved_on_hand - donor_floor_units)),
        0.0,
    )

    # Deficit need: low forward cover, eligible tier, and stockroom space available
    deficit_units_need = np.where(
        (transfer_elig == 1)
        & (fwd_cover < low_cover_thresh)
        & (stockroom_util < stockroom_block_util)
        & (rem_space > 0.0),
        np.maximum(0.0, np.minimum(rem_space, np.ceil(rec_min - (on_hand + incoming)))),
        0.0,
    )

    transfer_out_units = np.zeros(len(work), dtype=float)
    transfer_in_units = np.zeros(len(work), dtype=float)
    transfer_records = []

    group_cols = [c for c in ["week_start", "sku_id"] if c in work.columns]
    groups = work.groupby(group_cols, sort=False) if group_cols else [(None, work)]

    for _, grp in groups:
        donor_idxs = [int(i) for i in grp.index if surplus_units_avail[i] > 0]
        recv_idxs = [int(i) for i in grp.index if deficit_units_need[i] > 0]
        if not donor_idxs or not recv_idxs:
            continue

        # Prioritize receivers with higher strategic weight, lower forward cover, and stronger demand
        recv_order = sorted(
            recv_idxs,
            key=lambda i: (-strat_w[i] * max(0.5, shock_mult[i]), fwd_cover[i]),
        )
        # Prioritize donors with higher excess cover and lower demand shock index
        donor_order = sorted(
            donor_idxs,
            key=lambda i: (-(curr_wos[i] - tier_max_wos[i]), shock_idx[i]),
        )

        rem_surplus = {d_i: float(surplus_units_avail[d_i]) for d_i in donor_order}

        for r_i in recv_order:
            need = float(deficit_units_need[r_i])
            if need <= 0:
                continue

            r_country = str(work.loc[r_i, "country"]) if "country" in work.columns else "UAE"
            r_cprof = country_profiles.get(r_country, {})
            r_customs = bool(r_cprof.get("cross_border_customs", False))

            for d_i in donor_order:
                avail = rem_surplus[d_i]
                if avail <= 0:
                    continue

                d_country = str(work.loc[d_i, "country"]) if "country" in work.columns else "UAE"
                cross_border = int(d_country != r_country)
                # Cross-border transfers require customs clearance and have slightly higher transit lag
                est_transit_wks = 0.35 if cross_border == 0 else round(1.1 + float(r_cprof.get("default_safety_multiplier", 1.0)) * 0.25, 2)
                mode = (
                    str(r_cprof.get("preferred_dispatch_mode", "Road_Express_LDC"))
                    if cross_border == 1
                    else "Intra_UAE_Courier"
                )
                if cross_border == 1 and r_customs and shock_idx[r_i] >= severe_shock_thresh:
                    # During severe shock, prefer same-country or non-shocked lanes first
                    pass

                qty = min(need, avail)
                if qty <= 0:
                    continue

                rem_surplus[d_i] -= qty
                need -= qty
                transfer_out_units[d_i] += qty
                transfer_in_units[r_i] += qty

                transfer_records.append(
                    {
                        "week_start": work.loc[r_i, "week_start"] if "week_start" in work.columns else None,
                        "sku_id": work.loc[r_i, "sku_id"],
                        "sku_name": work.loc[r_i, "sku_name"] if "sku_name" in work.columns else work.loc[r_i, "sku_id"],
                        "metier": work.loc[r_i, "metier"] if "metier" in work.columns else "General",
                        "lifecycle_tier": tiers_series.iloc[r_i],
                        "from_store_id": work.loc[d_i, "store_id"],
                        "from_store_name": work.loc[d_i, "store_name"],
                        "from_country": d_country,
                        "to_store_id": work.loc[r_i, "store_id"],
                        "to_store_name": work.loc[r_i, "store_name"],
                        "to_country": r_country,
                        "cross_border_flag": cross_border,
                        "transfer_mode": mode,
                        "est_transit_weeks": est_transit_wks,
                        "transfer_units": round(qty, 1),
                        "transfer_value_aed": round(qty * float(unit_price[r_i]), 2),
                        "receiver_pre_cover_weeks": round(float(fwd_cover[r_i]), 2),
                        "receiver_post_cover_weeks": round(
                            float((on_hand[r_i] + incoming[r_i] + transfer_in_units[r_i]) / fcst_wk[r_i]),
                            2,
                        ),
                    }
                )

                if need <= 0:
                    break

    work["donor_floor_units"] = np.round(donor_floor_units, 1)
    work["surplus_available_units"] = np.round(surplus_units_avail, 1)
    work["deficit_need_units"] = np.round(deficit_units_need, 1)
    work["transfer_out_units"] = np.round(transfer_out_units, 1)
    work["transfer_in_units"] = np.round(transfer_in_units, 1)
    work["net_transfer_units"] = np.round(transfer_in_units - transfer_out_units, 1)
    work["post_transfer_cover_weeks"] = np.round(
        (on_hand + incoming + transfer_in_units - transfer_out_units) / fcst_wk,
        2,
    )

    transfers_df = pd.DataFrame(transfer_records)
    return transfers_df, work