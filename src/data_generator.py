"""
Data generator:
Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower.

Simulates Gulf luxury store stock, Dubai LDC stock, incoming receipts, lead times,
stockroom capacity, inventory age, and tourism/footfall shock indicators across
UAE, Kuwait, Qatar, and Bahrain.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


SKU_CATALOG = [
    ("SKU_LG_001", "Birkin / Kelly Small Leather", "Leather Goods", "Small Leather & Bags", "Scarce_Icon", "Peak Coverage", 38500.0, 14500.0, 0.35),
    ("SKU_LG_002", "Bearn Wallet & Cardholder", "Leather Goods", "Small Leather & Bags", "Core_Permanent", "Core Active", 6400.0, 2200.0, 0.45),
    ("SKU_SC_001", "Carré 90 Silk Twill", "Silk & Scarves", "Silk Carrés", "Temporal_Intemporal", "Peak Coverage", 2150.0, 680.0, 0.65),
    ("SKU_SC_002", "Twilly Silk Ribbon", "Silk & Scarves", "Silk Accessories", "Core_Permanent", "Core Active", 890.0, 260.0, 0.58),
    ("SKU_PB_001", "Barénia Eau de Parfum 100ml", "Perfume & Beauty", "Fragrance", "Core_Permanent", "Core Active", 760.0, 210.0, 0.55),
    ("SKU_PB_002", "Rouge Hermès Seasonal Edition", "Perfume & Beauty", "Make-Up", "Temporal_Intemporal", "Markdown Review", 420.0, 130.0, 0.62),
    ("SKU_JW_001", "Chaîne d'Ancre Silver Bracelet", "Jewelry", "Fine & Fashion Jewelry", "Core_Permanent", "Core Active", 4950.0, 1650.0, 0.42),
    ("SKU_WA_001", "Cape Cod / Heure H Watch", "Watches", "Timepieces", "Scarce_Icon", "Core Active", 16800.0, 6200.0, 0.38),
    ("SKU_RT_001", "Seasonal Cashmere Knitwear", "Ready-to-Wear", "Apparel", "Temporal_Intemporal", "End-of-Season Exit", 5400.0, 1850.0, 0.48),
    ("SKU_HE_001", "Avalon Throw & Equestrian Gear", "Home & Equestrian", "Home & Saddlery", "Core_Permanent", "Launch Coverage", 6800.0, 2350.0, 0.40),
]


def load_yaml(path: Path) -> Dict:
    """Load a YAML file safely into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def generate_replenishment_dataset(
    project_root: Path,
    weeks: int = 24,
    start_date: str = "2025-07-07",
    seed: int = 42,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate store-level and Dubai LDC-level inventory, receipt, age, and shock data.

    Returns `(store_inventory_df, ldc_stock_df, shock_index_df)`.
    """
    rng = np.random.default_rng(seed)
    root = Path(project_root)

    stores_cfg = load_yaml(root / "config" / "stores.yaml")
    policy_cfg = load_yaml(root / "config" / "replenishment_policy.yaml")
    crisis_cfg = load_yaml(root / "config" / "crisis_playbook.yaml")

    stores_list = stores_cfg.get("stores", [])
    country_profiles = stores_cfg.get("country_profiles", {})
    default_shock = crisis_cfg.get("default_shock_scenario", {})
    resilient_set = set(crisis_cfg.get("resilient_metiers", []))

    week_dates = pd.date_range(start=start_date, periods=weeks, freq="W-MON")

    shock_rows = []
    for w_idx, wk in enumerate(week_dates):
        # Introduce a realistic regional tourism/mall shock window in the latter third of the horizon
        in_shock_window = w_idx >= int(weeks * 0.65)
        shock_scale = 1.0 if in_shock_window else 0.0

        tourism_delta = shock_scale * float(default_shock.get("tourism_change_pct", -0.40))
        footfall_delta = shock_scale * float(default_shock.get("mall_footfall_change_pct", -0.30))
        flight_delta = shock_scale * float(default_shock.get("flight_capacity_change_pct", -0.35))
        extra_customs_wk = shock_scale * float(default_shock.get("customs_delay_extra_weeks", 0.50))

        for st in stores_list:
            country = st["country"]
            c_prof = country_profiles.get(country, {})
            t_sens = float(st.get("tourism_shock_sensitivity", 0.5))
            t_share = float(st.get("tourist_sales_share", 0.35))
            l_share = float(st.get("local_vip_share", 0.65))
            res_mult = float(st.get("local_resilience_factor", 1.0))

            raw_shock_idx = (
                abs(tourism_delta) * t_share * t_sens * 1.4
                + abs(footfall_delta) * t_sens * 0.6
                + abs(flight_delta) * 0.25
            )
            store_shock_index = float(np.clip(raw_shock_idx + rng.normal(0.0, 0.02), 0.0, 1.0))
            demand_shock_mult = float(
                np.clip(
                    1.0
                    + (tourism_delta * t_share + footfall_delta * (0.5 * t_share + 0.2)) * t_sens
                    + shock_scale * (l_share * (res_mult - 1.0) * 0.6),
                    0.35,
                    1.35,
                )
            )

            shock_rows.append(
                {
                    "week_start": wk,
                    "store_id": st["store_id"],
                    "store_name": st["store_name"],
                    "country": country,
                    "store_tier": st["store_tier"],
                    "shock_active_flag": int(in_shock_window),
                    "tourism_change_pct": round(tourism_delta, 4),
                    "mall_footfall_change_pct": round(footfall_delta, 4),
                    "flight_capacity_change_pct": round(flight_delta, 4),
                    "store_demand_shock_index": round(store_shock_index, 4),
                    "demand_shock_multiplier": round(demand_shock_mult, 4),
                    "customs_delay_extra_weeks": round(extra_customs_wk, 2),
                    "cross_border_customs_flag": int(bool(c_prof.get("cross_border_customs", False))),
                }
            )

    shock_df = pd.DataFrame(shock_rows)

    ldc_rows = []
    for wk in week_dates:
        for sku_id, sku_name, metier, family, tier, stage, price_aed, cost_aed, _ in SKU_CATALOG:
            base_dc = 140 if tier == "Scarce_Icon" else (260 if tier == "Temporal_Intemporal" else 420)
            dc_on_hand = int(max(5, rng.poisson(base_dc)))
            dc_reserved_client = int(round(dc_on_hand * (0.35 if tier == "Scarce_Icon" else 0.12)))
            dc_available = max(0, dc_on_hand - dc_reserved_client)
            inbound_atelier = int(max(0, rng.poisson(base_dc * 0.35)))
            ldc_rows.append(
                {
                    "week_start": wk,
                    "sku_id": sku_id,
                    "sku_name": sku_name,
                    "metier": metier,
                    "product_family": family,
                    "lifecycle_tier": tier,
                    "lifecycle_stage": stage,
                    "unit_price_aed": price_aed,
                    "unit_cost_aed": cost_aed,
                    "dc_on_hand_units": dc_on_hand,
                    "dc_reserved_client_units": dc_reserved_client,
                    "dc_available_units": dc_available,
                    "dc_inbound_atelier_units": inbound_atelier,
                }
            )

    ldc_df = pd.DataFrame(ldc_rows)

    store_map = {s["store_id"]: s for s in stores_list}
    inv_rows = []

    for s_row in shock_df.itertuples(index=False):
        st = store_map[s_row.store_id]
        country = s_row.country
        c_prof = country_profiles.get(country, {})

        base_lt = float(st.get("base_lead_time_weeks", 1.0))
        cust_lt = float(st.get("customs_buffer_weeks", 0.0))
        lt_vol = float(st.get("transit_volatility_weeks", 0.2))
        eff_lead_time = max(
            0.25,
            base_lt + cust_lt + float(s_row.customs_delay_extra_weeks) + float(rng.normal(0.0, lt_vol * 0.4)),
        )

        store_cap = int(st.get("stockroom_capacity_units", 800))
        base_util = float(st.get("current_stockroom_util", 0.72))
        store_util = float(np.clip(base_util + rng.normal(0.0, 0.06), 0.35, 0.99))

        for sku_id, sku_name, metier, family, tier, stage, price_aed, cost_aed, base_t_sens in SKU_CATALOG:
            base_weekly_rate = {
                "Scarce_Icon": 2.2,
                "Core_Permanent": 9.5,
                "Temporal_Intemporal": 6.0,
            }.get(tier, 5.0)

            strat_w = float(st.get("strategic_weight", 0.85))
            t_share = float(st.get("tourist_sales_share", 0.35))
            l_share = float(st.get("local_vip_share", 0.65))
            is_resilient = metier in resilient_set

            # Blend store shock sensitivity with SKU tourist sensitivity
            eff_shock_mult = float(s_row.demand_shock_multiplier)
            if s_row.shock_active_flag == 1:
                sku_adj = 1.0 + float(s_row.tourism_change_pct) * t_share * base_t_sens * 0.4
                if is_resilient:
                    sku_adj *= 1.05
                eff_shock_mult = float(np.clip(0.5 * eff_shock_mult + 0.5 * sku_adj, 0.30, 1.35))

            avg_weekly_sales = max(0.2, base_weekly_rate * strat_w * rng.uniform(0.75, 1.25))
            forecast_weekly_demand = max(0.25, avg_weekly_sales * eff_shock_mult)
            demand_std = max(0.15, forecast_weekly_demand * rng.uniform(0.20, 0.48))

            # Simulate realistic mix of healthy stock, low cover, excess/aged stock, and stockouts
            scenario_roll = rng.random()
            if scenario_roll < 0.14:
                on_hand = 0
                age_days = int(rng.integers(15, 75))
            elif scenario_roll < 0.34:
                on_hand = int(max(1, rng.integers(1, max(2, int(np.ceil(forecast_weekly_demand * 1.4))))))
                age_days = int(rng.integers(10, 65))
            elif scenario_roll < 0.80:
                on_hand = int(max(2, rng.integers(2, max(4, int(np.ceil(forecast_weekly_demand * 6.5))))))
                age_days = int(rng.integers(15, 110))
            else:
                # Slow/sleeping/aged/EOL pocket
                on_hand = int(max(4, rng.integers(5, max(10, int(np.ceil(forecast_weekly_demand * 14.0))))))
                age_days = int(rng.integers(85, 220))

            # Slow down sales velocity on aged/EOL items
            realized_sales_rate = avg_weekly_sales * (0.25 if age_days >= 120 else (0.55 if age_days >= 80 else 1.0))
            units_sold_4w = round(realized_sales_rate * 4.0, 2)
            units_received_4w = max(1, int(round(max(units_sold_4w, forecast_weekly_demand * 3.5))))

            incoming_receipts = int(rng.choice([0, 0, 2, 4, 8, 12], p=[0.25, 0.15, 0.20, 0.18, 0.12, 0.10]))
            delivery_delay_flag = int(
                (incoming_receipts > 0)
                and (
                    (bool(c_prof.get("cross_border_customs", False)) and rng.random() < 0.25)
                    or (s_row.shock_active_flag == 1 and rng.random() < 0.30)
                )
            )
            client_reserved_units = int(
                min(on_hand, round(forecast_weekly_demand * (0.35 if tier == "Scarce_Icon" else 0.10)))
            )

            # Current configured Min / Max (intentionally misaligned on some rows for audit detection)
            misalign_roll = rng.random()
            base_min = max(1.0, forecast_weekly_demand * (eff_lead_time + 1.0) + 1.5 * demand_std)
            base_max = max(base_min + 2.0, forecast_weekly_demand * (eff_lead_time + 4.0) + 2.0 * demand_std)
            if misalign_roll < 0.20:
                current_min = round(base_min * 0.55, 1)
                current_max = round(base_max * 0.65, 1)
            elif misalign_roll < 0.38:
                current_min = round(base_min * 1.55, 1)
                current_max = round(base_max * 1.65, 1)
            else:
                current_min = round(base_min, 1)
                current_max = round(base_max, 1)

            inv_rows.append(
                {
                    "week_start": s_row.week_start,
                    "store_id": s_row.store_id,
                    "store_name": s_row.store_name,
                    "country": country,
                    "store_tier": s_row.store_tier,
                    "strategic_weight": strat_w,
                    "tourist_sales_share": t_share,
                    "local_vip_share": l_share,
                    "sku_id": sku_id,
                    "sku_name": sku_name,
                    "metier": metier,
                    "product_family": family,
                    "lifecycle_tier": tier,
                    "lifecycle_stage": stage,
                    "is_resilient_metier": int(is_resilient),
                    "unit_price_aed": price_aed,
                    "unit_cost_aed": cost_aed,
                    "lead_time_weeks": round(eff_lead_time, 2),
                    "cross_border_customs_flag": int(s_row.cross_border_customs_flag),
                    "delivery_delay_flag": delivery_delay_flag,
                    "store_capacity_units": store_cap,
                    "store_stockroom_util": round(store_util, 3),
                    "on_hand_units": int(on_hand),
                    "client_reserved_units": int(client_reserved_units),
                    "incoming_receipts_units": int(incoming_receipts),
                    "avg_weekly_sales": round(avg_weekly_sales, 2),
                    "forecast_weekly_demand": round(forecast_weekly_demand, 2),
                    "demand_std": round(demand_std, 2),
                    "units_sold_4w": units_sold_4w,
                    "units_received_4w": units_received_4w,
                    "inventory_age_days": int(age_days),
                    "current_min_units": current_min,
                    "current_max_units": current_max,
                    "shock_active_flag": int(s_row.shock_active_flag),
                    "tourism_change_pct": float(s_row.tourism_change_pct),
                    "mall_footfall_change_pct": float(s_row.mall_footfall_change_pct),
                    "store_demand_shock_index": float(s_row.store_demand_shock_index),
                    "demand_shock_multiplier": float(s_row.demand_shock_multiplier),
                }
            )

    inv_df = pd.DataFrame(inv_rows)

    # Merge LDC stock availability onto store-SKU rows for downstream feasibility checks
    merged_df = inv_df.merge(
        ldc_df[
            [
                "week_start",
                "sku_id",
                "dc_on_hand_units",
                "dc_reserved_client_units",
                "dc_available_units",
                "dc_inbound_atelier_units",
            ]
        ],
        on=["week_start", "sku_id"],
        how="left",
    )

    if save_outputs:
        raw_dir = root / "data" / "raw"
        proc_dir = root / "data" / "processed"
        raw_dir.mkdir(parents=True, exist_ok=True)
        proc_dir.mkdir(parents=True, exist_ok=True)

        inv_df.to_parquet(raw_dir / "store_inventory_raw.parquet", index=False)
        ldc_df.to_parquet(raw_dir / "ldc_stock_raw.parquet", index=False)
        shock_df.to_parquet(raw_dir / "shock_indicators_raw.parquet", index=False)
        merged_df.to_parquet(proc_dir / "network_inventory_base.parquet", index=False)

    return merged_df, ldc_df, shock_df


if __name__ == "__main__":
    project_dir = Path(__file__).resolve().parent.parent
    base_df, dc_df, sh_df = generate_replenishment_dataset(project_dir, save_outputs=True)
    print(f"Generated {len(base_df):,} store-SKU-week records across {base_df['store_id'].nunique()} GCC stores.")