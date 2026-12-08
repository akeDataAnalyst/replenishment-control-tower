"""Streamlit Control Tower for GCC Luxury Replenishment & Stock Health."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from app.components import (
    render_crisis_control,
    render_exceptions_queue,
    render_kpi_overview,
    render_stock_health_view,
)
from src.crisis_playbook import apply_crisis_playbook
from src.data_generator import generate_replenishment_dataset, load_yaml
from src.kpis import build_kpi_table
from src.minmax_engine import compute_supply_cover_and_minmax
from src.replenishment_engine import generate_replenishment_plan
from src.stock_health import evaluate_stock_health
from src.transfer_optimizer import optimize_boutique_transfers


st.set_page_config(
    page_title="GCC Replenishment Control Tower",
    page_icon="",
    layout="wide",
)


def _run_pipeline(
    project_root: Path,
    stores_cfg: Dict,
    policy_cfg: Dict,
    crisis_cfg: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base_df, _, _ = generate_replenishment_dataset(project_root=project_root, save_outputs=False)
    cover_df = compute_supply_cover_and_minmax(base_df, policy_cfg=policy_cfg, stores_cfg=stores_cfg)
    repl_df = generate_replenishment_plan(
        cover_df,
        policy_cfg=policy_cfg,
        stores_cfg=stores_cfg,
        crisis_cfg=crisis_cfg,
    )
    transfers_df, xfer_df = optimize_boutique_transfers(
        repl_df,
        policy_cfg=policy_cfg,
        stores_cfg=stores_cfg,
        crisis_cfg=crisis_cfg,
    )
    health_df = evaluate_stock_health(xfer_df, policy_cfg=policy_cfg)
    master_df = apply_crisis_playbook(health_df, crisis_cfg=crisis_cfg, policy_cfg=policy_cfg)
    return master_df, transfers_df


@st.cache_data(show_spinner="Loading control tower data...")
def load_data(project_root: Path, recompute: bool = False):
    cfg_dir = project_root / "config"
    proc_dir = project_root / "data" / "processed"

    stores_cfg = load_yaml(cfg_dir / "stores.yaml")
    policy_cfg = load_yaml(cfg_dir / "replenishment_policy.yaml")
    crisis_cfg = load_yaml(cfg_dir / "crisis_playbook.yaml")

    master_file = proc_dir / "control_tower_master.parquet"
    transfers_file = proc_dir / "boutique_transfers.parquet"

    if not recompute and master_file.exists():
        master_df = pd.read_parquet(master_file)
        transfers_df = pd.read_parquet(transfers_file) if transfers_file.exists() else pd.DataFrame()
        mode = "Parquet"
    else:
        master_df, transfers_df = _run_pipeline(project_root, stores_cfg, policy_cfg, crisis_cfg)
        mode = "Live Pipeline"

    return master_df, transfers_df, stores_cfg, policy_cfg, crisis_cfg, mode


def _save_snapshot(project_root: Path, master_df: pd.DataFrame, transfers_df: pd.DataFrame) -> Path:
    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    master_df.to_parquet(proc_dir / "control_tower_master.parquet", index=False)
    transfers_df.to_parquet(proc_dir / "boutique_transfers.parquet", index=False)
    build_kpi_table(df=master_df, transfers_df=transfers_df).to_parquet(
        proc_dir / "executive_kpis_17.parquet",
        index=False,
    )
    return proc_dir


def main() -> None:
    if "recompute" not in st.session_state:
        st.session_state["recompute"] = False

    master_df, transfers_df, stores_cfg, policy_cfg, crisis_cfg, mode = load_data(
        PROJECT_ROOT,
        recompute=st.session_state["recompute"],
    )

    with st.sidebar:
        st.header("Filters")

        countries = sorted(master_df["country"].dropna().unique().tolist()) if "country" in master_df.columns else []
        sel_countries = st.multiselect("Country", options=countries, default=countries)

        if "store_name" in master_df.columns:
            store_opts = sorted(
                master_df[master_df["country"].isin(sel_countries)]["store_name"].dropna().unique().tolist()
                if sel_countries and "country" in master_df.columns
                else master_df["store_name"].dropna().unique().tolist()
            )
        else:
            store_opts = []
        sel_stores = st.multiselect("Boutique", options=store_opts, default=store_opts)

        tiers = sorted(master_df["lifecycle_tier"].dropna().unique().tolist()) if "lifecycle_tier" in master_df.columns else []
        sel_tiers = st.multiselect("Lifecycle Tier", options=tiers, default=tiers)

        metiers = sorted(master_df["metier"].dropna().unique().tolist()) if "metier" in master_df.columns else []
        sel_metiers = st.multiselect("Metier", options=metiers, default=metiers)

        st.divider()
        if st.button("Recompute Engines", use_container_width=True):
            st.session_state["recompute"] = True
            load_data.clear()
            st.rerun()

        if st.button("Save Parquet Snapshot", use_container_width=True):
            saved = _save_snapshot(PROJECT_ROOT, master_df, transfers_df)
            st.success(f"Saved to {saved.name}/")

        st.divider()
        st.caption(f"Source: {mode}")
        st.caption("Developed by Aklilu Abera | Supply Chain Data Analyst")

    filtered = master_df.copy()
    if sel_countries and "country" in filtered.columns:
        filtered = filtered[filtered["country"].isin(sel_countries)]
    if sel_stores and "store_name" in filtered.columns:
        filtered = filtered[filtered["store_name"].isin(sel_stores)]
    if sel_tiers and "lifecycle_tier" in filtered.columns:
        filtered = filtered[filtered["lifecycle_tier"].isin(sel_tiers)]
    if sel_metiers and "metier" in filtered.columns:
        filtered = filtered[filtered["metier"].isin(sel_metiers)]

    hub_id = ((stores_cfg.get("network_hub") or {}).get("hub_id")) or "DXB_LDC"
    st.title("GCC Replenishment & Stock Health Control Tower")
    st.caption(f"Hub: {hub_id} · Markets: UAE, Kuwait, Qatar, Bahrain · Rows: {len(filtered):,}")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview",
            "Exceptions & Transfers",
            "Stock Health & Min/Max",
            "Crisis Playbook",
        ]
    )

    with tab1:
        render_kpi_overview(df=filtered, transfers_df=transfers_df)
    with tab2:
        render_exceptions_queue(df=filtered, transfers_df=transfers_df)
    with tab3:
        render_stock_health_view(df=filtered)
    with tab4:
        render_crisis_control(df=filtered, crisis_cfg=crisis_cfg, policy_cfg=policy_cfg)


if __name__ == "__main__":
    main()