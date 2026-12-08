# **Crisis-Resilient Luxury Retail Replenishment & Stock Health Control Tower**
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-brightgreen)](https://replenishment-control-tower-n32iyhlugf8vkmqrjyzyxb.streamlit.app/)

## **Description**

An end-to-end replenishment, stock health, inter-boutique transfer, and crisis playbook control tower engineered for a 6-boutique GCC luxury retail network -Dubai Mall, Mall of the Emirates, Abu Dhabi, Kuwait, Qatar, and Bahrain - supplied by the Dubai Logistics Distribution Center (`DXB_LDC`). The system pairs YAML-governed planning policies (`stores.yaml`, `replenishment_policy.yaml`, `crisis_playbook.yaml`) with modular Python analytical engines, Jupyter validation notebooks, and an interactive Streamlit dashboard.

## **Problem**

Luxury retail networks across the Gulf face operational and demand friction that static reorder rules fail to resolve cleanly:

* **Cross-Border Lead-Time & Customs Volatility:** Shipments from `DXB_LDC` into cross-border markets (`Kuwait`, `Qatar`, and `Bahrain`) experience customs clearance buffers, dispatch delays, and transit lag variability compared with intra-UAE boutiques.
* **Ambiguous Stockout Signals:** Treating every zero-stock or low-cover line as an urgent reorder conflates true actionable shortages with intentional allocation policy on `Scarce_Icon` items, backroom capacity blocks, or delayed in-transit receipts.
* **Trapped Capital & Ageing Exposure:** Slow-moving, sleeping, aged, and end-of-life (`EOL`) inventory ties up working capital in `AED` and accrues weekly carrying cost while healthy boutiques wait on constrained LDC supply.
* **Abrupt Tourism & Footfall Shocks:** Regional demand disruptions—such as sharp tourism pullbacks or mall footfall contractions—impact tourist-dependent boutiques and product metiers differently from resilient local VIP demand.

## **Solution**

This project implements a deterministic, supply-feasible replenishment and risk control pipeline across four modular layers:

1. **YAML Policy Governance (`config/`):**
   * `stores.yaml`: Defines `DXB_LDC` hub parameters, boutique profiles, stockroom capacity limits, tourist vs. local VIP sales shares, and cross-border customs rules.
   * `replenishment_policy.yaml`: Configures lifecycle tier rules (`Core_Permanent`, `Temporal`, `Scarce_Icon`), dynamic `Min`/`Max` cover thresholds, presentation floors, donor buffers, and stock health age/velocity cutoffs.
   * `crisis_playbook.yaml`: Defines tourism and mall footfall shock scenarios, metier sensitivity groups, and replenishment multipliers for `Protect`, `Reduce`, `Redirect`, `Hold`, and `Exit Review` actions.
2. **Core Analytical Engines (`src/`):**
   * `data_generator.py` & `minmax_engine.py`: Generate GCC store-SKU simulation datasets and calibrate dynamic `Min`/`Max` levels and forward cover weeks.
   * `replenishment_engine.py`: Enforces boutique stockroom capacity and `DXB_LDC` distributable pools (after tier holdbacks), assigns standardized reason codes and stockout root causes, and quantifies **avoided stockout value (`AED`)**.
   * `transfer_optimizer.py`: Matches surplus donor boutiques against low-cover deficit receivers while respecting presentation floors, donor safety buffers, transfer eligibility, and cross-border customs rules.
   * `stock_health.py` & `crisis_playbook.py`: Classifies inventory into `Active / Healthy`, `Slow-Moving`, `Sleeping`, `Aged`, and `EOL` buckets with carrying cost and trapped capital metrics, and assigns crisis playbook actions under simulated demand shocks.
   * `kpis.py`: Computes 17 replenishment, availability, transfer, stock health, and crisis KPIs (`KPI_01` through `KPI_17`) across countries, boutiques, metiers, and playbook actions.
3. **Validation Notebooks (`notebooks/`):**
   * Numbered Jupyter workflows (`01` through `04`) validate simulation outputs, `Min`/`Max` calibration, replenishment and transfer optimization, stock health triage, and crisis playbook behavior while saving Parquet artifacts under `data/processed/`.
4. **Interactive Control Tower (`app/`):**
   * A modular Streamlit application (`app/streamlit_app.py` and `app/components/`) featuring sidebar filters, an executive KPI overview, a reason-coded exceptions and transfer queue with an inline planner status editor, stock health and `Min`/`Max` audit views, and a live crisis shock simulator.

## **Tech Stack**

* **Language & Data Processing:** `Python`, `Pandas`, `NumPy`, `PyYAML`, `Apache Parquet` (`.parquet`)
* **Visualization & Interactive Dashboard:** `Plotly Express`, `Streamlit`, `Jupyter Notebook`
* **Project Structure & Environment:** Windows 10 Pro, Command Prompt (`cmd`), modular `src/` and `app/` packages, `.env` / `.gitignore` repository hygiene

## **Recommendation**

* **Enforce Root-Cause & Tier Holdback Rules Before Reordering:** Use `stockout_root_cause` and `reason_code` classifications to separate true low-cover shortages from `Scarce_Icon` allocation caps, stockroom capacity blocks, and customs delays so `DXB_LDC` stock flows to high-urgency, space-available boutiques first.
* **Prioritize Intra-Network Transfers for Excess Cover:** Reallocate eligible surplus units above donor presentation and safety floors to low-cover boutiques before committing incremental `DXB_LDC` supply, accounting for customs clearance time on cross-border lanes (`Kuwait`, `Qatar`, `Bahrain`).
* **Actively Triage Aged & EOL Capital Under Shocks:** Run weekly crisis shock simulations (such as `-40%` tourism and `-30%` mall footfall scenarios) to execute `Reduce`, `Redirect`, `Hold`, and `Exit Review` actions on slow-moving and aged inventory while protecting resilient core demand.
