"""Hybrid Census-calibrated multi-location, multi-size retail demand generator (Module 2).

Data Provenance:
  - REAL PUBLIC DATA:
      * 52-week U.S. apparel seasonal demand curve computed directly from real
        U.S. Census Bureau Monthly Retail Trade Survey (NAICS 448 Clothing &
        Accessories Stores, 2022–2025 via FRED `MRTSSM448USN`, 94 monthly obs).
      * Macro retail inventory context from U.S. Census `MRTSIM448USS`.
  - SYNTHETIC AUGMENTATION (ONLY WHERE NO PUBLIC DATASET EXISTS):
      * Store-level demographic size curves (urban flagship vs. suburban mall vs.
        regional outlet) and right-censored POS stockout telemetry (`days_in_stock`),
        which retailers do not disclose publicly.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data.public_data_loader import load_census_retail_calibration
from src.schemas import AllocationRequestInput

SIZES = ["XS", "S", "M", "L", "XL", "XXL"]
NATIONAL_STATIC_CURVE = np.array([0.08, 0.18, 0.28, 0.24, 0.14, 0.08])

# Distinct store demographic size profiles across 8 stores per network
NETWORK_STORE_PROFILES: Dict[str, List[Dict]] = {
    "northeast_apparel": [
        {"store_id": "NE-BOS-01", "tier": "urban_flagship", "base_vol": 145, "ship_usd": 1.6, "cap": 200, "curve": [0.16, 0.28, 0.29, 0.15, 0.08, 0.04]},
        {"store_id": "NE-NYC-02", "tier": "urban_flagship", "base_vol": 175, "ship_usd": 1.4, "cap": 230, "curve": [0.18, 0.29, 0.28, 0.14, 0.07, 0.04]},
        {"store_id": "NE-PHL-03", "tier": "suburban_mall",  "base_vol": 120, "ship_usd": 1.8, "cap": 170, "curve": [0.06, 0.15, 0.26, 0.27, 0.16, 0.10]},
        {"store_id": "NE-EWR-04", "tier": "suburban_mall",  "base_vol": 130, "ship_usd": 1.5, "cap": 180, "curve": [0.05, 0.14, 0.25, 0.28, 0.18, 0.10]},
        {"store_id": "NE-HFD-05", "tier": "regional_outlet","base_vol": 110, "ship_usd": 2.1, "cap": 160, "curve": [0.04, 0.11, 0.21, 0.27, 0.22, 0.15]},
        {"store_id": "NE-PVD-06", "tier": "suburban_mall",  "base_vol": 95,  "ship_usd": 2.0, "cap": 140, "curve": [0.07, 0.16, 0.28, 0.25, 0.15, 0.09]},
        {"store_id": "NE-BUF-07", "tier": "regional_outlet","base_vol": 115, "ship_usd": 2.4, "cap": 165, "curve": [0.03, 0.10, 0.20, 0.28, 0.23, 0.16]},
        {"store_id": "NE-PIT-08", "tier": "regional_outlet","base_vol": 105, "ship_usd": 2.3, "cap": 155, "curve": [0.04, 0.11, 0.22, 0.27, 0.21, 0.15]},
    ],
    "sunbelt_athleisure": [
        {"store_id": "SB-AUS-01", "tier": "urban_flagship", "base_vol": 155, "ship_usd": 1.7, "cap": 210, "curve": [0.17, 0.29, 0.28, 0.15, 0.07, 0.04]},
        {"store_id": "SB-DAL-02", "tier": "suburban_mall",  "base_vol": 140, "ship_usd": 1.6, "cap": 190, "curve": [0.05, 0.14, 0.24, 0.28, 0.18, 0.11]},
        {"store_id": "SB-HOU-03", "tier": "suburban_mall",  "base_vol": 135, "ship_usd": 1.8, "cap": 185, "curve": [0.04, 0.12, 0.22, 0.28, 0.20, 0.14]},
        {"store_id": "SB-PHX-04", "tier": "regional_outlet","base_vol": 115, "ship_usd": 2.2, "cap": 160, "curve": [0.05, 0.13, 0.23, 0.27, 0.19, 0.13]},
        {"store_id": "SB-ATL-05", "tier": "urban_flagship", "base_vol": 150, "ship_usd": 1.9, "cap": 205, "curve": [0.13, 0.24, 0.29, 0.19, 0.10, 0.05]},
        {"store_id": "SB-MIA-06", "tier": "urban_flagship", "base_vol": 160, "ship_usd": 2.1, "cap": 215, "curve": [0.19, 0.30, 0.27, 0.14, 0.06, 0.04]},
        {"store_id": "SB-CLT-07", "tier": "suburban_mall",  "base_vol": 100, "ship_usd": 1.9, "cap": 145, "curve": [0.06, 0.15, 0.26, 0.26, 0.17, 0.10]},
        {"store_id": "SB-BNA-08", "tier": "regional_outlet","base_vol": 105, "ship_usd": 2.0, "cap": 150, "curve": [0.04, 0.12, 0.22, 0.27, 0.21, 0.14]},
    ],
}


def generate_network_sales_history(
    network_name: str = "northeast_apparel",
    n_weeks: int = 56,
    seed: int = 101,
) -> pd.DataFrame:
    """Generate 56 weeks of Census-calibrated store-size POS history with realistic stockout censoring."""
    rng = np.random.default_rng(seed if network_name == "northeast_apparel" else seed + 77)
    stores = NETWORK_STORE_PROFILES[network_name]
    census_weekly = load_census_retail_calibration().weekly_seasonal_index
    rows: List[Dict] = []

    for week in range(1, n_weeks + 1):
        # Real U.S. Census Bureau MRTS NAICS 448 empirical seasonality (52-week cycle)
        season_idx = census_weekly[(week - 1) % 52]
        promo_flag = 1 if (week % 8 == 0 or week in (47, 48, 51)) else 0
        promo_lift = 1.24 if promo_flag else 1.0

        for s_idx, st in enumerate(stores):
            for k_idx, sz in enumerate(SIZES):
                true_mean = st["base_vol"] * st["curve"][k_idx] * season_idx * promo_lift
                true_demand = max(1, int(rng.poisson(max(1.0, true_mean))))

                # Simulate legacy static-curve replenishment -> causes stockouts on locally popular sizes
                legacy_on_hand = max(
                    2,
                    int(round(st["base_vol"] * NATIONAL_STATIC_CURVE[k_idx] * season_idx * 1.05)),
                )
                observed_sales = min(true_demand, legacy_on_hand)
                stocked_out = 1 if observed_sales >= legacy_on_hand else 0
                if stocked_out:
                    # Realistic POS days-in-stock telemetry (out of 7 days) before hitting zero inventory
                    raw_days = 7.0 * (legacy_on_hand / max(float(true_demand), 1.0))
                    noisy_days = raw_days * float(rng.normal(1.0, 0.08))
                    days_in_stock = round(float(np.clip(noisy_days, 1.0, 6.8)), 2)
                else:
                    days_in_stock = 7.0

                rows.append(
                    {
                        "network_name": network_name,
                        "week": week,
                        "store_id": st["store_id"],
                        "store_tier": st["tier"],
                        "store_idx": s_idx,
                        "size": sz,
                        "size_idx": k_idx,
                        "season_sin": round(math.sin(2.0 * math.pi * week / 52.0), 4),
                        "season_cos": round(math.cos(2.0 * math.pi * week / 52.0), 4),
                        "census_seasonal_idx": round(float(season_idx), 4),
                        "promo_flag": promo_flag,
                        "on_hand_start": legacy_on_hand,
                        "observed_sales": observed_sales,
                        "days_in_stock": days_in_stock,
                        "stocked_out": stocked_out,
                        "true_unconstrained_demand": true_demand,
                    }
                )

    return pd.DataFrame(rows)


def generate_20_disruption_scenarios(seed: int = 2027) -> List[Tuple[AllocationRequestInput, str]]:
    """Build 20 representative disruption/exception allocation scenarios across both networks."""
    rng = np.random.default_rng(seed)
    scenarios: List[Tuple[AllocationRequestInput, str]] = []
    networks = ["northeast_apparel", "sunbelt_athleisure"]

    for i in range(20):
        net = networks[i % 2]
        stores = NETWORK_STORE_PROFILES[net]
        supply_factor = round(float(rng.choice([0.65, 0.75, 0.85, 0.95, 1.05])), 2)
        total_base = sum(st["base_vol"] for st in stores)

        # Warehouse supply by size skewed slightly by disruption type
        wh_supply = {}
        for k_idx, sz in enumerate(SIZES):
            base_sz = int(round(total_base * NATIONAL_STATIC_CURVE[k_idx] * supply_factor))
            # Introduce size-specific shortage on half the scenarios
            if i % 3 == 0 and sz in ("M", "L"):
                base_sz = int(round(base_sz * 0.82))
            wh_supply[sz] = max(len(stores) * 2 + 4, base_sz)

        store_cap = {st["store_id"]: st["cap"] for st in stores}
        ship_costs = {st["store_id"]: st["ship_usd"] for st in stores}

        req = AllocationRequestInput(
            scenario_id=f"DISRUPT-{i + 1:02d}",
            network_name=net,
            sku_category="fleece_hoodie" if net == "northeast_apparel" else "active_legging",
            warehouse_supply_by_size=wh_supply,
            store_capacity_by_store=store_cap,
            min_presentation_per_store_size=2,
            unit_retail_price_usd=68.0 if net == "northeast_apparel" else 58.0,
            unit_cost_usd=21.0 if net == "northeast_apparel" else 16.0,
            unit_holding_markdown_cost_usd=10.0,
            shipping_cost_by_store_usd=ship_costs,
            disruption_supply_factor=supply_factor,
        )
        label = "severe_port_shortage" if supply_factor <= 0.75 else ("tight_supply" if supply_factor < 1.0 else "normal_rebalance")
        scenarios.append((req, label))

    return scenarios
