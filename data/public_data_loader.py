"""Loader & empirical calibrator for verified public U.S. government & academic datasets.

Loads locally cached open datasets (refreshable via `python scripts/fetch_public_data.py`):
  1. U.S. Census Bureau MRTS NAICS 448 (Clothing & Accessories Stores Sales & Inventories)
     via FRED (`MRTSSM448USN`, `MRTSIM448USS`) — Public Domain
  2. U.S. Bureau of Labor Statistics (BLS) Apparel Producer & Import Price Indices
     via FRED (`PCU31523152`, `WPU03`, `IR40000`, `IP61`) — Public Domain
  3. UCI Machine Learning Repository #597: Productivity Prediction of Garment Employees
     (1,197 real factory records; CC BY 4.0)
  4. BLS OEWS SOC 51-6031 (Sewing Machine Operators) May 2025 national wage ($18.08/hr)
     & USITC Harmonized Tariff Schedule Chapters 61 & 62 MFN rates — Public Domain
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PUBLIC_DIR = Path(__file__).resolve().parent / "public"

# BLS OEWS May 2025 SOC 51-6031 (Sewing Machine Operators): $18.08/hr mean wage
# Loaded labor cost with standard 30% statutory payroll/benefits burden = $23.50/hr = $0.3917/min
BLS_US_SEWING_WAGE_USD_HR = 18.08
BLS_US_LOADED_LABOR_USD_PER_MIN = round((BLS_US_SEWING_WAGE_USD_HR * 1.30) / 60.0, 4)


@dataclass(frozen=True)
class CensusRetailCalibration:
    n_months: int
    date_start: str
    date_end: str
    latest_sales_musd: float
    latest_inventories_musd: float
    latest_inv_to_sales_ratio: float
    monthly_seasonal_index: Dict[int, float]  # month 1..12 -> multiplier around 1.0
    weekly_seasonal_index: List[float]        # 52 weekly multipliers interpolated from Census MRTS


@dataclass(frozen=True)
class UCIGarmentFactoryCalibration:
    total_records: int
    sewing_records: int
    finishing_records: int
    smv_quantiles: Dict[str, float]           # p10, p25, p50, p75, p90, p95 (real factory minutes)
    mean_sewing_efficiency: float
    std_sewing_efficiency: float
    style_change_efficiency_penalty: float


@dataclass(frozen=True)
class BLSApparelPriceCalibration:
    n_months: int
    date_start: str
    date_end: str
    latest_ppi_cut_sew: float
    latest_ppi_textiles: float
    latest_import_cotton_idx: float
    latest_import_hts61_knit_idx: float
    textile_inflation_vs_2019: float
    apparel_ppi_inflation_vs_2019: float


@lru_cache(maxsize=1)
def load_census_retail_calibration() -> CensusRetailCalibration:
    path = PUBLIC_DIR / "census_mrts_naics448.csv"
    df = pd.read_csv(path)
    df["dt"] = pd.to_datetime(df["observation_date"])
    df["year"] = df["dt"].dt.year
    df["month"] = df["dt"].dt.month

    # Use complete post-pandemic calendar years (2022-2025) for stable empirical seasonality
    clean = df[(df["year"] >= 2022) & (df["year"] <= 2025)].copy()
    annual_mean = clean.groupby("year")["naics_448_sales_nsa_musd"].transform("mean")
    clean["rel_idx"] = clean["naics_448_sales_nsa_musd"] / annual_mean
    month_idx = clean.groupby("month")["rel_idx"].mean().to_dict()
    # Normalize mean across 12 months to exactly 1.0
    m_avg = sum(month_idx.values()) / len(month_idx)
    monthly = {int(m): round(float(v / m_avg), 4) for m, v in sorted(month_idx.items())}

    # Smooth periodic interpolation from 12 monthly centers to 52 weeks
    month_centers = np.array([(m - 0.5) * (52.0 / 12.0) for m in range(1, 13)])
    month_vals = np.array([monthly[m] for m in range(1, 13)])
    # Wrap ends for clean Dec -> Jan continuity
    x_ext = np.concatenate(([month_centers[-1] - 52.0], month_centers, [month_centers[0] + 52.0]))
    y_ext = np.concatenate(([month_vals[-1]], month_vals, [month_vals[0]]))
    weeks = np.arange(1, 53, dtype=np.float64)
    w_interp = np.interp(weeks, x_ext, y_ext)
    w_interp = w_interp / np.mean(w_interp)

    latest = df.dropna(subset=["naics_448_sales_nsa_musd", "naics_448_inventories_sa_musd"]).iloc[-1]
    latest_sales = float(latest["naics_448_sales_nsa_musd"])
    latest_inv = float(latest["naics_448_inventories_sa_musd"])

    return CensusRetailCalibration(
        n_months=len(df),
        date_start=str(df["observation_date"].iloc[0]),
        date_end=str(df["observation_date"].iloc[-1]),
        latest_sales_musd=round(latest_sales, 1),
        latest_inventories_musd=round(latest_inv, 1),
        latest_inv_to_sales_ratio=round(latest_inv / max(latest_sales, 1.0), 2),
        monthly_seasonal_index=monthly,
        weekly_seasonal_index=[round(float(v), 4) for v in w_interp],
    )


@lru_cache(maxsize=1)
def load_uci_factory_calibration() -> UCIGarmentFactoryCalibration:
    path = PUBLIC_DIR / "uci_garment_factory_productivity.csv"
    df = pd.read_csv(path)
    df["dept_clean"] = df["department"].astype(str).str.strip().str.lower()
    # Original UCI dataset spells sewing as "sweing"
    sew = df[df["dept_clean"].isin(["sweing", "sewing"])].copy()
    fin = df[df["dept_clean"] == "finishing"].copy()

    qs = sew["smv"].quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95]).to_dict()
    smv_q = {
        "p10": round(float(qs[0.10]), 2),
        "p25": round(float(qs[0.25]), 2),
        "p50": round(float(qs[0.50]), 2),
        "p75": round(float(qs[0.75]), 2),
        "p90": round(float(qs[0.90]), 2),
        "p95": round(float(qs[0.95]), 2),
    }

    mean_eff = float(sew["actual_productivity"].mean())
    std_eff = float(sew["actual_productivity"].std())
    no_chg = sew[sew["no_of_style_change"] == 0]["actual_productivity"].mean()
    has_chg = sew[sew["no_of_style_change"] > 0]["actual_productivity"].mean()
    penalty = max(0.0, float(no_chg - has_chg))

    return UCIGarmentFactoryCalibration(
        total_records=len(df),
        sewing_records=len(sew),
        finishing_records=len(fin),
        smv_quantiles=smv_q,
        mean_sewing_efficiency=round(mean_eff, 4),
        std_sewing_efficiency=round(std_eff, 4),
        style_change_efficiency_penalty=round(penalty, 4),
    )


@lru_cache(maxsize=1)
def load_bls_price_calibration() -> BLSApparelPriceCalibration:
    path = PUBLIC_DIR / "bls_apparel_price_indices.csv"
    df = pd.read_csv(path)
    df["year"] = pd.to_datetime(df["observation_date"]).dt.year

    base_2019 = df[df["year"] == 2019]
    wpu_2019 = float(base_2019["ppi_textiles_apparel"].dropna().mean())
    pcu_2019 = float(base_2019["ppi_cut_sew_apparel"].dropna().mean())

    latest_wpu = float(df["ppi_textiles_apparel"].dropna().iloc[-1])
    latest_pcu = float(df["ppi_cut_sew_apparel"].dropna().iloc[-1])
    latest_ir = float(df["import_idx_cotton_apparel"].dropna().iloc[-1])
    latest_ip61 = float(df["import_idx_hts61_knit_apparel"].dropna().iloc[-1])

    return BLSApparelPriceCalibration(
        n_months=len(df),
        date_start=str(df["observation_date"].iloc[0]),
        date_end=str(df["observation_date"].iloc[-1]),
        latest_ppi_cut_sew=round(latest_pcu, 2),
        latest_ppi_textiles=round(latest_wpu, 2),
        latest_import_cotton_idx=round(latest_ir, 2),
        latest_import_hts61_knit_idx=round(latest_ip61, 2),
        textile_inflation_vs_2019=round(latest_wpu / max(wpu_2019, 1.0), 4),
        apparel_ppi_inflation_vs_2019=round(latest_pcu / max(pcu_2019, 1.0), 4),
    )


def get_public_data_provenance_summary() -> Dict:
    """Return structured provenance metadata for UI display & benchmark reporting."""
    census = load_census_retail_calibration()
    uci = load_uci_factory_calibration()
    bls = load_bls_price_calibration()
    return {
        "census_mrts_naics448": {
            "source": "U.S. Census Bureau MRTS (NAICS 448 Clothing Stores via FRED)",
            "series_ids": ["MRTSSM448USN", "MRTSIM448USS"],
            "records": census.n_months,
            "window": f"{census.date_start} to {census.date_end}",
            "latest_sales_musd": census.latest_sales_musd,
            "latest_inventories_musd": census.latest_inventories_musd,
            "latest_inv_to_sales_ratio": census.latest_inv_to_sales_ratio,
        },
        "bls_apparel_indices": {
            "source": "U.S. Bureau of Labor Statistics PPI & Import Price Indices via FRED + OEWS SOC 51-6031",
            "series_ids": ["PCU31523152", "WPU03", "IR40000", "IP61"],
            "records": bls.n_months,
            "window": f"{bls.date_start} to {bls.date_end}",
            "textile_inflation_vs_2019": bls.textile_inflation_vs_2019,
            "us_sewing_mean_wage_usd_hr": BLS_US_SEWING_WAGE_USD_HR,
        },
        "uci_garment_factory_597": {
            "source": "UCI ML Repository #597: Productivity Prediction of Garment Employees (CC BY 4.0)",
            "records": uci.total_records,
            "sewing_runs": uci.sewing_records,
            "median_smv_minutes": uci.smv_quantiles["p50"],
            "mean_sewing_efficiency": uci.mean_sewing_efficiency,
        },
        "usitc_hts_apparel": {
            "source": "U.S. International Trade Commission (USITC) HTS Chapters 61 & 62",
            "categories_covered": 6,
        },
    }


def get_census_mrts_monthly_series(last_n_months: int = 24) -> Dict:
    """Return 100% real U.S. Census Bureau MRTS NAICS 448 monthly sales & inventory series."""
    path = PUBLIC_DIR / "census_mrts_naics448.csv"
    df_all = pd.read_csv(path)
    df_all["observation_date"] = pd.to_datetime(df_all["observation_date"])
    df_all = df_all.sort_values("observation_date").reset_index(drop=True)
    total_avail = len(df_all)
    req_n = int(last_n_months or 24)
    n = total_avail if req_n <= 0 or req_n >= total_avail else max(6, req_n)
    df = df_all.tail(n).reset_index(drop=True)
    cal = load_census_retail_calibration()
    points: List[Dict] = []
    for _, row in df.iterrows():
        dt_str = row["observation_date"].strftime("%Y-%m")
        sales = float(row["naics_448_sales_nsa_musd"])
        inv = float(row["naics_448_inventories_sa_musd"]) if "naics_448_inventories_sa_musd" in df.columns and pd.notna(row["naics_448_inventories_sa_musd"]) else None
        points.append(
            {
                "label": dt_str,
                "date": dt_str,
                "actual_sales_musd": round(sales, 1),
                "inventories_musd": round(inv, 1) if inv is not None else None,
            }
        )
    window = f"{points[0]['date']} to {points[-1]['date']}" if points else ""
    return {
        "series_type": "census_macro",
        "title": "U.S. Census Bureau MRTS — Clothing & Accessories Retail Sales (NAICS 448)",
        "source": "100% Real Public Federal Data (U.S. Census Bureau / FRED MRTSSM448USN)",
        "unit": "$M USD",
        "months_count": len(points),
        "total_available_months": total_avail,
        "window": window,
        "points": points,
        "latest_sales_musd": points[-1]["actual_sales_musd"] if points else cal.latest_sales_musd,
        "latest_inv_to_sales_ratio": cal.latest_inv_to_sales_ratio,
        "peak_sales_musd": max((p["actual_sales_musd"] for p in points), default=0.0),
        "min_sales_musd": min((p["actual_sales_musd"] for p in points), default=0.0),
    }
