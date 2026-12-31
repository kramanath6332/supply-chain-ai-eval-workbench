"""ANSI-SQL Data Vault 2.0 Repository (Hubs, Links, Insert-Only Satellites, Ref & Marts).

Implements an auditable, point-in-time-ready Data Vault 2.0 domain data plane
backed locally by SQLite (drop-in portable to PostgreSQL, BigQuery, or Snowflake):
  - 5 Hubs: `hub_garment_style`, `hub_sourcing_region`, `hub_retail_network`, `hub_store`, `hub_hts_code`
  - 4 Links: `lnk_style_region_estimate`, `lnk_network_store`, `lnk_store_pos_week`, `lnk_network_allocation`
  - 7 Insert-Only Satellites (SHA-256 `hash_diff` change detection; zero destructive UPDATEs)
  - 1 Reference Table: `ref_macro_series` (U.S. Census MRTS, BLS PPI/OEWS, UCI #597)
  - 5 Information Mart Views (`mart_current_*` over latest Satellite `load_dts`)
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from data.public_data_loader import get_public_data_provenance_summary
from data.synthetic_retail_network import NETWORK_STORE_PROFILES
from src.costing_engine import USITC_HTS_RATES

ROOT = Path(__file__).resolve().parent.parent

HUB_TABLES = (
    "hub_garment_style",
    "hub_sourcing_region",
    "hub_retail_network",
    "hub_store",
    "hub_hts_code",
)
LINK_TABLES = (
    "lnk_style_region_estimate",
    "lnk_network_store",
    "lnk_store_pos_week",
    "lnk_network_allocation",
)
SAT_TABLES = (
    "sat_garment_spec",
    "sat_region_economics",
    "sat_hts_tariff_rate",
    "sat_cost_estimate_metrics",
    "sat_store_profile",
    "sat_pos_size_sales",
    "sat_allocation_metrics",
)
REF_TABLES = ("ref_macro_series",)
MART_VIEWS = (
    "mart_current_garment_specs",
    "mart_current_hts_tariffs",
    "mart_current_cost_estimates",
    "mart_current_store_profiles",
    "mart_current_allocation_plans",
)

_REGION_ECONOMICS_SEED: List[Dict[str, Any]] = [
    {
        "region_code": "tier1_asia",
        "display_name": "Asia (Tier 1)",
        "wage_index": 0.42,
        "freight_usd_unit": 2.45,
        "duty_multiplier": 1.0,
        "lead_time_days": 52,
        "trade_agreement": "MFN (HTS Ch. 61/62)",
    },
    {
        "region_code": "tier2_asia",
        "display_name": "South / SE Asia",
        "wage_index": 0.28,
        "freight_usd_unit": 2.75,
        "duty_multiplier": 1.0,
        "lead_time_days": 62,
        "trade_agreement": "MFN (HTS Ch. 61/62)",
    },
    {
        "region_code": "near_shore_latam",
        "display_name": "Latin America",
        "wage_index": 0.56,
        "freight_usd_unit": 1.48,
        "duty_multiplier": 0.55,
        "lead_time_days": 24,
        "trade_agreement": "CAFTA-DR / USMCA Preferential",
    },
    {
        "region_code": "domestic_us",
        "display_name": "Made in USA",
        "wage_index": 1.0,
        "freight_usd_unit": 1.03,
        "duty_multiplier": 0.0,
        "lead_time_days": 14,
        "trade_agreement": "Domestic U.S. (0% Duty)",
    },
]


def _utc_dts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def dv_hash_key(*business_keys: Any) -> str:
    """Deterministic SHA-256 hash key per Data Vault 2.0 specification."""
    canonical = "||".join(str(k).strip().upper() for k in business_keys)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dv_hash_diff(attrs: Dict[str, Any]) -> str:
    """Deterministic SHA-256 hash diff over canonical sorted descriptive attributes."""
    payload = json.dumps(attrs, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DataVaultRepository:
    def __init__(self, conn: sqlite3.Connection, lock: threading.Lock) -> None:
        self._conn = conn
        self._lock = lock
        self._init_dv_schema()

    def _init_dv_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                -- ======================= 5 HUBS =======================
                CREATE TABLE IF NOT EXISTS hub_garment_style (
                    hk_style TEXT PRIMARY KEY,
                    style_id TEXT NOT NULL UNIQUE,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hub_sourcing_region (
                    hk_region TEXT PRIMARY KEY,
                    region_code TEXT NOT NULL UNIQUE,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hub_retail_network (
                    hk_network TEXT PRIMARY KEY,
                    network_id TEXT NOT NULL UNIQUE,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hub_store (
                    hk_store TEXT PRIMARY KEY,
                    store_id TEXT NOT NULL UNIQUE,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hub_hts_code (
                    hk_hts TEXT PRIMARY KEY,
                    hts_code TEXT NOT NULL UNIQUE,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL
                );

                -- ======================= 4 LINKS =======================
                CREATE TABLE IF NOT EXISTS lnk_style_region_estimate (
                    hk_estimate TEXT PRIMARY KEY,
                    hk_style TEXT NOT NULL,
                    hk_region TEXT NOT NULL,
                    hk_hts TEXT NOT NULL,
                    estimate_bk TEXT NOT NULL UNIQUE,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    FOREIGN KEY (hk_style) REFERENCES hub_garment_style(hk_style),
                    FOREIGN KEY (hk_region) REFERENCES hub_sourcing_region(hk_region),
                    FOREIGN KEY (hk_hts) REFERENCES hub_hts_code(hk_hts)
                );
                CREATE TABLE IF NOT EXISTS lnk_network_store (
                    hk_net_store TEXT PRIMARY KEY,
                    hk_network TEXT NOT NULL,
                    hk_store TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    FOREIGN KEY (hk_network) REFERENCES hub_retail_network(hk_network),
                    FOREIGN KEY (hk_store) REFERENCES hub_store(hk_store)
                );
                CREATE TABLE IF NOT EXISTS lnk_store_pos_week (
                    hk_pos_event TEXT PRIMARY KEY,
                    hk_store TEXT NOT NULL,
                    week_num INTEGER NOT NULL,
                    size TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    FOREIGN KEY (hk_store) REFERENCES hub_store(hk_store)
                );
                CREATE TABLE IF NOT EXISTS lnk_network_allocation (
                    hk_alloc_plan TEXT PRIMARY KEY,
                    hk_network TEXT NOT NULL,
                    plan_bk TEXT NOT NULL UNIQUE,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    FOREIGN KEY (hk_network) REFERENCES hub_retail_network(hk_network)
                );

                -- ============== 7 INSERT-ONLY SATELLITES ==============
                CREATE TABLE IF NOT EXISTS sat_garment_spec (
                    hk_style TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    hash_diff TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    garment_category TEXT,
                    fabric_type TEXT,
                    fabric_gsm REAL,
                    seam_complexity_score REAL,
                    trim_count INTEGER,
                    size_grade_span TEXT,
                    has_lining INTEGER,
                    sustainability_cert INTEGER,
                    season_tag TEXT,
                    PRIMARY KEY (hk_style, load_dts),
                    FOREIGN KEY (hk_style) REFERENCES hub_garment_style(hk_style)
                );
                CREATE TABLE IF NOT EXISTS sat_region_economics (
                    hk_region TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    hash_diff TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    display_name TEXT,
                    wage_index REAL,
                    freight_usd_unit REAL,
                    duty_multiplier REAL,
                    lead_time_days INTEGER,
                    trade_agreement TEXT,
                    PRIMARY KEY (hk_region, load_dts),
                    FOREIGN KEY (hk_region) REFERENCES hub_sourcing_region(hk_region)
                );
                CREATE TABLE IF NOT EXISTS sat_hts_tariff_rate (
                    hk_hts TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    hash_diff TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    garment_category TEXT,
                    description TEXT,
                    base_mfn_rate_pct REAL,
                    preferential_note TEXT,
                    PRIMARY KEY (hk_hts, load_dts),
                    FOREIGN KEY (hk_hts) REFERENCES hub_hts_code(hk_hts)
                );
                CREATE TABLE IF NOT EXISTS sat_cost_estimate_metrics (
                    hk_estimate TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    hash_diff TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    order_volume_units INTEGER,
                    tariff_shock_pct REAL,
                    point_estimate_usd REAL,
                    p10_usd REAL,
                    p90_usd REAL,
                    material_usd REAL,
                    labor_usd REAL,
                    trim_usd REAL,
                    freight_usd REAL,
                    tariff_usd REAL,
                    domestic_us_usd REAL,
                    created_by TEXT,
                    PRIMARY KEY (hk_estimate, load_dts),
                    FOREIGN KEY (hk_estimate) REFERENCES lnk_style_region_estimate(hk_estimate)
                );
                CREATE TABLE IF NOT EXISTS sat_store_profile (
                    hk_store TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    hash_diff TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    store_tier TEXT,
                    fixture_capacity INTEGER,
                    shipping_cost_usd REAL,
                    base_weekly_vol INTEGER,
                    PRIMARY KEY (hk_store, load_dts),
                    FOREIGN KEY (hk_store) REFERENCES hub_store(hk_store)
                );
                CREATE TABLE IF NOT EXISTS sat_pos_size_sales (
                    hk_pos_event TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    hash_diff TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    observed_units_sold REAL,
                    on_hand_start REAL,
                    days_in_stock REAL,
                    stocked_out INTEGER,
                    PRIMARY KEY (hk_pos_event, load_dts),
                    FOREIGN KEY (hk_pos_event) REFERENCES lnk_store_pos_week(hk_pos_event)
                );
                CREATE TABLE IF NOT EXISTS sat_allocation_metrics (
                    hk_alloc_plan TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    hash_diff TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    supply_factor REAL,
                    optimized_margin_usd REAL,
                    baseline_margin_usd REAL,
                    stockout_rate_pct REAL,
                    excess_units INTEGER,
                    allocations_json TEXT,
                    created_by TEXT,
                    PRIMARY KEY (hk_alloc_plan, load_dts),
                    FOREIGN KEY (hk_alloc_plan) REFERENCES lnk_network_allocation(hk_alloc_plan)
                );

                -- ================== REFERENCE TABLE ===================
                CREATE TABLE IF NOT EXISTS ref_macro_series (
                    series_id TEXT NOT NULL,
                    obs_date TEXT NOT NULL,
                    agency TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    value TEXT NOT NULL,
                    load_dts TEXT NOT NULL,
                    record_source TEXT NOT NULL,
                    PRIMARY KEY (series_id, obs_date)
                );

                -- ============ 5 INFORMATION MART SQL VIEWS ============
                CREATE VIEW IF NOT EXISTS mart_current_garment_specs AS
                SELECT
                    h.style_id,
                    s.garment_category,
                    s.fabric_type,
                    s.fabric_gsm,
                    s.seam_complexity_score,
                    s.trim_count,
                    s.size_grade_span,
                    s.has_lining,
                    s.sustainability_cert,
                    s.season_tag,
                    s.hash_diff,
                    s.load_dts,
                    s.record_source
                FROM hub_garment_style h
                JOIN sat_garment_spec s ON s.hk_style = h.hk_style
                WHERE s.load_dts = (
                    SELECT MAX(s2.load_dts) FROM sat_garment_spec s2 WHERE s2.hk_style = h.hk_style
                );

                CREATE VIEW IF NOT EXISTS mart_current_hts_tariffs AS
                SELECT
                    h.hts_code,
                    s.garment_category,
                    s.description,
                    s.base_mfn_rate_pct,
                    s.preferential_note,
                    s.load_dts,
                    s.record_source
                FROM hub_hts_code h
                JOIN sat_hts_tariff_rate s ON s.hk_hts = h.hk_hts
                WHERE s.load_dts = (
                    SELECT MAX(s2.load_dts) FROM sat_hts_tariff_rate s2 WHERE s2.hk_hts = h.hk_hts
                );

                CREATE VIEW IF NOT EXISTS mart_current_cost_estimates AS
                SELECT
                    l.estimate_bk,
                    hs.style_id,
                    hr.region_code,
                    hh.hts_code,
                    s.order_volume_units,
                    s.tariff_shock_pct,
                    s.point_estimate_usd,
                    s.p10_usd,
                    s.p90_usd,
                    s.material_usd,
                    s.labor_usd,
                    s.trim_usd,
                    s.freight_usd,
                    s.tariff_usd,
                    s.domestic_us_usd,
                    s.created_by,
                    s.load_dts,
                    s.record_source
                FROM lnk_style_region_estimate l
                JOIN hub_garment_style hs ON hs.hk_style = l.hk_style
                JOIN hub_sourcing_region hr ON hr.hk_region = l.hk_region
                JOIN hub_hts_code hh ON hh.hk_hts = l.hk_hts
                JOIN sat_cost_estimate_metrics s ON s.hk_estimate = l.hk_estimate
                WHERE s.load_dts = (
                    SELECT MAX(s2.load_dts) FROM sat_cost_estimate_metrics s2 WHERE s2.hk_estimate = l.hk_estimate
                )
                ORDER BY s.load_dts DESC;

                CREATE VIEW IF NOT EXISTS mart_current_store_profiles AS
                SELECT
                    hn.network_id,
                    hst.store_id,
                    s.store_tier,
                    s.fixture_capacity,
                    s.shipping_cost_usd,
                    s.base_weekly_vol,
                    s.load_dts,
                    s.record_source
                FROM lnk_network_store lns
                JOIN hub_retail_network hn ON hn.hk_network = lns.hk_network
                JOIN hub_store hst ON hst.hk_store = lns.hk_store
                JOIN sat_store_profile s ON s.hk_store = hst.hk_store
                WHERE s.load_dts = (
                    SELECT MAX(s2.load_dts) FROM sat_store_profile s2 WHERE s2.hk_store = hst.hk_store
                );

                CREATE VIEW IF NOT EXISTS mart_current_allocation_plans AS
                SELECT
                    la.plan_bk,
                    hn.network_id,
                    s.supply_factor,
                    s.optimized_margin_usd,
                    s.baseline_margin_usd,
                    s.stockout_rate_pct,
                    s.excess_units,
                    s.created_by,
                    s.load_dts,
                    s.record_source
                FROM lnk_network_allocation la
                JOIN hub_retail_network hn ON hn.hk_network = la.hk_network
                JOIN sat_allocation_metrics s ON s.hk_alloc_plan = la.hk_alloc_plan
                WHERE s.load_dts = (
                    SELECT MAX(s2.load_dts) FROM sat_allocation_metrics s2 WHERE s2.hk_alloc_plan = la.hk_alloc_plan
                )
                ORDER BY s.load_dts DESC;
                """
            )
            self._conn.commit()

    def _insert_satellite_if_changed(
        self,
        table: str,
        hk_col: str,
        hk_val: str,
        attrs: Dict[str, Any],
        record_source: str,
        load_dts: Optional[str] = None,
    ) -> bool:
        """Insert-only DV2.0 Satellite load: appends ONLY when `hash_diff` changed."""
        hdiff = dv_hash_diff(attrs)
        dts = load_dts or _utc_dts()
        with self._lock:
            row = self._conn.execute(
                f"SELECT hash_diff FROM {table} WHERE {hk_col} = ? ORDER BY load_dts DESC LIMIT 1",
                (hk_val,),
            ).fetchone()
            if row is not None and row[0] == hdiff:
                return False
            cols = [hk_col, "load_dts", "hash_diff", "record_source"] + list(attrs.keys())
            vals = [hk_val, dts, hdiff, record_source] + list(attrs.values())
            placeholders = ", ".join(["?"] * len(cols))
            self._conn.execute(
                f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})",
                vals,
            )
            self._conn.commit()
        return True

    def _ensure_hub(self, table: str, hk_col: str, bk_col: str, bk_val: str, record_source: str) -> str:
        hk = dv_hash_key(bk_val)
        with self._lock:
            self._conn.execute(
                f"INSERT OR IGNORE INTO {table} ({hk_col}, {bk_col}, load_dts, record_source) VALUES (?, ?, ?, ?)",
                (hk, bk_val, _utc_dts(), record_source),
            )
            self._conn.commit()
        return hk

    def upsert_garment_style(
        self,
        style_id: str,
        spec: Dict[str, Any],
        record_source: str = "workbench_api",
    ) -> str:
        hk_style = self._ensure_hub("hub_garment_style", "hk_style", "style_id", style_id, record_source)
        attrs = {
            "garment_category": spec.get("garment_category"),
            "fabric_type": spec.get("fabric_type"),
            "fabric_gsm": float(spec["fabric_gsm"]) if spec.get("fabric_gsm") is not None else None,
            "seam_complexity_score": float(spec["seam_complexity_score"]) if spec.get("seam_complexity_score") is not None else None,
            "trim_count": int(spec["trim_count"]) if spec.get("trim_count") is not None else None,
            "size_grade_span": spec.get("size_grade_span"),
            "has_lining": int(bool(spec.get("has_lining", False))),
            "sustainability_cert": int(bool(spec.get("sustainability_cert", False))),
            "season_tag": spec.get("season_tag") or "CORE",
        }
        self._insert_satellite_if_changed("sat_garment_spec", "hk_style", hk_style, attrs, record_source)
        return hk_style

    def record_cost_estimate(
        self,
        style_id: str,
        region_code: str,
        hts_code: str,
        spec: Dict[str, Any],
        payload: Dict[str, Any],
        created_by: str,
        record_source: str = "api_v1_costing",
        estimate_bk: Optional[str] = None,
    ) -> str:
        hk_style = self.upsert_garment_style(style_id, spec, record_source=record_source)
        hk_region = self._ensure_hub("hub_sourcing_region", "hk_region", "region_code", region_code or "unknown", record_source)
        hk_hts = self._ensure_hub("hub_hts_code", "hk_hts", "hts_code", hts_code or "6110.30.30", record_source)
        ebk = estimate_bk or f"EST-{style_id}-{region_code}-{uuid.uuid4().hex[:8]}"
        hk_est = dv_hash_key(ebk)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO lnk_style_region_estimate(
                    hk_estimate, hk_style, hk_region, hk_hts, estimate_bk, load_dts, record_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (hk_est, hk_style, hk_region, hk_hts, ebk, _utc_dts(), record_source),
            )
            self._conn.commit()
        bd = payload.get("breakdown") or {}
        attrs = {
            "order_volume_units": int(spec.get("order_volume_units") or 0),
            "tariff_shock_pct": float(spec.get("tariff_shock_pct") or 0.0),
            "point_estimate_usd": float(payload.get("point_estimate_usd") or 0.0),
            "p10_usd": float(payload.get("lower_bound_p10_usd") or 0.0),
            "p90_usd": float(payload.get("upper_bound_p90_usd") or 0.0),
            "material_usd": float(bd.get("material_usd") or 0.0),
            "labor_usd": float(bd.get("cmt_labor_usd") or 0.0),
            "trim_usd": float(bd.get("trim_hardware_usd") or 0.0),
            "freight_usd": float(bd.get("freight_usd") or 0.0),
            "tariff_usd": float(bd.get("hts_tariff_usd") or 0.0),
            "domestic_us_usd": float(payload.get("domestic_us_comparison_usd") or 0.0),
            "created_by": created_by,
        }
        self._insert_satellite_if_changed("sat_cost_estimate_metrics", "hk_estimate", hk_est, attrs, record_source)
        return ebk

    def record_allocation_plan(
        self,
        network_id: str,
        supply_factor: float,
        payload: Dict[str, Any],
        created_by: str,
        record_source: str = "api_v1_allocation",
        plan_bk: Optional[str] = None,
    ) -> str:
        hk_net = self._ensure_hub("hub_retail_network", "hk_network", "network_id", network_id, record_source)
        pbk = plan_bk or f"ALLOC-{network_id}-{uuid.uuid4().hex[:8]}"
        hk_plan = dv_hash_key(pbk)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO lnk_network_allocation(
                    hk_alloc_plan, hk_network, plan_bk, load_dts, record_source
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (hk_plan, hk_net, pbk, _utc_dts(), record_source),
            )
            self._conn.commit()
        attrs = {
            "supply_factor": float(supply_factor),
            "optimized_margin_usd": float(payload.get("optimized_net_margin_usd") or 0.0),
            "baseline_margin_usd": float(payload.get("baseline_net_margin_usd") or 0.0),
            "stockout_rate_pct": float(payload.get("optimized_stockout_rate_pct") or 0.0),
            "excess_units": int(payload.get("optimized_excess_units") or 0),
            "allocations_json": json.dumps(payload.get("allocations") or []),
            "created_by": created_by,
        }
        self._insert_satellite_if_changed("sat_allocation_metrics", "hk_alloc_plan", hk_plan, attrs, record_source)
        return pbk

    def seed_reference_and_sample_vault(self) -> None:
        """Idempotently seed DV2.0 Hubs, Links, Satellites & Ref table from public sources."""
        # 1. Sourcing regions
        for reg in _REGION_ECONOMICS_SEED:
            hk_reg = self._ensure_hub("hub_sourcing_region", "hk_region", "region_code", reg["region_code"], "seed_public_baselines")
            attrs = {k: v for k, v in reg.items() if k != "region_code"}
            self._insert_satellite_if_changed("sat_region_economics", "hk_region", hk_reg, attrs, "seed_public_baselines")

        # 2. USITC HTS Ch. 61/62 schedules
        for cat, (hts_code, base_pct) in USITC_HTS_RATES.items():
            hk_hts = self._ensure_hub("hub_hts_code", "hk_hts", "hts_code", hts_code, "usitc_hts_ch61_62")
            self._insert_satellite_if_changed(
                "sat_hts_tariff_rate",
                "hk_hts",
                hk_hts,
                {
                    "garment_category": cat,
                    "description": f"{cat.replace('_', ' ').title()} baseline U.S. MFN rate",
                    "base_mfn_rate_pct": float(base_pct),
                    "preferential_note": "0% Made in USA; CAFTA-DR/USMCA preferential rates may apply",
                },
                "usitc_hts_ch61_62",
            )

        # 3. Reference Table: U.S. Census MRTS, BLS PPI/OEWS, UCI #597
        prov = get_public_data_provenance_summary()
        macro_rows = [
            ("MRTS_NAICS448", prov["census_mrts_naics448"]["window"], "U.S. Census Bureau", "inv_to_sales_ratio", str(prov["census_mrts_naics448"]["latest_inv_to_sales_ratio"])),
            ("MRTS_NAICS448_COUNT", prov["census_mrts_naics448"]["window"], "U.S. Census Bureau", "monthly_records", str(prov["census_mrts_naics448"]["records"])),
            ("BLS_TEXTILE_PPI", prov["bls_apparel_indices"]["window"], "U.S. BLS", "inflation_vs_2019", str(prov["bls_apparel_indices"]["textile_inflation_vs_2019"])),
            ("BLS_OEWS_516031", "2025-05", "U.S. BLS OEWS", "us_sewing_mean_wage_usd_hr", str(prov["bls_apparel_indices"]["us_sewing_mean_wage_usd_hr"])),
            ("UCI_597_RUNS", "CC-BY-4.0", "UCI ML Repository", "factory_records", str(prov["uci_garment_factory_597"]["records"])),
        ]
        dts = _utc_dts()
        with self._lock:
            for sid, obs, agency, mname, val in macro_rows:
                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO ref_macro_series(series_id, obs_date, agency, metric_name, value, load_dts, record_source)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (sid, obs, agency, mname, val, dts, "public_data_loader"),
                )
            self._conn.commit()

        # 4. Retail networks, stores, link & store profile satellites
        for net_id, stores in NETWORK_STORE_PROFILES.items():
            hk_net = self._ensure_hub("hub_retail_network", "hk_network", "network_id", net_id, "seed_retail_networks")
            for st in stores:
                store_id = st["store_id"]
                hk_store = self._ensure_hub("hub_store", "hk_store", "store_id", store_id, "seed_retail_networks")
                hk_lns = dv_hash_key(net_id, store_id)
                with self._lock:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO lnk_network_store(hk_net_store, hk_network, hk_store, load_dts, record_source) VALUES (?, ?, ?, ?, ?)",
                        (hk_lns, hk_net, hk_store, _utc_dts(), "seed_retail_networks"),
                    )
                    self._conn.commit()
                self._insert_satellite_if_changed(
                    "sat_store_profile",
                    "hk_store",
                    hk_store,
                    {
                        "store_tier": st.get("tier"),
                        "fixture_capacity": int(st["cap"]),
                        "shipping_cost_usd": float(st["ship_usd"]),
                        "base_weekly_vol": int(st["base_vol"]),
                    },
                    "seed_retail_networks",
                )

        # 5. Sample garment styles from reusable template CSV
        bom_csv = ROOT / "templates" / "garment_bom_template.csv"
        if bom_csv.exists():
            with bom_csv.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    style_id = (row.get("style_id") or "").strip()
                    if not style_id:
                        continue
                    self.upsert_garment_style(
                        style_id=style_id,
                        spec={
                            "garment_category": row.get("garment_category"),
                            "fabric_type": row.get("fabric_type"),
                            "fabric_gsm": float(row["fabric_gsm"]) if row.get("fabric_gsm") else None,
                            "seam_complexity_score": float(row["seam_complexity_score"]) if row.get("seam_complexity_score") else None,
                            "trim_count": int(row["trim_count"]) if row.get("trim_count") else None,
                            "size_grade_span": row.get("size_grade_span"),
                            "has_lining": str(row.get("has_lining", "")).strip().lower() in ("true", "1", "yes"),
                            "sustainability_cert": str(row.get("sustainability_cert", "")).strip().lower() in ("true", "1", "yes"),
                            "season_tag": "TEMPLATE",
                        },
                        record_source="templates/garment_bom_template.csv",
                    )

    def query_mart_current_cost_estimates(self, limit: int = 50) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(int(limit or 50), 200))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM mart_current_cost_estimates LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def query_mart_current_hts_tariffs(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM mart_current_hts_tariffs ORDER BY hts_code").fetchall()
        return [dict(r) for r in rows]

    def query_mart_current_store_profiles(self, network_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if network_id:
                rows = self._conn.execute(
                    "SELECT * FROM mart_current_store_profiles WHERE network_id = ? ORDER BY store_id",
                    (network_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM mart_current_store_profiles ORDER BY network_id, store_id"
                ).fetchall()
        return [dict(r) for r in rows]

    def get_vault_summary(self) -> Dict[str, Any]:
        def _count(tables: tuple[str, ...]) -> Dict[str, int]:
            out: Dict[str, int] = {}
            with self._lock:
                for t in tables:
                    out[t] = int(self._conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            return out

        return {
            "methodology": "Data Vault 2.0 (SHA-256 Hash Keys, Insert-Only HashDiff Satellites, Information Mart Views)",
            "hubs": _count(HUB_TABLES),
            "links": _count(LINK_TABLES),
            "satellites": _count(SAT_TABLES),
            "reference_tables": _count(REF_TABLES),
            "information_mart_views": list(MART_VIEWS),
        }
