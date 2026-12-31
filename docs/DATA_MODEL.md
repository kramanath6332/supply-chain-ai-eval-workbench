# Data Model — Data Vault 2.0 & Governance Control Plane

This workbench implements an **ANSI-SQL Data Vault 2.0** domain data plane alongside a relational governance & evaluation control plane inside SQLite (`data/workbench.db`, gitignored) — designed for drop-in portability to **PostgreSQL**, **BigQuery**, or **Snowflake**.

---

## Why Data Vault 2.0 for Enterprise Supply-Chain AI?

1. **Immutable Point-in-Time History (Leakage-Free ML):** Satellites are strictly **insert-only** with SHA-256 `hash_diff` change detection and `load_dts` timestamps — zero destructive `UPDATE`s. Season-aware ML training can reconstruct exact historical BOM specs and tariff rates *as of* any prior cutoff date.
2. **Multi-Source Integration & Provenance:** Every Hub, Link, and Satellite stores `record_source` (`usitc_hts_ch61_62`, `public_data_loader`, `templates/garment_bom_template.csv`, `api_v1_costing_batch`, `api_v1_allocation_optimize`), enabling teams to blend PLM, ERP, POS, and federal datasets transparently.
3. **Deterministic Parallel Loads:** Business keys hash to 256-bit SHA-256 surrogate keys (`dv_hash_key`), eliminating central sequence bottlenecks across distributed ingestion pipelines.
4. **Clean Separation of Raw Audit vs. Consumption:** Business analytics and API endpoints read current-state **Information Mart SQL views** (`mart_current_*`), leaving raw Vault history untouched.

---

## Entity-Relationship Diagram (Data Vault 2.0 + Control Plane)

```mermaid
erDiagram
    hub_garment_style ||--o{ sat_garment_spec : "specs history"
    hub_sourcing_region ||--o{ sat_region_economics : "economics history"
    hub_hts_code ||--o{ sat_hts_tariff_rate : "duty history"
    hub_store ||--o{ sat_store_profile : "profile history"

    hub_garment_style ||--o{ lnk_style_region_estimate : "costed"
    hub_sourcing_region ||--o{ lnk_style_region_estimate : "in region"
    hub_hts_code ||--o{ lnk_style_region_estimate : "under HTS"
    lnk_style_region_estimate ||--o{ sat_cost_estimate_metrics : "estimate metrics"

    hub_retail_network ||--o{ lnk_network_store : "contains"
    hub_store ||--o{ lnk_network_store : "belongs to"

    hub_store ||--o{ lnk_store_pos_week : "weekly POS"
    lnk_store_pos_week ||--o{ sat_pos_size_sales : "size velocity"

    hub_retail_network ||--o{ lnk_network_allocation : "optimized"
    lnk_network_allocation ||--o{ sat_allocation_metrics : "LP metrics"

    sessions ||--o{ turns : "owned conversation"
    eval_runs ||--o{ eval_case_results : "case metrics"

    hub_garment_style {
        text hk_style PK
        text style_id UK
        text load_dts
        text record_source
    }
    hub_sourcing_region {
        text hk_region PK
        text region_code UK
        text load_dts
        text record_source
    }
    hub_hts_code {
        text hk_hts PK
        text hts_code UK
        text load_dts
        text record_source
    }
    hub_retail_network {
        text hk_network PK
        text network_id UK
        text load_dts
        text record_source
    }
    hub_store {
        text hk_store PK
        text store_id UK
        text load_dts
        text record_source
    }
    ref_macro_series {
        text series_id PK
        text obs_date PK
        text agency
        text metric_name
        text value
    }
    sessions {
        text session_id PK
        text owner_user_id
        text role
        text state_json
    }
    turns {
        text turn_id PK
        text session_id FK
        text owner_user_id
        text status
        text trace_id
    }
    audit_events {
        text event_id PK
        text request_id
        text user_id
        text action
        text status
    }
    eval_runs {
        text run_id PK
        text suite_version
        text model_id
        real overall_pass_rate
    }
```

---

## Table Inventory

| Layer | Objects | Purpose |
| :--- | :--- | :--- |
| **5 Hubs** | `hub_garment_style`, `hub_sourcing_region`, `hub_retail_network`, `hub_store`, `hub_hts_code` | Unique SHA-256 hash keys mapped to immutable business keys. |
| **4 Links** | `lnk_style_region_estimate`, `lnk_network_store`, `lnk_store_pos_week`, `lnk_network_allocation` | Many-to-many business relationships and operational events. |
| **7 Insert-Only Satellites** | `sat_garment_spec`, `sat_region_economics`, `sat_hts_tariff_rate`, `sat_cost_estimate_metrics`, `sat_store_profile`, `sat_pos_size_sales`, `sat_allocation_metrics` | Descriptive attributes & metrics versioned via `hash_diff` + `load_dts`. |
| **1 Reference Table** | `ref_macro_series` | U.S. Census MRTS (`NAICS 448`), BLS PPI/OEWS (`$18.08/hr`), and UCI #597 baselines. |
| **5 Information Mart Views** | `mart_current_garment_specs`, `mart_current_hts_tariffs`, `mart_current_cost_estimates`, `mart_current_store_profiles`, `mart_current_allocation_plans` | Current-state SQL views selecting latest Satellite `load_dts`. |
| **5 Control Plane Tables** | `sessions`, `turns`, `audit_events`, `eval_runs`, `eval_case_results` | Ownership-bound sessions, verified turns, audit logs, and evaluation tracking. |

---

## Example Queries

### 1. Latest Verified Landed-Cost Estimates (Information Mart)
```sql
SELECT style_id, region_code, hts_code, point_estimate_usd, p10_usd, p90_usd, domestic_us_usd, load_dts
FROM mart_current_cost_estimates
LIMIT 25;
```

### 2. Point-in-Time (PIT) Garment Spec Lookup for Leakage-Free ML
```sql
SELECT h.style_id, s.fabric_gsm, s.seam_complexity_score, s.trim_count, s.load_dts
FROM hub_garment_style h
JOIN sat_garment_spec s ON s.hk_style = h.hk_style
WHERE s.load_dts = (
    SELECT MAX(s2.load_dts)
    FROM sat_garment_spec s2
    WHERE s2.hk_style = h.hk_style
      AND s2.load_dts <= '2026-10-01T00:00:00Z'
);
```

---

## Inspecting Vault Health via API (`admin:audit` scope)
- `GET /api/v1/admin/data-vault/summary` — live row counts across all Hubs, Links, Satellites, Reference tables, and Information Mart views.
- `GET /api/v1/costing/estimates` — latest estimates from `mart_current_cost_estimates` (`costing:estimate` scope).
