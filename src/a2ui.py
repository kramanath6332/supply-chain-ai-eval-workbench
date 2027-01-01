"""Declarative A2UI v1.0 protocol envelope builders & trusted-catalog validator.

Implements the Agent-to-User Interface (A2UI v1.0) separation of:
  - `createSurface`: initializes a typed UI surface with a trusted component catalog
  - `updateDataModel`: populates isolated JSON Pointer-addressable state (`RFC 6901`)
  - `updateComponents`: sends declarative component descriptors referencing ONLY
    components registered inside `A2UI_TRUSTED_CATALOG` (zero raw HTML/JS execution)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

A2UI_VERSION = "1.0"
A2UI_CATALOG_ID = "supply_chain_a2ui_v1"

A2UI_VALID_OPS = frozenset(
    {"createSurface", "updateDataModel", "updateComponents", "deleteSurface"}
)

A2UI_TRUSTED_CATALOG = frozenset(
    {
        "Card",
        "Column",
        "Row",
        "Text",
        "Badge",
        "CheckBox",
        "Slider",
        "ChoicePicker",
        "Button",
        "FileUpload",
        "Divider",
        "MetricTile",
        "DataTable",
        "BarBreakdown",
        "TimeSeriesChart",
    }
)

_REGION_LABELS: Dict[str, str] = {
    "tier1_asia": "Asia (Tier 1)",
    "tier2_asia": "South / SE Asia",
    "near_shore_latam": "Latin America",
    "domestic_us": "Made in USA",
}


def validate_a2ui_messages(messages: List[Dict[str, Any]]) -> None:
    """Strictly validate A2UI v1.0 envelopes and trusted-catalog membership."""
    if not isinstance(messages, list):
        raise ValueError("A2UI payload must be a list of message envelopes.")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"A2UI message[{idx}] must be an object.")
        if msg.get("version") != A2UI_VERSION:
            raise ValueError(f"A2UI message[{idx}] missing/invalid version: {msg.get('version')!r}")
        op_keys = [k for k in msg.keys() if k != "version"]
        if len(op_keys) != 1 or op_keys[0] not in A2UI_VALID_OPS:
            raise ValueError(f"A2UI message[{idx}] must contain exactly one valid operation, got {op_keys}")
        op = op_keys[0]
        body = msg[op]
        if not isinstance(body, dict) or not body.get("surfaceId"):
            raise ValueError(f"A2UI message[{idx}].{op} missing required surfaceId.")
        if op == "updateComponents":
            comps = body.get("components")
            if not isinstance(comps, list):
                raise ValueError(f"A2UI message[{idx}].updateComponents.components must be a list.")
            for c_idx, comp in enumerate(comps):
                if not isinstance(comp, dict) or not comp.get("id"):
                    raise ValueError(f"A2UI component[{c_idx}] missing required id.")
                ctype = comp.get("component")
                if ctype not in A2UI_TRUSTED_CATALOG:
                    raise ValueError(
                        f"Untrusted A2UI component {ctype!r} rejected (not in {A2UI_CATALOG_ID})."
                    )


def _envelope(surface_id: str, data_model: Dict[str, Any], components: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    messages = [
        {
            "version": A2UI_VERSION,
            "createSurface": {
                "surfaceId": surface_id,
                "catalogId": A2UI_CATALOG_ID,
            },
        },
        {
            "version": A2UI_VERSION,
            "updateDataModel": {
                "surfaceId": surface_id,
                "path": "/",
                "value": data_model,
            },
        },
        {
            "version": A2UI_VERSION,
            "updateComponents": {
                "surfaceId": surface_id,
                "components": components,
            },
        },
    ]
    validate_a2ui_messages(messages)
    return messages


def build_forecast_timeseries_a2ui(
    surface_id: str,
    ts_payload: Dict[str, Any],
    show_actuals_default: bool = False,
) -> List[Dict[str, Any]]:
    """Build an interactive A2UI v1.0 surface for either 56-week ML forecast or Census MRTS."""
    stype = ts_payload.get("series_type") or "store_forecast"
    points = list(ts_payload.get("points") or [])

    if stype == "census_macro":
        table_rows = [
            [
                str(p.get("date") or p.get("label")),
                f"${float(p.get('actual_sales_musd') or 0.0):,.1f}M",
                (f"${float(p['inventories_musd']):,.1f}M" if p.get("inventories_musd") is not None else "—"),
            ]
            for p in reversed(points[-12:])
        ]
        data_model = {
            "chart": {
                "mode": "census_macro",
                "title": ts_payload.get("title") or "U.S. Census MRTS Apparel Retail Sales",
                "source": ts_payload.get("source") or "100% Real Public Federal Data (U.S. Census Bureau)",
                "unit": ts_payload.get("unit") or "$M USD",
                "showActuals": True,
                "points": points,
            },
            "metrics": [
                {"label": "Latest Monthly Sales", "value": f"${float(ts_payload.get('latest_sales_musd') or 0.0):,.1f}M", "sub": "NAICS 448"},
                {"label": "Inv / Sales Ratio", "value": f"{ts_payload.get('latest_inv_to_sales_ratio')}x", "sub": "Real federal"},
                {"label": "Peak Month", "value": f"${float(ts_payload.get('peak_sales_musd') or 0.0):,.1f}M", "sub": "Holiday seasonal"},
                {
                    "label": "Window",
                    "value": f"{len(points)} mos",
                    "sub": str(ts_payload.get("window") or (f"{points[0].get('date')} to {points[-1].get('date')}" if points else "U.S. Census MRTS")),
                },
            ],
            "table": {
                "headers": ["Month", "Actual Sales ($M)", "Inventories ($M)"],
                "rows": table_rows,
            },
        }
        components = [
            {"id": "root", "component": "Card", "properties": {"children": ["hdr", "kpis", "ts_chart", "div1", "tbl_title", "tbl"]}},
            {"id": "hdr", "component": "Row", "properties": {"children": ["badge_src"]}},
            {"id": "badge_src", "component": "Badge", "properties": {"text": "100% Real Public Data · U.S. Census Bureau MRTS (NAICS 448)", "tone": "ok"}},
            {"id": "kpis", "component": "Row", "properties": {"wrap": True, "children": ["m0", "m1", "m2", "m3"]}},
            {"id": "m0", "component": "MetricTile", "properties": {"item": {"path": "/metrics/0"}}},
            {"id": "m1", "component": "MetricTile", "properties": {"item": {"path": "/metrics/1"}}},
            {"id": "m2", "component": "MetricTile", "properties": {"item": {"path": "/metrics/2"}}},
            {"id": "m3", "component": "MetricTile", "properties": {"item": {"path": "/metrics/3"}}},
            {"id": "ts_chart", "component": "TimeSeriesChart", "properties": {"seriesPath": "/chart", "showActualsPath": "/chart/showActuals"}},
            {"id": "div1", "component": "Divider", "properties": {}},
            {"id": "tbl_title", "component": "Text", "properties": {"text": "Recent 12 Months (Actual Federal Figures)", "variant": "caption"}},
            {"id": "tbl", "component": "DataTable", "properties": {"headers": {"path": "/table/headers"}, "rows": {"path": "/table/rows"}}},
        ]
        return _envelope(surface_id, data_model, components)

    # 56-week Store/Network ML Demand Forecast + Holdout Actuals Overlay
    holdout_pts = [p for p in points if p.get("phase") == "holdout"]
    holdout_rows = [
        [
            str(p.get("label")),
            f"{float(p.get('forecast_demand') or 0.0):,.1f}",
            f"{float(p.get('actual_unconstrained_demand') or 0.0):,.1f}",
            f"{float(p.get('observed_sales') or 0.0):,.1f}",
            f"{(float(p.get('forecast_demand') or 0.0) - float(p.get('actual_unconstrained_demand') or 0.0)):+.1f}",
        ]
        for p in holdout_pts
    ]
    fi_rows = [
        [str(fi.get("Demand Driver") or ""), f"{float(fi.get('Model Weight (%)') or 0.0):.1f}%"]
        for fi in (ts_payload.get("feature_importance") or [])[:5]
    ]
    winner = str(ts_payload.get("model_winner") or "Demand ML Forecaster")
    slice_wape = float(ts_payload.get("holdout_wape_pct") or 0.0)
    weekly_wape_raw = ts_payload.get("weekly_aggregate_wape_pct")
    single_cell = bool(ts_payload.get("store_id") and ts_payload.get("size"))
    if weekly_wape_raw is not None and not single_cell:
        wape_tile = {
            "label": "Weekly Error (WAPE)",
            "value": f"{float(weekly_wape_raw):.2f}%",
            "sub": f"Store×Size: {slice_wape:.1f}%",
        }
    else:
        wape_tile = {
            "label": "Holdout WAPE",
            "value": f"{slice_wape:.2f}%",
            "sub": "Weeks 49–56 holdout",
        }
    data_model = {
        "chart": {
            "mode": "store_forecast",
            "title": ts_payload.get("title") or "56-Week Demand & 8-Week ML Forecast",
            "source": ts_payload.get("source") or "Calibrated to real U.S. Census MRTS seasonality",
            "unit": "units",
            "showActuals": bool(show_actuals_default),
            "points": points,
        },
        "metrics": [
            wape_tile,
            {"label": "8-Wk ML Forecast", "value": f"{float(ts_payload.get('total_forecast_units_8wk') or 0.0):,.0f}", "sub": "units predicted"},
            {"label": "8-Wk Simulated Holdout", "value": f"{float(ts_payload.get('total_actual_units_8wk') or 0.0):,.0f}", "sub": "simulated holdout demand"},
            {"label": "Stockout Weeks", "value": str(int(ts_payload.get("stockout_weeks_count") or 0)), "sub": "history w/ censoring"},
        ],
        "holdoutTable": {
            "headers": ["Week", "ML Forecast", "Simulated Holdout", "Observed POS", "Error"],
            "rows": holdout_rows,
        },
        "driversTable": {
            "headers": ["Top ML Demand Driver", "Model Weight"],
            "rows": fi_rows,
        },
    }
    components = [
        {"id": "root", "component": "Card", "properties": {"children": ["hdr", "kpis", "toggle_actuals", "ts_chart", "div1", "ht_title", "ht_tbl", "drv_title", "drv_tbl"]}},
        {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["badge_ml", "badge_cal"]}},
        {"id": "badge_ml", "component": "Badge", "properties": {"text": f"Powered by: {winner}", "tone": "accent"}},
        {"id": "badge_cal", "component": "Badge", "properties": {"text": "Calibrated to U.S. Census MRTS NAICS 448", "tone": "ok"}},
        {"id": "kpis", "component": "Row", "properties": {"wrap": True, "children": ["m0", "m1", "m2", "m3"]}},
        {"id": "m0", "component": "MetricTile", "properties": {"item": {"path": "/metrics/0"}}},
        {"id": "m1", "component": "MetricTile", "properties": {"item": {"path": "/metrics/1"}}},
        {"id": "m2", "component": "MetricTile", "properties": {"item": {"path": "/metrics/2"}}},
        {"id": "m3", "component": "MetricTile", "properties": {"item": {"path": "/metrics/3"}}},
        {"id": "toggle_actuals", "component": "CheckBox", "properties": {"label": "Show simulated holdout demand (Weeks 49–56)", "checked": {"path": "/chart/showActuals"}}},
        {"id": "ts_chart", "component": "TimeSeriesChart", "properties": {"seriesPath": "/chart", "showActualsPath": "/chart/showActuals"}},
        {"id": "div1", "component": "Divider", "properties": {}},
        {"id": "ht_title", "component": "Text", "properties": {"text": "Simulated Out-of-Time Holdout: ML Forecast vs. Simulated Demand (Units)", "variant": "caption"}},
        {"id": "ht_tbl", "component": "DataTable", "properties": {"headers": {"path": "/holdoutTable/headers"}, "rows": {"path": "/holdoutTable/rows"}}},
        {"id": "drv_title", "component": "Text", "properties": {"text": "What Drives This ML Forecast", "variant": "caption"}},
        {"id": "drv_tbl", "component": "DataTable", "properties": {"headers": {"path": "/driversTable/headers"}, "rows": {"path": "/driversTable/rows"}}},
    ]
    return _envelope(surface_id, data_model, components)


def build_costing_a2ui(
    surface_id: str,
    costing_runs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build an A2UI v1.0 surface highlighting ML Costing Ensemble, Lead Time & Nearest Analogs."""
    if not costing_runs:
        return []

    if len(costing_runs) >= 2:
        pts = [float(r["payload"]["point_estimate_usd"]) for r in costing_runs]
        min_pt = min(pts)
        comp_rows = []
        highlight_idx = 0
        for idx, r in enumerate(costing_runs):
            p = r["payload"]
            args = r.get("args") or {}
            reg_code = str(args.get("construction_region") or "")
            reg_lbl = _REGION_LABELS.get(reg_code, reg_code)
            pt = float(p["point_estimate_usd"])
            if pt == min_pt:
                highlight_idx = idx
            lt_days = p.get("lead_time_days")
            lt_txt = f"{int(lt_days)}d" if lt_days is not None else "—"
            comp_rows.append(
                [
                    f"{reg_lbl} (Lowest)" if pt == min_pt else reg_lbl,
                    f"+{float(args.get('tariff_shock_pct') or 0.0):.0f}%",
                    f"${pt:.2f}",
                    f"${float(p['lower_bound_p10_usd']):.2f}–${float(p['upper_bound_p90_usd']):.2f}",
                    f"{p.get('effective_tariff_pct')}%",
                    lt_txt,
                    str(p.get("hts_code") or ""),
                ]
            )
        # Collect nearest historical style analogs from the winning region
        win_analogs = list((costing_runs[highlight_idx]["payload"].get("top_analogs") or [])[:3])
        analog_rows = [
            [
                str(a.get("style_id") or ""),
                str(a.get("garment_category") or "").replace("_", " "),
                f"{a.get('fabric_gsm')} GSM" if a.get("fabric_gsm") is not None else "—",
                f"${float(a.get('reference_unit_cost_usd') or a.get('actual_fob_usd') or 0.0):.2f}",
                f"{float(a.get('similarity_score') or a.get('similarity') or 0.0) * 100:.0f}%",
            ]
            for a in win_analogs
        ]
        data_model = {
            "comparison": {
                "headers": ["Region", "Tariff Shock", "Landed / Unit", "80% Range", "Eff. Duty", "Lead Time", "HTS"],
                "rows": comp_rows,
                "highlightRow": highlight_idx,
            },
            "analogs": {
                "headers": ["Analog Style", "Category", "Weight", "Hist. FOB", "Match"],
                "rows": analog_rows,
            },
        }
        children = ["hdr", "comp_tbl"]
        components = [
            {"id": "root", "component": "Card", "properties": {"children": children}},
            {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["b_ml", "b_hts"]}},
            {"id": "b_ml", "component": "Badge", "properties": {"text": "Predicted by: Costing Stacking ML Ensemble (Conformal 80% Range)", "tone": "accent"}},
            {"id": "b_hts", "component": "Badge", "properties": {"text": "USITC HTS Ch. 61/62 + BLS OEWS", "tone": "ok"}},
            {"id": "comp_tbl", "component": "DataTable", "properties": {"headers": {"path": "/comparison/headers"}, "rows": {"path": "/comparison/rows"}, "highlightRow": {"path": "/comparison/highlightRow"}}},
        ]
        if analog_rows:
            children.extend(["div_an", "an_title", "an_tbl"])
            components.extend(
                [
                    {"id": "div_an", "component": "Divider", "properties": {}},
                    {"id": "an_title", "component": "Text", "properties": {"text": "Top 3 Nearest Historical Style Analogs (Used by ML Estimator)", "variant": "caption"}},
                    {"id": "an_tbl", "component": "DataTable", "properties": {"headers": {"path": "/analogs/headers"}, "rows": {"path": "/analogs/rows"}}},
                ]
            )
        return _envelope(surface_id, data_model, components)

    # Single-region costing surface
    r0 = costing_runs[0]
    p = r0["payload"]
    args = r0.get("args") or {}
    reg_code = str(args.get("construction_region") or "")
    reg_lbl = _REGION_LABELS.get(reg_code, reg_code)
    bd = p.get("breakdown") or {}
    pt = float(p["point_estimate_usd"])
    us_pt = float(p["domestic_us_comparison_usd"])
    lt_days = p.get("lead_time_days")
    analog_rows = [
        [
            str(a.get("style_id") or ""),
            str(a.get("garment_category") or "").replace("_", " "),
            f"{a.get('fabric_gsm')} GSM" if a.get("fabric_gsm") is not None else "—",
            f"${float(a.get('reference_unit_cost_usd') or a.get('actual_fob_usd') or 0.0):.2f}",
            f"{float(a.get('similarity_score') or a.get('similarity') or 0.0) * 100:.0f}%",
        ]
        for a in (p.get("top_analogs") or [])[:3]
    ]
    data_model = {
        "metrics": [
            {"label": "Landed Cost", "value": f"${pt:.2f}", "sub": reg_lbl},
            {"label": "80% ML Range", "value": f"${float(p['lower_bound_p10_usd']):.2f}–${float(p['upper_bound_p90_usd']):.2f}", "sub": f"HTS {p.get('hts_code') or ''}"},
            {"label": "Made in USA", "value": f"${us_pt:.2f}", "sub": f"{(pt - us_pt):+.2f} vs selected"},
            {"label": "Lead Time", "value": f"{int(lt_days)} days" if lt_days is not None else "—", "sub": str(p.get("trade_agreement") or "")},
        ],
        "breakdown": [
            {"label": "Material", "value": round(float(bd.get("material_usd") or 0.0), 2)},
            {"label": "CMT Labor", "value": round(float(bd.get("cmt_labor_usd") or 0.0), 2)},
            {"label": "Trims", "value": round(float(bd.get("trim_hardware_usd") or 0.0), 2)},
            {"label": "Freight", "value": round(float(bd.get("freight_usd") or 0.0), 2)},
            {"label": "HTS Duty", "value": round(float(bd.get("hts_tariff_usd") or 0.0), 2)},
        ],
        "analogs": {
            "headers": ["Analog Style", "Category", "Weight", "Hist. FOB", "Match"],
            "rows": analog_rows,
        },
    }
    children = ["hdr", "kpis", "bd_title", "bd_bars"]
    components = [
        {"id": "root", "component": "Card", "properties": {"children": children}},
        {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["b_ml", "b_hts"]}},
        {"id": "b_ml", "component": "Badge", "properties": {"text": "Predicted by: Costing Stacking ML Ensemble (Conformal 80% Range)", "tone": "accent"}},
        {"id": "b_hts", "component": "Badge", "properties": {"text": "USITC HTS Ch. 61/62 + BLS OEWS", "tone": "ok"}},
        {"id": "kpis", "component": "Row", "properties": {"wrap": True, "children": ["m0", "m1", "m2", "m3"]}},
        {"id": "m0", "component": "MetricTile", "properties": {"item": {"path": "/metrics/0"}}},
        {"id": "m1", "component": "MetricTile", "properties": {"item": {"path": "/metrics/1"}}},
        {"id": "m2", "component": "MetricTile", "properties": {"item": {"path": "/metrics/2"}}},
        {"id": "m3", "component": "MetricTile", "properties": {"item": {"path": "/metrics/3"}}},
        {"id": "bd_title", "component": "Text", "properties": {"text": "ML Disaggregated Unit Cost Breakdown (USD)", "variant": "caption"}},
        {"id": "bd_bars", "component": "BarBreakdown", "properties": {"items": {"path": "/breakdown"}}},
    ]
    if analog_rows:
        children.extend(["div_an", "an_title", "an_tbl"])
        components.extend(
            [
                {"id": "div_an", "component": "Divider", "properties": {}},
                {"id": "an_title", "component": "Text", "properties": {"text": "Top 3 Nearest Historical Style Analogs (Used by ML Estimator)", "variant": "caption"}},
                {"id": "an_tbl", "component": "DataTable", "properties": {"headers": {"path": "/analogs/headers"}, "rows": {"path": "/analogs/rows"}}},
            ]
        )
    return _envelope(surface_id, data_model, components)


def _allocation_data_and_components(
    alloc_payload: Dict[str, Any],
    ts_payload: Optional[Dict[str, Any]] = None,
    network_name: str = "northeast_apparel",
    shortage_pct: int = 25,
    show_actuals: bool = False,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    risk_rows = [
        [
            str(s.get("store_id") or ""),
            str(s.get("worst_size") or "—"),
            str(s.get("allocated_units") or 0),
            str(s.get("unmet_demand_units") or 0),
            f"{float(s.get('fill_rate_pct') or 0.0):.1f}%",
        ]
        for s in (alloc_payload.get("top_at_risk_stores") or [])
    ]
    stock_delta = float(alloc_payload.get("optimized_stockout_rate_pct") or 0.0) - float(
        alloc_payload.get("baseline_stockout_rate_pct") or 0.0
    )
    exc_delta = int(alloc_payload.get("optimized_excess_units") or 0) - int(
        alloc_payload.get("baseline_excess_units") or 0
    )
    data_model: Dict[str, Any] = {
        "controls": {
            "networkName": network_name if network_name in ("northeast_apparel", "sunbelt_athleisure") else "northeast_apparel",
            "shortagePct": max(0, min(50, int(shortage_pct))),
        },
        "metrics": [
            {"label": "Forecast WAPE", "value": f"{float(alloc_payload.get('forecast_wape_pct') or 0.0):.1f}%", "sub": "out-of-time holdout"},
            {"label": "Stockout Rate", "value": f"{float(alloc_payload.get('optimized_stockout_rate_pct') or 0.0):.1f}%", "sub": f"{stock_delta:+.1f} pts vs static"},
            {"label": "Excess Units", "value": str(alloc_payload.get("optimized_excess_units") or 0), "sub": f"{exc_delta:+d} vs static"},
            {"label": "Net Margin", "value": f"${float(alloc_payload.get('optimized_net_margin_usd') or 0.0):,.2f}", "sub": f"+{float(alloc_payload.get('margin_improvement_pct') or 0.0):.2f}% vs static"},
        ],
        "riskTable": {
            "headers": ["Store", "Tightest Size", "Allocated", "Est. Shortfall", "Fill Rate"],
            "rows": risk_rows,
        },
    }
    children = ["hdr", "ctl_row", "kpis"]
    components: List[Dict[str, Any]] = [
        {"id": "root", "component": "Card", "properties": {"children": children}},
        {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["b_ml", "b_lp"]}},
        {"id": "b_ml", "component": "Badge", "properties": {"text": "Predicted by: Stockout-De-Censored Demand ML", "tone": "accent"}},
        {"id": "b_lp", "component": "Badge", "properties": {"text": "Optimized by: HiGHS Linear Program", "tone": "ok"}},
        {"id": "ctl_row", "component": "Row", "properties": {"wrap": True, "children": ["ctl_net", "ctl_sh", "ctl_btn"]}},
        {
            "id": "ctl_net",
            "component": "ChoicePicker",
            "properties": {
                "label": "Network",
                "value": {"path": "/controls/networkName"},
                "options": [
                    {"value": "northeast_apparel", "label": "Northeast Apparel"},
                    {"value": "sunbelt_athleisure", "label": "Sunbelt Athleisure"},
                ],
            },
        },
        {
            "id": "ctl_sh",
            "component": "Slider",
            "properties": {
                "label": "Warehouse Supply Shortage",
                "min": 0,
                "max": 50,
                "step": 5,
                "unit": "%",
                "value": {"path": "/controls/shortagePct"},
            },
        },
        {
            "id": "ctl_btn",
            "component": "Button",
            "properties": {
                "label": "Re-Optimize LP",
                "action": "reoptimize_allocation",
                "variant": "primary",
                "contextPaths": ["/controls/networkName", "/controls/shortagePct"],
            },
        },
        {"id": "kpis", "component": "Row", "properties": {"wrap": True, "children": ["m0", "m1", "m2", "m3"]}},
        {"id": "m0", "component": "MetricTile", "properties": {"item": {"path": "/metrics/0"}}},
        {"id": "m1", "component": "MetricTile", "properties": {"item": {"path": "/metrics/1"}}},
        {"id": "m2", "component": "MetricTile", "properties": {"item": {"path": "/metrics/2"}}},
        {"id": "m3", "component": "MetricTile", "properties": {"item": {"path": "/metrics/3"}}},
    ]
    if risk_rows:
        children.extend(["rk_title", "rk_tbl"])
        components.extend(
            [
                {"id": "rk_title", "component": "Text", "properties": {"text": "Top At-Risk Stores (Constrained LP Allocation)", "variant": "caption"}},
                {"id": "rk_tbl", "component": "DataTable", "properties": {"headers": {"path": "/riskTable/headers"}, "rows": {"path": "/riskTable/rows"}}},
            ]
        )
    if ts_payload and ts_payload.get("points"):
        data_model["chart"] = {
            "mode": "store_forecast",
            "title": ts_payload.get("title") or "56-Week Demand & 8-Week ML Forecast",
            "source": ts_payload.get("source") or "U.S. Census MRTS seasonality",
            "unit": "units",
            "showActuals": bool(show_actuals),
            "points": list(ts_payload.get("points") or []),
        }
        children.extend(["div_ts", "toggle_actuals", "ts_chart"])
        components.extend(
            [
                {"id": "div_ts", "component": "Divider", "properties": {}},
                {"id": "toggle_actuals", "component": "CheckBox", "properties": {"label": "Show simulated holdout demand (Weeks 49–56)", "checked": {"path": "/chart/showActuals"}}},
                {"id": "ts_chart", "component": "TimeSeriesChart", "properties": {"seriesPath": "/chart", "showActualsPath": "/chart/showActuals"}},
            ]
        )
    return data_model, components


def build_allocation_a2ui(
    surface_id: str,
    alloc_payload: Dict[str, Any],
    ts_payload: Optional[Dict[str, Any]] = None,
    network_name: Optional[str] = None,
    shortage_pct: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build an interactive A2UI v1.0 surface combining LP controls, KPIs, At-Risk Stores & Forecast Chart."""
    net = network_name or str(alloc_payload.get("network_name") or "northeast_apparel")
    if shortage_pct is None:
        sf = alloc_payload.get("supply_factor")
        if sf is None and alloc_payload.get("disruption_supply_factor") is not None:
            sf = alloc_payload.get("disruption_supply_factor")
        sh = int(round((1.0 - float(sf if sf is not None else 0.75)) * 100))
    else:
        sh = int(shortage_pct)
    data_model, components = _allocation_data_and_components(
        alloc_payload=alloc_payload,
        ts_payload=ts_payload,
        network_name=net,
        shortage_pct=sh,
    )
    return _envelope(surface_id, data_model, components)


def build_allocation_update_a2ui(
    surface_id: str,
    alloc_payload: Dict[str, Any],
    ts_payload: Optional[Dict[str, Any]] = None,
    network_name: str = "northeast_apparel",
    shortage_pct: int = 25,
) -> List[Dict[str, Any]]:
    """Build A2UI v1.0 in-place patch messages (`updateDataModel` + `updateComponents`)."""
    data_model, components = _allocation_data_and_components(
        alloc_payload=alloc_payload,
        ts_payload=ts_payload,
        network_name=network_name,
        shortage_pct=shortage_pct,
    )
    messages = [
        {"version": A2UI_VERSION, "updateDataModel": {"surfaceId": surface_id, "path": "/", "value": data_model}},
        {"version": A2UI_VERSION, "updateComponents": {"surfaceId": surface_id, "components": components}},
    ]
    validate_a2ui_messages(messages)
    return messages


def build_cost_reduction_a2ui(
    surface_id: str,
    lever_payload: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build an A2UI v1.0 surface for counterfactual ML cost-reduction levers."""
    base_reg = str(lever_payload.get("baseline_region") or "")
    reg_lbl = _REGION_LABELS.get(base_reg, lever_payload.get("baseline_region_label") or base_reg)
    vol = int(lever_payload.get("order_volume_units") or 10000)
    rows = [
        [
            str(lv.get("lever_name") or ""),
            f"${float(lv.get('new_labor_usd') or 0.0):.2f}",
            f"${float(lv.get('new_landed_usd') or 0.0):.2f}",
            f"${float(lv.get('landed_savings_usd') or 0.0):.2f}",
            f"${float(lv.get('total_order_savings_usd') or 0.0):,.2f}",
        ]
        for lv in (lever_payload.get("levers") or [])
    ]
    data_model = {
        "metrics": [
            {"label": "Baseline Region", "value": reg_lbl, "sub": "active scenario"},
            {"label": "Baseline Landed", "value": f"${float(lever_payload.get('baseline_landed_usd') or 0.0):.2f}", "sub": "per unit"},
            {"label": "Baseline Labor", "value": f"${float(lever_payload.get('baseline_labor_usd') or 0.0):.2f}", "sub": "CMT per unit"},
            {"label": "Order Volume", "value": f"{vol:,}", "sub": "units"},
        ],
        "levers": {
            "headers": ["Action Lever", "New Labor", "New Landed", "Saves / Unit", "Total Savings"],
            "rows": rows,
            "highlightRow": 0,
        },
    }
    components = [
        {"id": "root", "component": "Card", "properties": {"children": ["hdr", "kpis", "tbl_title", "tbl"]}},
        {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["b_ml"]}},
        {"id": "b_ml", "component": "Badge", "properties": {"text": "Predicted by: Counterfactual Costing ML Ensemble (4 Live Runs)", "tone": "accent"}},
        {"id": "kpis", "component": "Row", "properties": {"wrap": True, "children": ["m0", "m1", "m2", "m3"]}},
        {"id": "m0", "component": "MetricTile", "properties": {"item": {"path": "/metrics/0"}}},
        {"id": "m1", "component": "MetricTile", "properties": {"item": {"path": "/metrics/1"}}},
        {"id": "m2", "component": "MetricTile", "properties": {"item": {"path": "/metrics/2"}}},
        {"id": "m3", "component": "MetricTile", "properties": {"item": {"path": "/metrics/3"}}},
        {"id": "tbl_title", "component": "Text", "properties": {"text": "Quantified Engineering & Sourcing Cost Levers", "variant": "caption"}},
        {"id": "tbl", "component": "DataTable", "properties": {"headers": {"path": "/levers/headers"}, "rows": {"path": "/levers/rows"}, "highlightRow": {"path": "/levers/highlightRow"}}},
    ]
    return _envelope(surface_id, data_model, components)


def build_reshoring_split_a2ui(
    surface_id: str,
    split_runs: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build an A2UI v1.0 surface combining tariff breakeven KPIs & dual-sourcing splits."""
    sp_last = split_runs[-1]["payload"]
    vol = int(sp_last.get("order_volume_units") or 10000)
    be_src = next(
        (
            r["payload"]
            for r in split_runs
            if (r["payload"].get("primary_region") in ("tier1_asia", "tier2_asia"))
            and r["payload"].get("breakeven_additional_tariff_pct") is not None
        ),
        sp_last,
    )
    seen: set[str] = set()
    rows: List[List[str]] = []

    def _add(label: str, unit_usd: float, total_usd: float, comp_txt: str) -> None:
        if label in seen:
            return
        seen.add(label)
        rows.append([label, f"${unit_usd:.2f}", f"${total_usd:,.2f}", comp_txt])

    for r in split_runs:
        sp = r["payload"]
        pl = sp.get("primary_region_label") or sp.get("primary_region") or "Primary"
        sl = sp.get("secondary_region_label") or sp.get("secondary_region") or "Secondary"
        psh = float(sp.get("primary_share_pct") or 50.0)
        ssh = float(sp.get("secondary_share_pct") or 50.0)
        _add(f"100% {pl}", float(sp["primary_unit_cost_usd"]), float(sp["primary_total_order_usd"]), "Baseline")
        _add(
            f"{psh:.0f}/{ssh:.0f} Split ({pl} / {sl})",
            float(sp["blended_unit_cost_usd"]),
            float(sp["blended_total_order_usd"]),
            f"{float(sp['delta_vs_100pct_primary_usd']):+.2f}/unit vs {pl}",
        )
        _add(
            f"100% {sl}",
            float(sp["secondary_unit_cost_usd"]),
            float(sp["secondary_total_order_usd"]),
            f"{(float(sp['secondary_unit_cost_usd']) - float(sp['primary_unit_cost_usd'])):+.2f}/unit vs {pl}",
        )

    be_add = be_src.get("breakeven_additional_tariff_pct")
    be_eff = be_src.get("breakeven_total_effective_tariff_pct")
    data_model = {
        "metrics": [
            {"label": "Made in USA", "value": f"${float(be_src.get('domestic_us_unit_cost_usd') or 0.0):.2f}", "sub": "0% import duty"},
            {"label": "Tariff Breakeven", "value": (f"+{be_add}%" if be_add is not None else "—"), "sub": f"vs {be_src.get('primary_region_label') or 'Foreign'}"},
            {"label": "Eff. Duty @ BE", "value": (f"{be_eff}%" if be_eff is not None else "—"), "sub": "USITC HTS base + shock"},
            {"label": "Order Volume", "value": f"{vol:,}", "sub": "units"},
        ],
        "table": {
            "headers": ["Sourcing Strategy", "Unit Cost", f"Total ({vol:,} Units)", "Comparison"],
            "rows": rows,
        },
    }
    components = [
        {"id": "root", "component": "Card", "properties": {"children": ["hdr", "kpis", "tbl_title", "tbl"]}},
        {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["b_ml", "b_hts"]}},
        {"id": "b_ml", "component": "Badge", "properties": {"text": "Predicted by: Costing ML Ensemble + Tariff Breakeven Solver", "tone": "accent"}},
        {"id": "b_hts", "component": "Badge", "properties": {"text": "USITC HTS Ch. 61/62", "tone": "ok"}},
        {"id": "kpis", "component": "Row", "properties": {"wrap": True, "children": ["m0", "m1", "m2", "m3"]}},
        {"id": "m0", "component": "MetricTile", "properties": {"item": {"path": "/metrics/0"}}},
        {"id": "m1", "component": "MetricTile", "properties": {"item": {"path": "/metrics/1"}}},
        {"id": "m2", "component": "MetricTile", "properties": {"item": {"path": "/metrics/2"}}},
        {"id": "m3", "component": "MetricTile", "properties": {"item": {"path": "/metrics/3"}}},
        {"id": "tbl_title", "component": "Text", "properties": {"text": "Dual-Sourcing & Reshoring Strategy Comparison", "variant": "caption"}},
        {"id": "tbl", "component": "DataTable", "properties": {"headers": {"path": "/table/headers"}, "rows": {"path": "/table/rows"}}},
    ]
    return _envelope(surface_id, data_model, components)


def build_capabilities_a2ui(
    surface_id: str,
    system_card: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build an A2UI v1.0 NIST AI 600-1 System & Model Card surface."""
    can_rows = [[str(x)] for x in (system_card.get("what_i_can_do") or [])]
    ref_rows = [[str(x)] for x in (system_card.get("what_i_refuse_to_do") or [])]
    data_model = {
        "can": {"headers": ["What I Can Do"], "rows": can_rows},
        "refuse": {"headers": ["Refusals & Safety Guardrails"], "rows": ref_rows},
    }
    components = [
        {"id": "root", "component": "Card", "properties": {"children": ["hdr", "can_tbl", "ref_tbl"]}},
        {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["b_sc", "b_pub"]}},
        {"id": "b_sc", "component": "Badge", "properties": {"text": "NIST AI 600-1 Live System & Model Card", "tone": "accent"}},
        {"id": "b_pub", "component": "Badge", "properties": {"text": "Public U.S. Data · Zero Proprietary Inputs", "tone": "ok"}},
        {"id": "can_tbl", "component": "DataTable", "properties": {"headers": {"path": "/can/headers"}, "rows": {"path": "/can/rows"}}},
        {"id": "ref_tbl", "component": "DataTable", "properties": {"headers": {"path": "/refuse/headers"}, "rows": {"path": "/refuse/rows"}}},
    ]
    return _envelope(surface_id, data_model, components)


def format_batch_bom_table_rows(raw_rows: List[Dict[str, Any]]) -> List[List[str]]:
    out: List[List[str]] = []
    for x in raw_rows or []:
        reg = str(x.get("region") or "")
        out.append(
            [
                str(x.get("style_id") or ""),
                _REGION_LABELS.get(reg, reg or "—"),
                (f"${float(x['landed_usd']):.2f}" if x.get("landed_usd") is not None else "—"),
                (f"${float(x['p10_usd']):.2f}–${float(x['p90_usd']):.2f}" if x.get("p10_usd") is not None else "—"),
                (f"{x['tariff_pct']}%" if x.get("tariff_pct") is not None else "—"),
                (f"${float(x['usa_usd']):.2f}" if x.get("usa_usd") is not None else "—"),
            ]
        )
    return out


def build_batch_bom_a2ui(
    surface_id: str,
    initial_rows: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build an interactive A2UI v1.0 surface for private in-memory BOM CSV batch costing."""
    table_rows = format_batch_bom_table_rows(initial_rows or [])
    data_model = {
        "batch": {
            "headers": ["Style", "Region", "Landed / Unit", "80% Range", "Eff. Duty", "Made in USA"],
            "rows": table_rows,
            "statusNote": (
                f"Scored {len(table_rows)} style(s) and persisted to Data Vault 2.0."
                if table_rows
                else "Upload a BOM CSV (up to 50 styles, 1 MB max) or click Score Sample BOM."
            ),
        }
    }
    components = [
        {"id": "root", "component": "Card", "properties": {"children": ["hdr", "actions", "uploader", "note", "tbl"]}},
        {"id": "hdr", "component": "Row", "properties": {"wrap": True, "children": ["b_ml", "b_dv"]}},
        {"id": "b_ml", "component": "Badge", "properties": {"text": "Private In-Memory Costing ML Ensemble", "tone": "accent"}},
        {"id": "b_dv", "component": "Badge", "properties": {"text": "Persists to Data Vault 2.0", "tone": "ok"}},
        {"id": "actions", "component": "Row", "properties": {"wrap": True, "children": ["btn_sample", "btn_tmpl"]}},
        {"id": "btn_sample", "component": "Button", "properties": {"label": "Score Sample BOM (4 Styles)", "action": "score_sample_bom", "variant": "primary"}},
        {"id": "btn_tmpl", "component": "Button", "properties": {"label": "Download CSV Template", "action": "download_bom_template", "variant": "ghost"}},
        {"id": "uploader", "component": "FileUpload", "properties": {"label": "Or upload your own BOM CSV (up to 50 styles)", "accept": ".csv", "action": "upload_bom_csv"}},
        {"id": "note", "component": "Text", "properties": {"text": {"path": "/batch/statusNote"}, "variant": "caption"}},
        {"id": "tbl", "component": "DataTable", "properties": {"headers": {"path": "/batch/headers"}, "rows": {"path": "/batch/rows"}}},
    ]
    return _envelope(surface_id, data_model, components)
