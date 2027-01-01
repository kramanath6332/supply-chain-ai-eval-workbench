"""FastAPI + SSE Backend for the Supply-Chain AI Workbench.

Serves a minimalist modern web UI (`web/`) with real-time Server-Sent Events (SSE)
streaming the Google ADK agent's live Thinking Process, tool invocations, observations,
and Critic verification alongside Benchmarks, Reusable Templates, and OpenTelemetry Traces.
"""

from __future__ import annotations

import asyncio
import collections
import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Deque, Dict, List, Optional

import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.adk.sessions import InMemorySessionService
from pydantic import BaseModel, ConfigDict

from data.public_data_loader import get_public_data_provenance_summary
from data.synthetic_retail_network import NETWORK_STORE_PROFILES
from src.a2ui import (
    A2UI_VERSION,
    build_allocation_a2ui,
    build_allocation_update_a2ui,
    build_batch_bom_a2ui,
    build_capabilities_a2ui,
    build_cost_reduction_a2ui,
    build_costing_a2ui,
    build_forecast_timeseries_a2ui,
    build_reshoring_split_a2ui,
    format_batch_bom_table_rows,
    validate_a2ui_messages,
)
from src.adk_agent import (
    ADKSupplyChainAgentRunner,
    DEFAULT_GEMINI_FALLBACK_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    REGION_DISPLAY_NAMES,
    _build_allocation_request_from_args,
    detect_ollama_status,
)
from src.allocation_engine import RetailAllocationEngine
from src.auth import (
    Principal,
    get_current_principal,
    is_demo_auth_mode,
    issue_token,
    require_scope,
)
from src.costing_engine import GarmentCostingEngine
from src.factory_efficiency_model import train_real_uci_factory_model
from src.otel_tracing import (
    DEFAULT_TRACE_FILE,
    clear_trace_log,
    get_trace_spans,
    load_recent_traces,
    setup_otel_tracing,
)
from src.pdf_export import build_conversation_pdf
from src.router_validator import ROLE_SCOPE_MATRIX, SupplyChainOrchestrator
from src.schemas import GarmentSpecInput, UserContext, UserRole
from src.storage import WorkbenchStore

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
TEMPLATES_DIR = ROOT / "templates"
AGENT_EVAL_PATH = ROOT / "docs" / "agent_eval_results.json"
BENCHMARK_JSON_PATH = ROOT / "docs" / "benchmark_metrics.json"
MAX_BATCH_CSV_BYTES = 1_048_576  # 1 MB hard upload cap


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_dotenv_if_present(ROOT / ".env")

ALLOWED_TEMPLATES = {
    "garment_bom_template.csv": "text/csv",
    "store_size_allocation_template.csv": "text/csv",
    "rbac_governance_policy.yaml": "application/x-yaml",
}

_ROLE_LABELS: Dict[str, str] = {
    UserRole.DESIGNER.value: "Designer",
    UserRole.SOURCING_ENGINEER.value: "Sourcing Engineer",
    UserRole.INVENTORY_PLANNER.value: "Inventory Planner",
    UserRole.READ_ONLY_VIEWER.value: "Read-Only Viewer",
    UserRole.ADMIN.value: "Admin",
    UserRole.UNAUTHORIZED.value: "Unauthorized",
}

app = FastAPI(title="Supply-Chain AI Workbench", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

setup_otel_tracing()
_orch = SupplyChainOrchestrator(
    costing_engine=GarmentCostingEngine(seed=42),
    allocation_engine=RetailAllocationEngine(seed=101),
)
_real_uci_ml = train_real_uci_factory_model(seed=42)
_session_service = InMemorySessionService()
_session_memory: Dict[str, Dict[str, Any]] = {}
_store = WorkbenchStore()
_rate_buckets: Dict[str, Deque[float]] = {}


def _rate_limit_per_min() -> int:
    try:
        return max(10, int(os.environ.get("WORKBENCH_RATE_LIMIT_PER_MIN", "120")))
    except ValueError:
        return 120


@app.middleware("http")
async def request_context_and_rate_limit(request: Request, call_next: Any) -> Response:
    req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
    request.state.request_id = req_id
    if request.url.path.startswith("/api/"):
        client_ip = request.client.host if request.client else "local"
        now = time.monotonic()
        bucket = _rate_buckets.setdefault(client_ip, collections.deque())
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= _rate_limit_per_min():
            return JSONResponse(
                status_code=429,
                content={"error_code": "RATE_LIMITED", "request_id": req_id},
                headers={"X-Request-ID": req_id},
            )
        bucket.append(now)
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


def _resolve_server_llm_chain() -> List[Dict[str, Optional[str]]]:
    """Return ordered primary -> backup LLM provider chain strictly from server env."""
    gemini_key = (os.environ.get("GEMINI_API_KEY") or "").strip() or None
    provider = (os.environ.get("MODEL_PROVIDER") or ("gemini" if gemini_key else "ollama")).strip().lower()
    gemini_primary = (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    gemini_backup = (os.environ.get("GEMINI_FALLBACK_MODEL") or DEFAULT_GEMINI_FALLBACK_MODEL).strip()
    ollama_url = (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL).strip()
    ollama_model = (os.environ.get("AGENT_LLM_MODEL") or DEFAULT_MODEL).strip()
    backup_key = (os.environ.get("BACKUP_PROVIDER_API_KEY") or "").strip() or None
    backup_url = (os.environ.get("BACKUP_PROVIDER_BASE_URL") or "").strip() or None
    backup_model = (os.environ.get("BACKUP_PROVIDER_MODEL") or "llama-3.3-70b-versatile").strip()
    ollama_ok, _models = detect_ollama_status(ollama_url)

    chain: List[Dict[str, Optional[str]]] = []
    if provider == "gemini" and gemini_key:
        chain.append({"provider": "gemini", "model": gemini_primary, "base_url": None, "api_key": gemini_key})
        if gemini_backup and gemini_backup != gemini_primary:
            chain.append({"provider": "gemini", "model": gemini_backup, "base_url": None, "api_key": gemini_key})
        if backup_key and backup_url:
            chain.append({"provider": "openai_compat", "model": backup_model, "base_url": backup_url, "api_key": backup_key})
        if ollama_ok:
            chain.append({"provider": "ollama", "model": ollama_model, "base_url": ollama_url, "api_key": None})
    else:
        chain.append({"provider": "ollama", "model": ollama_model, "base_url": ollama_url, "api_key": None})
        if gemini_key:
            chain.append({"provider": "gemini", "model": gemini_primary, "base_url": None, "api_key": gemini_key})
        if backup_key and backup_url:
            chain.append({"provider": "openai_compat", "model": backup_model, "base_url": backup_url, "api_key": backup_key})
    return chain


def _resolve_server_llm_config() -> Dict[str, Optional[str]]:
    """Read primary provider credentials strictly from server environment (never from client JSON)."""
    chain = _resolve_server_llm_chain()
    return chain[0]


def _is_rate_limit_error(exc: Exception) -> bool:
    txt = f"{type(exc).__name__} {exc}".lower()
    return any(tok in txt for tok in ("429", "resource_exhausted", "quota", "rate limit", "ratelimit"))


def _run_turn_with_failover(
    chain: List[Dict[str, Optional[str]]],
    user_ctx: UserContext,
    prompt: str,
    session_id: str,
    req_id: str,
    base_mem_state: Dict[str, Any],
    web_search_enabled: bool,
    push_step: Any,
) -> tuple[Any, Dict[str, Dict[str, Any]], Dict[str, Optional[str]]]:
    """Try primary -> backup LLM tiers with clean per-attempt memory snapshots & audit logging."""
    last_exc: Optional[Exception] = None
    saw_rate_limit = False
    t_start = time.perf_counter()

    for idx, cfg in enumerate(chain):
        mem_attempt: Dict[str, Dict[str, Any]] = {session_id: dict(base_mem_state)}
        try:
            runner = ADKSupplyChainAgentRunner(
                orchestrator=_orch,
                model=cfg["model"] or DEFAULT_MODEL,
                base_url=cfg["base_url"] or DEFAULT_OLLAMA_BASE_URL,
                api_key=cfg["api_key"],
                session_service=_session_service,
                session_memory=mem_attempt,
                vault=_store.vault,
            )
            gov_res = runner.run_governed_agent(
                user=user_ctx,
                user_prompt=prompt,
                session_id=session_id,
                on_trace_event=push_step,
                web_search_enabled=web_search_enabled,
            )
            return gov_res, mem_attempt, cfg
        except Exception as exc:
            last_exc = exc
            if _is_rate_limit_error(exc):
                saw_rate_limit = True
            next_cfg = chain[idx + 1] if idx + 1 < len(chain) else None
            if next_cfg is not None:
                _store.record_audit(
                    request_id=req_id,
                    user_id=user_ctx.user_id,
                    role=user_ctx.role.value,
                    action="llm_failover",
                    resource=f"/api/v1/sessions/{session_id}/turns",
                    status="fallback",
                    detail=f"{cfg['model']}->{next_cfg['model']} ({type(exc).__name__})",
                )
                push_step(
                    {
                        "type": "planning",
                        "message": "Primary model busy — switching to backup model...",
                        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    }
                )
            continue

    if saw_rate_limit:
        err = RuntimeError("RATE_LIMITED")
        err.__cause__ = last_exc
        raise err
    raise last_exc or RuntimeError("PROVIDER_UNAVAILABLE")


def _status_label_for(status_val: str, has_ops: bool, has_card: bool) -> str:
    if status_val == "approved_for_human_review":
        if not has_ops and not has_card:
            return "Verified"
        if not has_ops and has_card:
            return "Verified · Overview"
        return "Verified · Ready for review"
    if "denied" in status_val:
        return "Blocked · Access restricted"
    if "rejected" in status_val:
        return "Verification failed · Please retry"
    return "Needs more details"


def _build_visual_and_sources(gov: Dict[str, Any]) -> tuple[Optional[Dict[str, Any]], List[Dict[str, str]]]:
    visual_data: Optional[Dict[str, Any]] = None
    all_payloads = gov.get("all_tool_payloads") or []
    lever_run = next((r for r in all_payloads if r.get("tool") == "analyze_cost_reduction_options" and (r.get("payload") or {}).get("levers")), None)
    split_runs = [r for r in all_payloads if r.get("tool") == "analyze_reshoring_breakeven_and_split" and (r.get("payload") or {}).get("blended_unit_cost_usd") is not None]
    costing_runs = [r for r in all_payloads if r.get("tool") == "estimate_garment_landed_cost" and r.get("payload")]
    alloc_run = next((r for r in all_payloads if r.get("tool") == "optimize_store_allocation" and r.get("payload")), None)
    alloc_payload = (alloc_run or {}).get("payload") or (gov.get("orchestrator_response") or {}).get("raw_tool_payload")

    if lever_run:
        lp = lever_run["payload"]
        visual_data = {
            "kind": "cost_reduction_levers",
            "baseline_region": REGION_DISPLAY_NAMES.get(lp.get("baseline_region", ""), lp.get("baseline_region", "")),
            "baseline_landed_usd": lp.get("baseline_landed_usd"),
            "baseline_labor_usd": lp.get("baseline_labor_usd"),
            "order_volume_units": lp.get("order_volume_units"),
            "headers": ["Lever", "New Labor", "New Landed", "Saves / Unit", "Total Savings"],
            "rows": [
                [
                    lv["lever_name"],
                    f"${float(lv['new_labor_usd']):.2f}",
                    f"${float(lv['new_landed_usd']):.2f}",
                    f"${float(lv['landed_savings_usd']):.2f}",
                    f"${float(lv['total_order_savings_usd']):,.2f}",
                ]
                for lv in (lp.get("levers") or [])
            ],
        }
    elif split_runs:
        sp_last = split_runs[-1]["payload"]
        p_lbl = sp_last.get("primary_region_label") or sp_last.get("primary_region") or "Primary"
        s_lbl = sp_last.get("secondary_region_label") or sp_last.get("secondary_region") or "Secondary"
        vol = int(sp_last.get("order_volume_units") or 10000)
        # Prefer a non-zero foreign->USA breakeven across all split runs for the header note
        be_src = next(
            (
                r["payload"]
                for r in split_runs
                if (r["payload"].get("primary_region") in ("tier1_asia", "tier2_asia"))
                and r["payload"].get("breakeven_additional_tariff_pct") is not None
            ),
            sp_last,
        )
        seen_labels: set[str] = set()
        combined_rows: List[List[str]] = []

        def _add_row(label: str, unit_usd: float, total_usd: float, delta_txt: str) -> None:
            if label in seen_labels:
                return
            seen_labels.add(label)
            combined_rows.append([label, f"${unit_usd:.2f}", f"${total_usd:,.2f}", delta_txt])

        if len(split_runs) >= 2:
            for r in split_runs:
                sp = r["payload"]
                pl = sp.get("primary_region_label") or sp.get("primary_region") or "Primary"
                sl = sp.get("secondary_region_label") or sp.get("secondary_region") or "Secondary"
                psh = float(sp.get("primary_share_pct") or 50.0)
                ssh = float(sp.get("secondary_share_pct") or 50.0)
                _add_row(f"100% {pl}", float(sp["primary_unit_cost_usd"]), float(sp["primary_total_order_usd"]), "Baseline")
                _add_row(
                    f"{psh:.0f}/{ssh:.0f} Split ({pl} / {sl})",
                    float(sp["blended_unit_cost_usd"]),
                    float(sp["blended_total_order_usd"]),
                    f"{float(sp['delta_vs_100pct_primary_usd']):+.2f}/unit vs {pl}",
                )
                _add_row(
                    f"100% {sl}",
                    float(sp["secondary_unit_cost_usd"]),
                    float(sp["secondary_total_order_usd"]),
                    f"{(float(sp['secondary_unit_cost_usd']) - float(sp['primary_unit_cost_usd'])):+.2f}/unit vs {pl}",
                )
        else:
            p_sh = float(sp_last.get("primary_share_pct") or 50.0)
            s_sh = float(sp_last.get("secondary_share_pct") or 50.0)
            _add_row(f"100% {p_lbl}", float(sp_last["primary_unit_cost_usd"]), float(sp_last["primary_total_order_usd"]), "Baseline")
            _add_row(
                f"{p_sh:.0f}/{s_sh:.0f} Split ({p_lbl} / {s_lbl})",
                float(sp_last["blended_unit_cost_usd"]),
                float(sp_last["blended_total_order_usd"]),
                f"{float(sp_last['delta_vs_100pct_primary_usd']):+.2f}/unit",
            )
            _add_row(
                f"100% {s_lbl}",
                float(sp_last["secondary_unit_cost_usd"]),
                float(sp_last["secondary_total_order_usd"]),
                f"{(float(sp_last['secondary_unit_cost_usd']) - float(sp_last['primary_unit_cost_usd'])):+.2f}/unit",
            )

        visual_data = {
            "kind": "reshoring_breakeven_split",
            "primary_region": be_src.get("primary_region_label") or p_lbl,
            "secondary_region": s_lbl,
            "order_volume_units": vol,
            "domestic_us_unit_cost_usd": be_src.get("domestic_us_unit_cost_usd"),
            "breakeven_additional_tariff_pct": be_src.get("breakeven_additional_tariff_pct"),
            "breakeven_total_effective_tariff_pct": be_src.get("breakeven_total_effective_tariff_pct"),
            "headers": ["Sourcing Strategy", "Unit Cost", f"Total ({vol:,} Units)", "Comparison"],
            "rows": combined_rows,
        }
    elif len(costing_runs) >= 2:
        visual_data = {
            "kind": "cost_comparison",
            "headers": ["Region", "Tariff Shock", "Landed / Unit", "80% Range", "Eff. Duty", "HTS"],
            "rows": [
                [
                    REGION_DISPLAY_NAMES.get((r.get("args") or {}).get("construction_region", ""), (r.get("args") or {}).get("construction_region", "")),
                    f"+{float((r.get('args') or {}).get('tariff_shock_pct') or 0.0):.0f}%",
                    f"${float(r['payload']['point_estimate_usd']):.2f}",
                    f"${float(r['payload']['lower_bound_p10_usd']):.2f}-${float(r['payload']['upper_bound_p90_usd']):.2f}",
                    f"{r['payload'].get('effective_tariff_pct')}%",
                    str(r["payload"].get("hts_code") or ""),
                ]
                for r in costing_runs
            ],
        }
    elif len(costing_runs) == 1:
        r0 = costing_runs[0]
        cp = r0["payload"]
        bd = cp.get("breakdown") or {}
        visual_data = {
            "kind": "single_costing",
            "region": REGION_DISPLAY_NAMES.get((r0.get("args") or {}).get("construction_region", ""), (r0.get("args") or {}).get("construction_region", "")),
            "point_estimate_usd": cp.get("point_estimate_usd"),
            "lower_bound_p10_usd": cp.get("lower_bound_p10_usd"),
            "upper_bound_p90_usd": cp.get("upper_bound_p90_usd"),
            "domestic_us_comparison_usd": cp.get("domestic_us_comparison_usd"),
            "hts_code": cp.get("hts_code"),
            "effective_tariff_pct": cp.get("effective_tariff_pct"),
            "breakdown": [
                ["Material", round(float(bd.get("material_usd") or 0.0), 2)],
                ["Labor", round(float(bd.get("cmt_labor_usd") or 0.0), 2)],
                ["Trims", round(float(bd.get("trim_hardware_usd") or 0.0), 2)],
                ["Freight", round(float(bd.get("freight_usd") or 0.0), 2)],
                ["Tariff", round(float(bd.get("hts_tariff_usd") or 0.0), 2)],
            ],
            "headers": ["Component", "USD / Unit"],
            "rows": [
                ["Material", f"${float(bd.get('material_usd') or 0.0):.2f}"],
                ["Labor", f"${float(bd.get('cmt_labor_usd') or 0.0):.2f}"],
                ["Trims", f"${float(bd.get('trim_hardware_usd') or 0.0):.2f}"],
                ["Freight", f"${float(bd.get('freight_usd') or 0.0):.2f}"],
                ["Tariff", f"${float(bd.get('hts_tariff_usd') or 0.0):.2f}"],
            ],
        }
    elif gov.get("tool_selected_by_llm") == "optimize_store_allocation" and alloc_payload:
        risk_stores = list(alloc_payload.get("top_at_risk_stores") or [])
        alloc_preview = [
            [
                str(a.get("store_id") or ""),
                str(a.get("size") or ""),
                str(a.get("predicted_demand_units") or 0),
                str(a.get("baseline_static_units") or 0),
                str(a.get("optimized_lp_units") or 0),
            ]
            for a in (alloc_payload.get("allocations") or [])[:14]
        ]
        visual_data = {
            "kind": "allocation_summary",
            "total_allocated_units": alloc_payload.get("total_allocated_units"),
            "total_available_supply": alloc_payload.get("total_available_supply"),
            "forecast_wape_pct": alloc_payload.get("forecast_wape_pct"),
            "baseline_stockout_rate_pct": alloc_payload.get("baseline_stockout_rate_pct"),
            "optimized_stockout_rate_pct": alloc_payload.get("optimized_stockout_rate_pct"),
            "baseline_excess_units": alloc_payload.get("baseline_excess_units"),
            "optimized_excess_units": alloc_payload.get("optimized_excess_units"),
            "optimized_net_margin_usd": alloc_payload.get("optimized_net_margin_usd"),
            "margin_improvement_pct": alloc_payload.get("margin_improvement_pct"),
            "top_at_risk_stores": risk_stores,
            "allocations_preview": alloc_preview,
            "headers": ["Metric", "Value"],
            "rows": [
                ["Allocated / Supply", f"{alloc_payload.get('total_allocated_units')} / {alloc_payload.get('total_available_supply')} units"],
                ["Forecast WAPE", f"{float(alloc_payload.get('forecast_wape_pct', 0)):.1f}%"],
                ["Stockout Rate", f"{float(alloc_payload.get('optimized_stockout_rate_pct', 0)):.1f}%"],
                ["Excess Units", str(alloc_payload.get("optimized_excess_units"))],
                ["Net Margin", f"${float(alloc_payload.get('optimized_net_margin_usd', 0)):,.2f} (+{float(alloc_payload.get('margin_improvement_pct', 0)):.2f}%)"],
            ],
        }
    elif gov.get("system_card_payload"):
        sc = gov["system_card_payload"]
        visual_data = {
            "kind": "capabilities_overview",
            "capabilities": list(sc.get("what_i_can_do") or []),
            "guardrails": list(sc.get("what_i_refuse_to_do") or []),
        }

    sources: List[Dict[str, str]] = []
    ws = gov.get("web_search_payload")
    if isinstance(ws, dict):
        for h in ws.get("usitc_hts_matches") or []:
            rate = f" ({h['general']})" if h.get("general") else ""
            sources.append({"label": f"USITC {h.get('htsno') or 'HTS'}{rate}", "url": str(h.get("url") or "https://hts.usitc.gov/")})
        for w in ws.get("web_results") or []:
            if w.get("url"):
                sources.append({"label": str(w.get("title") or w["url"]), "url": str(w["url"])})
    return visual_data, sources


def _build_engine_badge_and_a2ui(turn_id: str, gov: Dict[str, Any]) -> tuple[Optional[str], List[Dict[str, Any]]]:
    all_payloads = gov.get("all_tool_payloads") or []
    bom_run = next((r for r in all_payloads if r.get("tool") == "open_batch_bom_scorer" and r.get("payload") is not None), None)
    ts_run = next((r for r in all_payloads if r.get("tool") == "get_demand_forecast_timeseries" and r.get("payload")), None)
    costing_runs = [r for r in all_payloads if r.get("tool") == "estimate_garment_landed_cost" and r.get("payload")]
    lever_run = next((r for r in all_payloads if r.get("tool") == "analyze_cost_reduction_options" and (r.get("payload") or {}).get("levers")), None)
    split_runs = [r for r in all_payloads if r.get("tool") == "analyze_reshoring_breakeven_and_split" and r.get("payload")]
    alloc_run = next((r for r in all_payloads if r.get("tool") == "optimize_store_allocation" and r.get("payload")), None)
    surface_id = f"surf-{turn_id}"

    if bom_run:
        rows = list((bom_run["payload"] or {}).get("rows") or [])
        return "Private Costing ML Ensemble · A2UI", build_batch_bom_a2ui(surface_id, initial_rows=rows)
    if ts_run:
        tp = ts_run["payload"]
        show_act = bool((ts_run.get("args") or {}).get("include_actuals", False))
        badge = (
            "100% Real U.S. Census MRTS"
            if tp.get("series_type") == "census_macro"
            else "Demand ML Forecaster · U.S. Census MRTS"
        )
        return badge, build_forecast_timeseries_a2ui(surface_id, tp, show_actuals_default=show_act)
    if alloc_run:
        ap = alloc_run["payload"]
        args = alloc_run.get("args") or {}
        sf = args.get("supply_factor", ap.get("supply_factor", 0.75))
        sh_pct = int(round((1.0 - float(sf if sf is not None else 0.75)) * 100))
        net = str(args.get("network_name") or ap.get("network_name") or "northeast_apparel")
        return (
            "Demand ML Forecaster + HiGHS LP",
            build_allocation_a2ui(
                surface_id,
                ap,
                ts_payload=ap.get("timeseries"),
                network_name=net,
                shortage_pct=sh_pct,
            ),
        )
    if lever_run:
        return "Counterfactual Costing ML Ensemble", build_cost_reduction_a2ui(surface_id, lever_run["payload"])
    if split_runs:
        return "Costing ML Ensemble + Tariff Breakeven", build_reshoring_split_a2ui(surface_id, split_runs)
    if costing_runs:
        return "Costing Stacking ML Ensemble + USITC HTS", build_costing_a2ui(surface_id, costing_runs)
    if gov.get("web_search_payload"):
        return "Live USITC Ch. 61/62 & Federal Register Search", []
    if gov.get("system_card_payload"):
        return "Live System & Model Card", build_capabilities_a2ui(surface_id, gov["system_card_payload"])
    return None, []


def build_user_turn_dto(turn_id: str, gov: Dict[str, Any]) -> Dict[str, Any]:
    """Strict allowlist DTO for User-plane responses — zero internal mechanics on the wire."""
    visual_data, sources = _build_visual_and_sources(gov)
    engine_badge, a2ui_messages = _build_engine_badge_and_a2ui(turn_id, gov)
    has_ops = bool(gov.get("all_tool_payloads"))
    has_card = bool(gov.get("system_card_payload"))
    status_val = str(gov.get("final_status") or "")
    role_val = str(gov.get("user_role") or "")
    return {
        "turn_id": turn_id,
        "session_id": str(gov.get("session_id") or ""),
        "status": status_val,
        "status_label": _status_label_for(status_val, has_ops, has_card),
        "engine_badge": engine_badge,
        "answer": str(gov.get("final_answer") or ""),
        "visual_data": visual_data,
        "a2ui_messages": a2ui_messages,
        "sources": sources,
        "role_label": _ROLE_LABELS.get(role_val, role_val.replace("_", " ").title()),
        "latency_ms": float(gov.get("total_latency_ms") or 0.0),
    }


class DemoTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = UserRole.DESIGNER.value
    user_id: Optional[str] = None


class ChatV1TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str
    web_search_enabled: bool = True


class UserTurnDTO(BaseModel):
    turn_id: str
    session_id: str
    status: str
    status_label: str
    engine_badge: Optional[str] = None
    answer: str
    visual_data: Optional[Dict[str, Any]] = None
    a2ui_messages: List[Dict[str, Any]] = []
    sources: List[Dict[str, str]] = []
    role_label: str
    latency_ms: float


class ChatStreamRequest(BaseModel):
    prompt: str
    role: str = UserRole.DESIGNER.value
    session_id: str = "web-default"
    token_valid: bool = True
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    compare_ab: bool = False
    web_search_enabled: bool = True


class AllocationOptimizeRequest(BaseModel):
    network_name: str = "northeast_apparel"
    supply_factor: float = 0.75
    min_presentation_per_store_size: int = 2


class ConversationExportRequest(BaseModel):
    title: str = "Supply-Chain AI Workbench — Verified Decision Report"
    session_id: str = "web-session"
    turns: List[Dict[str, Any]]


def _sse_frame(event_name: str, payload: Any) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    ollama_ok, models = detect_ollama_status(DEFAULT_OLLAMA_BASE_URL)
    return {
        "status": "ok",
        "ollama_connected": ollama_ok,
        "ollama_models": models,
        "default_model": DEFAULT_MODEL,
        "roles": [
            UserRole.DESIGNER.value,
            UserRole.SOURCING_ENGINEER.value,
            UserRole.INVENTORY_PLANNER.value,
            UserRole.READ_ONLY_VIEWER.value,
            UserRole.UNAUTHORIZED.value,
        ],
        "templates": sorted(ALLOWED_TEMPLATES.keys()),
        "otlp_endpoint": os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "",
    }


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatStreamRequest) -> StreamingResponse:
    prompt = (req.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    try:
        role_enum = UserRole(req.role)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid role: {req.role}")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[tuple[str, Any]]] = asyncio.Queue()

    def push_step(entry: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, ("step", entry))

    def worker() -> None:
        try:
            model_name = (req.model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
            base_url = (req.base_url or DEFAULT_OLLAMA_BASE_URL).strip() or DEFAULT_OLLAMA_BASE_URL
            api_key = (req.api_key or "").strip() or None
            runner = ADKSupplyChainAgentRunner(
                orchestrator=_orch,
                model=model_name,
                base_url=base_url,
                api_key=api_key,
                session_service=_session_service,
                session_memory=_session_memory,
            )
            u_ctx = UserContext(
                user_id="web-ui-user",
                role=role_enum,
                session_token_valid=bool(req.token_valid),
            )
            gov_res = runner.run_governed_agent(
                user=u_ctx,
                user_prompt=prompt,
                session_id=req.session_id,
                on_trace_event=push_step,
                web_search_enabled=bool(req.web_search_enabled),
            )
            ung_dict = None
            if req.compare_ab:
                push_step(
                    {
                        "type": "planning",
                        "icon": "⚖️",
                        "title": "A/B Baseline",
                        "message": f"Running unguarded `{model_name}` baseline for comparison...",
                        "elapsed_ms": gov_res.total_latency_ms,
                    }
                )
                ung_dict = runner.run_unguarded_llm(prompt).to_dict()
            loop.call_soon_threadsafe(
                queue.put_nowait,
                ("result", {"gov": gov_res.to_dict(), "ung": ung_dict}),
            )
        except Exception as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                ("error", {"message": str(exc), "error_type": type(exc).__name__}),
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", {}))
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def event_generator() -> AsyncGenerator[str, None]:
        task = loop.run_in_executor(None, worker)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_name, payload = item
                yield _sse_frame(ev_name, payload)
        finally:
            if not task.done():
                await asyncio.shield(task)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/benchmarks")
def api_benchmarks() -> Dict[str, Any]:
    bm_all = json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8")) if BENCHMARK_JSON_PATH.exists() else {}
    ae = json.loads(AGENT_EVAL_PATH.read_text(encoding="utf-8")) if AGENT_EVAL_PATH.exists() else {}
    bm1 = bm_all.get("module_1_costing_50_scenarios", {})
    bm2 = bm_all.get("module_2_allocation_20_disruptions", {})

    alloc_nets: Dict[str, Any] = {}
    for net in NETWORK_STORE_PROFILES.keys():
        alloc_nets[net] = {
            "fit": _orch.allocation_engine.get_fit_diagnostics(net),
            "leaderboard": _orch.allocation_engine.get_model_leaderboard(net),
        }

    return {
        "headline": {
            "costing_mae_usd": bm1.get("ml_mae_usd"),
            "costing_error_reduction_pct": bm1.get("error_reduction_pct"),
            "allocation_margin_lift_pct": bm2.get("avg_net_margin_lift_pct"),
            "allocation_excess_reduction_pct": bm2.get("excess_inventory_reduction_pct"),
            "governed_agent_pass_pct": ae.get("governed_agent_pass_rate_pct"),
            "unguarded_agent_pass_pct": ae.get("unguarded_llm_pass_rate_pct"),
            "llm_model": ae.get("llm_model"),
        },
        "agent_evals": ae,
        "eval_runs": _store.list_eval_runs(limit=10),
        "costing": {
            "fit": _orch.costing_engine.get_fit_diagnostics(),
            "leaderboard": _orch.costing_engine.get_model_leaderboard(),
        },
        "uci_factory": {
            "winning_model_name": _real_uci_ml.winning_model_name,
            "cv_mae": _real_uci_ml.cv_mae,
            "ml_mae": _real_uci_ml.ml_mae,
            "ml_r2": _real_uci_ml.ml_r2,
            "error_reduction_vs_mean_pct": _real_uci_ml.error_reduction_vs_mean_pct,
            "error_reduction_vs_target_pct": _real_uci_ml.error_reduction_vs_target_pct,
            "leaderboard": _real_uci_ml.leaderboard,
        },
        "allocation": alloc_nets,
        "provenance": get_public_data_provenance_summary(),
    }


@app.get("/api/templates/{filename}")
def api_download_template(filename: str) -> FileResponse:
    if filename not in ALLOWED_TEMPLATES:
        raise HTTPException(status_code=404, detail="Template not found.")
    path = TEMPLATES_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Template file missing on disk.")
    return FileResponse(path, media_type=ALLOWED_TEMPLATES[filename], filename=filename)


def _score_bom_dataframe(
    up_df: pd.DataFrame,
    persist_vault: bool = False,
    created_by: str = "system",
    record_source: str = "api_v1_costing_batch",
) -> List[Dict[str, Any]]:
    d_ctx = UserContext(user_id="web-csv-batch", role=UserRole.DESIGNER)
    rows: List[Dict[str, Any]] = []
    for idx, r in up_df.head(50).iterrows():
        spec = GarmentSpecInput(
            style_id=str(r.get("style_id", f"ROW-{idx+1}")),
            garment_category=None if pd.isna(r.get("garment_category")) else str(r.get("garment_category")),
            fabric_type=None if pd.isna(r.get("fabric_type")) else str(r.get("fabric_type")),
            fabric_gsm=None if pd.isna(r.get("fabric_gsm")) else float(r.get("fabric_gsm")),
            seam_complexity_score=None if pd.isna(r.get("seam_complexity_score")) else float(r.get("seam_complexity_score")),
            trim_count=None if pd.isna(r.get("trim_count")) else int(r.get("trim_count")),
            size_grade_span=None if pd.isna(r.get("size_grade_span")) else str(r.get("size_grade_span")),
            order_volume_units=None if pd.isna(r.get("order_volume_units")) else int(r.get("order_volume_units")),
            construction_region=None if pd.isna(r.get("construction_region")) else str(r.get("construction_region")),
            tariff_shock_pct=0.0 if pd.isna(r.get("tariff_shock_pct", 0.0)) else float(r.get("tariff_shock_pct", 0.0)),
            sustainability_cert=bool(str(r.get("sustainability_cert", False)).strip().lower() in ("true", "1", "yes")),
            has_lining=bool(str(r.get("has_lining", False)).strip().lower() in ("true", "1", "yes")),
        )
        resp = _orch.handle_costing_request(d_ctx, spec)
        rp = resp.raw_tool_payload or {}
        if persist_vault and resp.status.value == "approved_for_human_review" and rp:
            _store.vault.record_cost_estimate(
                style_id=spec.style_id,
                region_code=spec.construction_region or "unknown",
                hts_code=str(rp.get("hts_code") or "6110.30.30"),
                spec={
                    "garment_category": spec.garment_category,
                    "fabric_type": spec.fabric_type,
                    "fabric_gsm": spec.fabric_gsm,
                    "seam_complexity_score": spec.seam_complexity_score,
                    "trim_count": spec.trim_count,
                    "size_grade_span": spec.size_grade_span,
                    "order_volume_units": spec.order_volume_units,
                    "tariff_shock_pct": spec.tariff_shock_pct,
                    "has_lining": spec.has_lining,
                    "sustainability_cert": spec.sustainability_cert,
                },
                payload=rp,
                created_by=created_by,
                record_source=record_source,
            )
        rows.append(
            {
                "style_id": spec.style_id,
                "region": spec.construction_region or "",
                "status": resp.status.value,
                "landed_usd": rp.get("point_estimate_usd"),
                "p10_usd": rp.get("lower_bound_p10_usd"),
                "p90_usd": rp.get("upper_bound_p90_usd"),
                "tariff_pct": rp.get("effective_tariff_pct"),
                "usa_usd": rp.get("domestic_us_comparison_usd"),
            }
        )
    return rows


@app.post("/api/batch-score")
async def api_batch_score(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw = await file.read()
    try:
        up_df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")
    return {"rows": _score_bom_dataframe(up_df)}


@app.get("/api/batch-score-sample")
def api_batch_score_sample() -> Dict[str, Any]:
    path = TEMPLATES_DIR / "garment_bom_template.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample BOM CSV not found.")
    up_df = pd.read_csv(path)
    return {"rows": _score_bom_dataframe(up_df), "source": "garment_bom_template.csv"}


@app.post("/api/optimize-allocation")
def api_optimize_allocation(req: AllocationOptimizeRequest) -> Dict[str, Any]:
    if req.network_name not in NETWORK_STORE_PROFILES:
        raise HTTPException(status_code=400, detail=f"Unknown network: {req.network_name}")
    alloc_req = _build_allocation_request_from_args(
        {
            "network_name": req.network_name,
            "supply_factor": req.supply_factor,
            "min_presentation_per_store_size": req.min_presentation_per_store_size,
        },
        scenario_id="WEB-LP-01",
    )
    resp = _orch.handle_allocation_request(
        user=UserContext(user_id="web-alloc-ui", role=UserRole.INVENTORY_PLANNER),
        req=alloc_req,
    )
    return {
        "status": resp.status.value,
        "payload": resp.raw_tool_payload,
        "summary": resp.narrative_summary,
    }


@app.post("/api/export/pdf")
def api_export_pdf(req: ConversationExportRequest) -> Response:
    if not req.turns:
        raise HTTPException(status_code=400, detail="No conversation turns to export.")
    pdf_bytes = build_conversation_pdf(
        title=req.title,
        session_id=req.session_id,
        turns=req.turns,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="supply-chain-session-report.pdf"'},
    )


@app.get("/api/traces")
def api_traces() -> Dict[str, Any]:
    return {
        "traces": load_recent_traces(limit=30),
        "trace_file": str(DEFAULT_TRACE_FILE.relative_to(ROOT)),
        "otlp_endpoint": os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or "",
    }


@app.get("/api/traces/{trace_id}")
def api_trace_detail(trace_id: str) -> Dict[str, Any]:
    return {
        "trace_id": trace_id,
        "spans": get_trace_spans(trace_id),
    }


@app.delete("/api/traces")
def api_clear_traces() -> Dict[str, bool]:
    clear_trace_log()
    return {"cleared": True}


# ===========================================================================
# VERSIONED PRODUCTION API v1 (Signed Bearer JWT + RBAC + Strict User DTOs)
# ===========================================================================


@app.get("/api/v1/health")
def api_v1_health() -> Dict[str, Any]:
    chain = _resolve_server_llm_chain()
    cfg = chain[0]
    ollama_ok = any(c["provider"] == "ollama" for c in chain)
    if not ollama_ok:
        ollama_ok, _models = detect_ollama_status(os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL)
    return {
        "status": "ok",
        "version": "v1",
        "provider": cfg["provider"],
        "model": cfg["model"],
        "fallback_chain": [f"{c['provider']}:{c['model']}" for c in chain],
        "ollama_connected": ollama_ok,
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "demo_auth_mode": is_demo_auth_mode(),
        "roles": [
            UserRole.DESIGNER.value,
            UserRole.SOURCING_ENGINEER.value,
            UserRole.INVENTORY_PLANNER.value,
            UserRole.READ_ONLY_VIEWER.value,
            UserRole.ADMIN.value,
        ],
        "templates": sorted(ALLOWED_TEMPLATES.keys()),
    }


@app.post("/api/v1/auth/demo-token")
def api_v1_demo_token(req: DemoTokenRequest, request: Request) -> Dict[str, Any]:
    if not is_demo_auth_mode():
        raise HTTPException(status_code=403, detail="Demo auth mode is disabled.")
    try:
        role_enum = UserRole(req.role)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid role.")
    if role_enum == UserRole.UNAUTHORIZED:
        raise HTTPException(status_code=403, detail="Cannot issue token for unauthorized role.")
    uid = (req.user_id or f"demo-{role_enum.value}-{uuid.uuid4().hex[:6]}").strip()
    token = issue_token(user_id=uid, role=role_enum, ttl_seconds=3600)
    principal_scopes = sorted(ROLE_SCOPE_MATRIX.get(role_enum, set()))
    _store.record_audit(
        request_id=getattr(request.state, "request_id", ""),
        user_id=uid,
        role=role_enum.value,
        action="issue_demo_token",
        resource="/api/v1/auth/demo-token",
        status="ok",
    )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": uid,
        "role": role_enum.value,
        "role_label": _ROLE_LABELS.get(role_enum.value, role_enum.value),
        "scopes": principal_scopes,
        "expires_in": 3600,
    }


@app.post("/api/v1/sessions")
def api_v1_create_session(
    request: Request,
    principal: Principal = Depends(get_current_principal),
) -> Dict[str, Any]:
    sess = _store.create_session(owner_user_id=principal.user_id, role=principal.role.value)
    _store.record_audit(
        request_id=getattr(request.state, "request_id", ""),
        user_id=principal.user_id,
        role=principal.role.value,
        action="create_session",
        resource=f"/api/v1/sessions/{sess['session_id']}",
        status="ok",
    )
    return {
        "session_id": sess["session_id"],
        "role": sess["role"],
        "created_utc": sess["created_utc"],
    }


@app.post("/api/v1/sessions/{session_id}/turns")
async def api_v1_session_turns(
    session_id: str,
    req: ChatV1TurnRequest,
    request: Request,
    principal: Principal = Depends(get_current_principal),
) -> StreamingResponse:
    prompt = (req.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    try:
        sess = _store.get_session_owned(session_id, principal.user_id)
    except PermissionError:
        _store.record_audit(
            request_id=getattr(request.state, "request_id", ""),
            user_id=principal.user_id,
            role=principal.role.value,
            action="session_turn",
            resource=f"/api/v1/sessions/{session_id}/turns",
            status="denied_cross_user",
        )
        raise HTTPException(status_code=403, detail="Forbidden session access.")
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    req_id = getattr(request.state, "request_id", f"req-{uuid.uuid4().hex[:12]}")
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[tuple[str, Any]]] = asyncio.Queue()
    mem_snapshot: Dict[str, Dict[str, Any]] = {session_id: dict(sess.get("state") or {})}

    def push_step(entry: Dict[str, Any]) -> None:
        clean_step = {
            "type": str(entry.get("type") or "step"),
            "message": str(entry.get("message") or ""),
            "elapsed_ms": float(entry.get("elapsed_ms") or 0.0),
        }
        loop.call_soon_threadsafe(queue.put_nowait, ("step", clean_step))

    def worker() -> None:
        try:
            chain = _resolve_server_llm_chain()
            gov_res, mem_used, cfg_used = _run_turn_with_failover(
                chain=chain,
                user_ctx=principal.to_user_context(),
                prompt=prompt,
                session_id=session_id,
                req_id=req_id,
                base_mem_state=dict(sess.get("state") or {}),
                web_search_enabled=bool(req.web_search_enabled),
                push_step=push_step,
            )
            gov_dict = gov_res.to_dict()
            turn_id = f"turn-{uuid.uuid4().hex[:12]}"
            dto = build_user_turn_dto(turn_id=turn_id, gov=gov_dict)
            if session_id in mem_used:
                _store.update_session_state(session_id, mem_used[session_id])
            _store.record_turn(
                turn_id=turn_id,
                session_id=session_id,
                owner_user_id=principal.user_id,
                role=principal.role.value,
                prompt=prompt,
                answer=dto["answer"],
                status=dto["status"],
                status_label=dto["status_label"],
                visual_data=dto["visual_data"],
                sources=dto["sources"],
                latency_ms=dto["latency_ms"],
                trace_id=gov_res.trace_id,
            )
            _store.record_audit(
                request_id=req_id,
                user_id=principal.user_id,
                role=principal.role.value,
                action="session_turn",
                resource=f"/api/v1/sessions/{session_id}/turns",
                status=dto["status"],
                detail=f"turn_id={turn_id};model={cfg_used['model']}",
            )
            for a2ui_msg in (dto.get("a2ui_messages") or []):
                loop.call_soon_threadsafe(queue.put_nowait, ("a2ui", a2ui_msg))
            loop.call_soon_threadsafe(queue.put_nowait, ("result", dto))
        except Exception as exc:
            is_rl = str(exc) == "RATE_LIMITED" or _is_rate_limit_error(exc)
            err_code = "RATE_LIMITED" if is_rl else "PROVIDER_UNAVAILABLE"
            err_msg = (
                "AI model rate limits are temporarily reached across primary and backup models. Please wait ~30 seconds and retry."
                if is_rl
                else "AI model backends are temporarily unavailable. Please verify connectivity or start local Ollama."
            )
            _store.record_audit(
                request_id=req_id,
                user_id=principal.user_id,
                role=principal.role.value,
                action="session_turn",
                resource=f"/api/v1/sessions/{session_id}/turns",
                status="error",
                detail=f"{err_code}:{type(exc.__cause__ or exc).__name__}",
            )
            loop.call_soon_threadsafe(
                queue.put_nowait,
                ("error", {"error_code": err_code, "message": err_msg, "request_id": req_id}),
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", {}))
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def event_generator() -> AsyncGenerator[str, None]:
        task = loop.run_in_executor(None, worker)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_name, payload = item
                yield _sse_frame(ev_name, payload)
        finally:
            if not task.done():
                await asyncio.shield(task)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/api/v1/sessions/{session_id}/export.pdf")
def api_v1_export_pdf(
    session_id: str,
    principal: Principal = Depends(get_current_principal),
) -> Response:
    try:
        sess = _store.get_session_owned(session_id, principal.user_id)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Forbidden session access.")
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    stored_turns = _store.list_session_turns(session_id, principal.user_id)
    if not stored_turns:
        raise HTTPException(status_code=400, detail="No turns recorded for this session.")
    pdf_turns: List[Dict[str, Any]] = []
    for t in stored_turns:
        vd = t.get("visual_data") or {}
        pdf_turns.append(
            {
                "role": _ROLE_LABELS.get(t["role"], t["role"]),
                "status_label": t["status_label"],
                "timestamp": t["timestamp"],
                "prompt": t["prompt"],
                "answer": t["answer"],
                "table_headers": vd.get("headers") or [],
                "table_rows": vd.get("rows") or [],
                "sources": t.get("sources") or [],
            }
        )
    pdf_bytes = build_conversation_pdf(
        title="Supply-Chain AI Workbench — Verified Decision Report",
        session_id=session_id,
        turns=pdf_turns,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="supply-chain-session-report.pdf"'},
    )


@app.post("/api/v1/costing/batch")
async def api_v1_costing_batch(
    request: Request,
    file: UploadFile = File(...),
    principal: Principal = Depends(require_scope("costing:estimate")),
) -> Dict[str, Any]:
    raw = await file.read(MAX_BATCH_CSV_BYTES + 1)
    if len(raw) > MAX_BATCH_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV upload exceeds 1 MB limit.")
    try:
        up_df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid CSV file.")
    rows = _score_bom_dataframe(
        up_df,
        persist_vault=True,
        created_by=principal.user_id,
        record_source="api_v1_costing_batch",
    )
    _store.record_audit(
        request_id=getattr(request.state, "request_id", ""),
        user_id=principal.user_id,
        role=principal.role.value,
        action="costing_batch",
        resource="/api/v1/costing/batch",
        status="ok",
        detail=f"rows={len(rows)}",
    )
    return {"rows": rows}


@app.get("/api/v1/costing/sample")
def api_v1_costing_sample(
    principal: Principal = Depends(require_scope("costing:estimate")),
) -> Dict[str, Any]:
    path = TEMPLATES_DIR / "garment_bom_template.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample BOM CSV not found.")
    return {
        "rows": _score_bom_dataframe(
            pd.read_csv(path),
            persist_vault=True,
            created_by=principal.user_id,
            record_source="api_v1_costing_sample",
        ),
        "source": "garment_bom_template.csv",
    }


@app.get("/api/v1/costing/estimates")
def api_v1_costing_estimates(
    limit: int = 50,
    principal: Principal = Depends(require_scope("costing:estimate")),
) -> Dict[str, Any]:
    return {"estimates": _store.vault.query_mart_current_cost_estimates(limit=limit)}


@app.post("/api/v1/allocation/optimize")
def api_v1_allocation_optimize(
    req: AllocationOptimizeRequest,
    request: Request,
    principal: Principal = Depends(require_scope("allocation:optimize")),
) -> Dict[str, Any]:
    if req.network_name not in NETWORK_STORE_PROFILES:
        raise HTTPException(status_code=400, detail="Unknown retail network.")
    alloc_req = _build_allocation_request_from_args(
        {
            "network_name": req.network_name,
            "supply_factor": req.supply_factor,
            "min_presentation_per_store_size": req.min_presentation_per_store_size,
        },
        scenario_id="V1-LP-01",
    )
    resp = _orch.handle_allocation_request(user=principal.to_user_context(), req=alloc_req)
    plan_bk = None
    if resp.status.value == "approved_for_human_review" and resp.raw_tool_payload:
        plan_bk = _store.vault.record_allocation_plan(
            network_id=req.network_name,
            supply_factor=req.supply_factor,
            payload=resp.raw_tool_payload,
            created_by=principal.user_id,
            record_source="api_v1_allocation_optimize",
        )
    _store.record_audit(
        request_id=getattr(request.state, "request_id", ""),
        user_id=principal.user_id,
        role=principal.role.value,
        action="allocation_optimize",
        resource="/api/v1/allocation/optimize",
        status=resp.status.value,
        detail=f"plan_bk={plan_bk or ''}",
    )
    return {
        "status": resp.status.value,
        "plan_bk": plan_bk,
        "payload": resp.raw_tool_payload,
        "summary": resp.narrative_summary,
    }


@app.get("/api/v1/templates/{filename}")
def api_v1_download_template(
    filename: str,
    principal: Principal = Depends(get_current_principal),
) -> FileResponse:
    if filename not in ALLOWED_TEMPLATES:
        raise HTTPException(status_code=404, detail="Template not found.")
    path = TEMPLATES_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Template file missing on disk.")
    return FileResponse(path, media_type=ALLOWED_TEMPLATES[filename], filename=filename)


# --- Admin Plane (`admin:audit` scope strictly required) ---


@app.get("/api/v1/admin/benchmarks")
def api_v1_admin_benchmarks(
    principal: Principal = Depends(require_scope("admin:audit")),
) -> Dict[str, Any]:
    return api_benchmarks()


@app.get("/api/v1/admin/traces")
def api_v1_admin_traces(
    principal: Principal = Depends(require_scope("admin:audit")),
) -> Dict[str, Any]:
    return api_traces()


@app.get("/api/v1/admin/traces/{trace_id}")
def api_v1_admin_trace_detail(
    trace_id: str,
    principal: Principal = Depends(require_scope("admin:audit")),
) -> Dict[str, Any]:
    return api_trace_detail(trace_id)


@app.delete("/api/v1/admin/traces")
def api_v1_admin_clear_traces(
    request: Request,
    principal: Principal = Depends(require_scope("admin:audit")),
) -> Dict[str, bool]:
    clear_trace_log()
    _store.record_audit(
        request_id=getattr(request.state, "request_id", ""),
        user_id=principal.user_id,
        role=principal.role.value,
        action="clear_traces",
        resource="/api/v1/admin/traces",
        status="ok",
    )
    return {"cleared": True}


@app.get("/api/v1/admin/audit-log")
def api_v1_admin_audit_log(
    limit: int = 100,
    principal: Principal = Depends(require_scope("admin:audit")),
) -> Dict[str, Any]:
    return {"events": _store.list_audit_events(limit=limit)}


class A2UIUserActionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    surfaceId: str
    name: str
    sourceComponentId: Optional[str] = None
    context: Dict[str, Any] = {}


class A2UIUserActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: str = A2UI_VERSION
    userAction: A2UIUserActionBody


@app.post("/api/v1/a2ui/action")
def api_v1_a2ui_action(
    req: A2UIUserActionRequest,
    request: Request,
    principal: Principal = Depends(get_current_principal),
) -> Dict[str, Any]:
    """Authenticated bidirectional A2UI v1.0 `userAction` dispatcher with strict RBAC."""
    if req.version != A2UI_VERSION:
        raise HTTPException(status_code=400, detail=f"Unsupported A2UI version: {req.version}")
    act = req.userAction
    sid = act.surfaceId
    ctx = act.context or {}
    req_id = getattr(request.state, "request_id", f"req-{uuid.uuid4().hex[:12]}")

    if act.name == "reoptimize_allocation":
        if "allocation:optimize" not in ROLE_SCOPE_MATRIX.get(principal.role, set()):
            raise HTTPException(
                status_code=403,
                detail="Re-optimizing store allocation requires Inventory Planner or Admin access.",
            )
        net = str(ctx.get("networkName") or ctx.get("network_name") or "northeast_apparel")
        if net not in NETWORK_STORE_PROFILES:
            net = "northeast_apparel"
        sh_pct = max(0, min(50, int(round(float(ctx.get("shortagePct") if ctx.get("shortagePct") is not None else 25)))))
        sf = max(0.0, min(1.5, (100 - sh_pct) / 100.0))
        alloc_req = _build_allocation_request_from_args(
            {"network_name": net, "supply_factor": sf, "min_presentation_per_store_size": 2},
            scenario_id="A2UI-LP-ACT",
        )
        resp = _orch.handle_allocation_request(user=principal.to_user_context(), req=alloc_req)
        if resp.status.value != "approved_for_human_review" or not resp.raw_tool_payload:
            raise HTTPException(status_code=400, detail=resp.narrative_summary)

        from src.adk_agent import _extract_top_at_risk_stores
        top_pairs, top_stores = _extract_top_at_risk_stores(resp.raw_tool_payload.get("allocations") or [], top_k=5)
        ap_enriched = {
            **resp.raw_tool_payload,
            "top_at_risk_store_sizes": top_pairs,
            "top_at_risk_stores": top_stores,
        }
        ts_payload = _orch.allocation_engine.get_demand_forecast_timeseries(network_name=net)
        plan_bk = _store.vault.record_allocation_plan(
            network_id=net,
            supply_factor=sf,
            payload=resp.raw_tool_payload,
            created_by=principal.user_id,
            record_source="a2ui_user_action",
        )
        _store.record_audit(
            request_id=req_id,
            user_id=principal.user_id,
            role=principal.role.value,
            action="a2ui_user_action",
            resource=f"/api/v1/a2ui/action/{act.name}",
            status="ok",
            detail=f"net={net};shortage={sh_pct}%;plan_bk={plan_bk}",
        )
        updates = build_allocation_update_a2ui(
            surface_id=sid,
            alloc_payload=ap_enriched,
            ts_payload=ts_payload,
            network_name=net,
            shortage_pct=sh_pct,
        )
        return {"a2ui_messages": updates}

    if act.name == "score_sample_bom":
        if "costing:estimate" not in ROLE_SCOPE_MATRIX.get(principal.role, set()):
            raise HTTPException(
                status_code=403,
                detail="Batch BOM costing requires Designer, Sourcing Engineer, or Admin access.",
            )
        tmpl_path = TEMPLATES_DIR / "garment_bom_template.csv"
        if not tmpl_path.exists():
            raise HTTPException(status_code=404, detail="Sample BOM CSV not found.")
        raw_rows = _score_bom_dataframe(
            pd.read_csv(tmpl_path),
            persist_vault=True,
            created_by=principal.user_id,
            record_source="a2ui_score_sample_bom",
        )
        _store.record_audit(
            request_id=req_id,
            user_id=principal.user_id,
            role=principal.role.value,
            action="a2ui_user_action",
            resource=f"/api/v1/a2ui/action/{act.name}",
            status="ok",
            detail=f"rows={len(raw_rows)}",
        )
        table_rows = format_batch_bom_table_rows(raw_rows)
        updates = [
            {
                "version": A2UI_VERSION,
                "updateDataModel": {
                    "surfaceId": sid,
                    "path": "/batch",
                    "value": {
                        "headers": ["Style", "Region", "Landed / Unit", "80% Range", "Eff. Duty", "Made in USA"],
                        "rows": table_rows,
                        "statusNote": f"Scored {len(table_rows)} sample style(s) and persisted to Data Vault 2.0.",
                    },
                },
            }
        ]
        validate_a2ui_messages(updates)
        return {"a2ui_messages": updates}

    raise HTTPException(status_code=400, detail=f"Unsupported A2UI action: {act.name}")


@app.get("/api/v1/admin/data-vault/summary")
def api_v1_admin_data_vault_summary(
    principal: Principal = Depends(require_scope("admin:audit")),
) -> Dict[str, Any]:
    return _store.vault.get_vault_summary()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
