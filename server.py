"""FastAPI + SSE Backend for the Supply-Chain AI Workbench.

Serves a minimalist modern web UI (`web/`) with real-time Server-Sent Events (SSE)
streaming the Google ADK agent's live Thinking Process, tool invocations, observations,
and Critic verification alongside Benchmarks, Reusable Templates, and OpenTelemetry Traces.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.adk.sessions import InMemorySessionService
from pydantic import BaseModel

from data.public_data_loader import get_public_data_provenance_summary
from data.synthetic_retail_network import NETWORK_STORE_PROFILES
from src.adk_agent import (
    ADKSupplyChainAgentRunner,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    _build_allocation_request_from_args,
    detect_ollama_status,
)
from src.allocation_engine import RetailAllocationEngine
from src.costing_engine import GarmentCostingEngine
from src.pdf_export import build_conversation_pdf
from src.factory_efficiency_model import train_real_uci_factory_model
from src.otel_tracing import (
    DEFAULT_TRACE_FILE,
    clear_trace_log,
    get_trace_spans,
    load_recent_traces,
    setup_otel_tracing,
)
from src.router_validator import SupplyChainOrchestrator
from src.schemas import GarmentSpecInput, UserContext, UserRole

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
TEMPLATES_DIR = ROOT / "templates"
AGENT_EVAL_PATH = ROOT / "docs" / "agent_eval_results.json"
BENCHMARK_JSON_PATH = ROOT / "docs" / "benchmark_metrics.json"

ALLOWED_TEMPLATES = {
    "garment_bom_template.csv": "text/csv",
    "store_size_allocation_template.csv": "text/csv",
    "rbac_governance_policy.yaml": "application/x-yaml",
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


def _score_bom_dataframe(up_df: pd.DataFrame) -> List[Dict[str, Any]]:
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


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
