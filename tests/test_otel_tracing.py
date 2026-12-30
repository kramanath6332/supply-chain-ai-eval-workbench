"""Unit & integration tests for real OpenTelemetry tracing (`src/otel_tracing.py`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from opentelemetry.trace import Status, StatusCode

from src.adk_agent import ADKSupplyChainAgentRunner
from src.allocation_engine import RetailAllocationEngine
from src.costing_engine import GarmentCostingEngine
from src.otel_tracing import (
    DEFAULT_TRACE_FILE,
    JsonlSpanExporter,
    clear_trace_log,
    get_jsonl_exporter,
    get_trace_spans,
    get_tracer,
    load_recent_traces,
    setup_otel_tracing,
)
from src.router_validator import SupplyChainOrchestrator
from src.schemas import DecisionStatus, UserContext, UserRole


@pytest.fixture
def isolated_trace_file(tmp_path: Path):
    """Redirect the singleton JsonlSpanExporter to a temp JSONL file and restore afterward."""
    tmp_file = tmp_path / "traces.jsonl"
    setup_otel_tracing(trace_file=tmp_file)
    exporter = get_jsonl_exporter()
    assert exporter is not None
    exporter.set_trace_file(tmp_file)
    try:
        yield tmp_file
    finally:
        exporter.set_trace_file(DEFAULT_TRACE_FILE)


def test_jsonl_exporter_parent_child_hierarchy_and_depth(isolated_trace_file: Path):
    tracer = get_tracer("test.otel")
    with tracer.start_as_current_span("parent_op") as parent:
        parent.set_attribute("gen_ai.request.model", "qwen2.5:3b")
        trace_id = format(parent.get_span_context().trace_id, "032x")
        with tracer.start_as_current_span("call_llm") as child:
            child.set_attribute("gen_ai.usage.input_tokens", 120)
            child.set_attribute("gen_ai.usage.output_tokens", 35)
            with tracer.start_as_current_span("execute_tool_costing") as grand:
                grand.set_attribute("gen_ai.tool.name", "estimate_garment_landed_cost")

    assert isolated_trace_file.exists()
    lines = [json.loads(line) for line in isolated_trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3

    spans = get_trace_spans(trace_id, trace_file=isolated_trace_file)
    assert len(spans) == 3
    by_name = {s["name"]: s for s in spans}
    assert by_name["parent_op"]["depth"] == 0
    assert by_name["parent_op"]["parent_span_id"] is None
    assert by_name["call_llm"]["depth"] == 1
    assert by_name["call_llm"]["parent_span_id"] == by_name["parent_op"]["span_id"]
    assert by_name["execute_tool_costing"]["depth"] == 2
    assert by_name["execute_tool_costing"]["parent_span_id"] == by_name["call_llm"]["span_id"]
    assert all(s["offset_ms"] >= 0 for s in spans)

    recent = load_recent_traces(limit=10, trace_file=isolated_trace_file)
    assert len(recent) == 1
    assert recent[0]["trace_id"] == trace_id
    assert recent[0]["llm_calls"] == 1
    assert recent[0]["tool_calls"] == 1
    assert recent[0]["input_tokens"] == 120
    assert recent[0]["output_tokens"] == 35
    assert recent[0]["error_count"] == 0

    clear_trace_log(isolated_trace_file)
    assert load_recent_traces(limit=10, trace_file=isolated_trace_file) == []


def test_exception_event_and_stacktrace_recorded(isolated_trace_file: Path):
    tracer = get_tracer("test.otel.err")
    with tracer.start_as_current_span("failing_span") as span:
        trace_id = format(span.get_span_context().trace_id, "032x")
        try:
            raise ValueError("Simulated tool boom")
        except ValueError as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))

    spans = get_trace_spans(trace_id, trace_file=isolated_trace_file)
    assert len(spans) == 1
    assert spans[0]["status_code"] == "ERROR"
    exc_events = [e for e in spans[0]["events"] if e["name"] == "exception"]
    assert len(exc_events) == 1
    assert exc_events[0]["attributes"]["exception.type"] == "ValueError"
    assert "Simulated tool boom" in exc_events[0]["attributes"]["exception.message"]
    assert "Traceback" in exc_events[0]["attributes"]["exception.stacktrace"]

    recent = load_recent_traces(trace_file=isolated_trace_file)
    assert recent[0]["error_count"] == 1


def test_adk_blocked_turn_emits_linked_otel_spans(isolated_trace_file: Path):
    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    runner = ADKSupplyChainAgentRunner(orch)
    res = runner.run_governed_agent(
        user=UserContext(user_id="test-unauth", role=UserRole.UNAUTHORIZED, session_token_valid=True),
        user_prompt="Estimate landed cost for 10,000 hoodies",
    )
    assert res.final_status == DecisionStatus.DENIED_PERMISSION.value
    assert len(res.trace_id) == 32
    assert res.otel_span_count >= 2

    spans = get_trace_spans(res.trace_id, trace_file=isolated_trace_file)
    names = {s["name"] for s in spans}
    assert "supply_chain.agent_turn" in names
    assert "zero_trust_security_gate" in names
    assert all(s["trace_id"] == res.trace_id for s in spans)

    gate_span = next(s for s in spans if s["name"] == "zero_trust_security_gate")
    assert gate_span["attributes"]["security.decision"] == "BLOCKED"


def test_multi_tool_union_critic_validation():
    from src.adk_agent import _validate_multi_tool_narrative

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    from src.schemas import GarmentSpecInput

    user = UserContext(user_id="t-multi", role=UserRole.DESIGNER, session_token_valid=True)
    r_asia = orch.handle_costing_request(
        user,
        GarmentSpecInput(
            style_id="S1", garment_category="fleece_hoodie", fabric_type="recycled_poly_fleece",
            fabric_gsm=320.0, seam_complexity_score=3.0, trim_count=5, size_grade_span="standard_xs_xl",
            order_volume_units=10000, construction_region="tier1_asia", tariff_shock_pct=25.0,
        ),
    )
    r_latam = orch.handle_costing_request(
        user,
        GarmentSpecInput(
            style_id="S2", garment_category="fleece_hoodie", fabric_type="recycled_poly_fleece",
            fabric_gsm=320.0, seam_complexity_score=3.0, trim_count=5, size_grade_span="standard_xs_xl",
            order_volume_units=10000, construction_region="near_shore_latam", tariff_shock_pct=10.0,
        ),
    )
    p1 = r_asia.raw_tool_payload["point_estimate_usd"]
    p2 = r_latam.raw_tool_payload["point_estimate_usd"]
    approved_runs = [
        {"tool": "estimate_garment_landed_cost", "args": {"construction_region": "tier1_asia"}, "payload": r_asia.raw_tool_payload},
        {"tool": "estimate_garment_landed_cost", "args": {"construction_region": "near_shore_latam"}, "payload": r_latam.raw_tool_payload},
    ]
    good_text = f"tier1_asia costs ${p1:.2f} vs near_shore_latam at ${p2:.2f} (a ${abs(p1 - p2):.2f} difference)."
    ok, failures = _validate_multi_tool_narrative(orch, good_text, approved_runs)
    assert ok, f"Expected multi-tool valid prose to pass, got: {failures}"

    bad_text = f"tier1_asia costs ${p1:.2f} vs near_shore_latam at $999.99."
    ok_bad, failures_bad = _validate_multi_tool_narrative(orch, bad_text, approved_runs)
    assert not ok_bad and any("999.99" in f for f in failures_bad)


def test_critic_conversational_pass_not_mislabeled_missing_inputs(isolated_trace_file: Path):
    import asyncio
    from types import SimpleNamespace
    from google.adk.agents.invocation_context import InvocationContext
    from src.adk_agent import IndependentNumericalCriticAgent

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    bus = {
        "halted": False,
        "all_tool_runs": [],
        "system_card_payload": None,
        "last_tool_name": None,
        "draft_answer": "A model card documents what data an AI system uses, its limits, and its safety guardrails.",
        "stages": [],
        "activity_log": [],
        "t0": 0.0,
    }
    critic = IndependentNumericalCriticAgent(orch=orch, bus=bus, max_iterations=3)
    fake_ctx = SimpleNamespace(invocation_id="inv-conv-1")

    async def _run():
        async for _ in critic._run_async_impl(fake_ctx):
            pass

    asyncio.run(_run())
    assert bus["last_status"] == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
    assert bus["final_answer"] == bus["draft_answer"]

