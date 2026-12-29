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
