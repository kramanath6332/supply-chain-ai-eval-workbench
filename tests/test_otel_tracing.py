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
    good_text = f"Asia costs ${p1:.2f} vs Latin America at ${p2:.2f} (a ${abs(p1 - p2):.2f} difference)."
    ok, failures = _validate_multi_tool_narrative(orch, good_text, approved_runs)
    assert ok, f"Expected multi-tool valid prose to pass, got: {failures}"

    bad_jargon = f"tier1_asia costs ${p1:.2f} vs near_shore_latam at ${p2:.2f}."
    ok_j, failures_j = _validate_multi_tool_narrative(orch, bad_jargon, approved_runs)
    assert not ok_j and any("internal system or tool terminology" in f for f in failures_j)

    bad_text = f"Asia costs ${p1:.2f} vs Latin America at $999.99."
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


def test_plain_english_normalization():
    from src.adk_agent import _normalize_category, _normalize_fabric, _normalize_region

    assert _normalize_region("Latin America") == "near_shore_latam"
    assert _normalize_region("Made in USA") == "domestic_us"
    assert _normalize_region("Asia") == "tier1_asia"
    assert _normalize_region("Bangladesh") == "tier2_asia"
    assert _normalize_category("fleece hoodie") == "fleece_hoodie"
    assert _normalize_category("woven cotton shirt") == "woven_shirt"
    assert _normalize_fabric("heavyweight fleece") == "recycled_poly_fleece"


def test_session_memory_critic_pass_and_drift_check(isolated_trace_file: Path):
    import asyncio
    from types import SimpleNamespace
    from src.adk_agent import IndependentNumericalCriticAgent
    from src.schemas import GarmentSpecInput

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    user = UserContext(user_id="t-mem", role=UserRole.DESIGNER, session_token_valid=True)
    r_latam = orch.handle_costing_request(
        user,
        GarmentSpecInput(
            style_id="S1", garment_category="fleece_hoodie", fabric_type="recycled_poly_fleece",
            fabric_gsm=320.0, seam_complexity_score=3.0, trim_count=5, size_grade_span="standard_xs_xl",
            order_volume_units=10000, construction_region="near_shore_latam", tariff_shock_pct=10.0,
        ),
    )
    pt = r_latam.raw_tool_payload["point_estimate_usd"]
    bus = {
        "halted": False,
        "all_tool_runs": [],
        "prior_verified_runs": [
            {"tool": "estimate_garment_landed_cost", "args": {"construction_region": "near_shore_latam"}, "payload": r_latam.raw_tool_payload}
        ],
        "system_card_payload": None,
        "last_tool_name": None,
        "draft_answer": f"You are approving the Latin America sourcing option at ${pt:.2f} per unit.",
        "stages": [],
        "activity_log": [],
        "t0": 0.0,
    }
    critic = IndependentNumericalCriticAgent(orch=orch, bus=bus, max_iterations=3)

    async def _run():
        async for _ in critic._run_async_impl(SimpleNamespace(invocation_id="inv-mem-1")):
            pass

    asyncio.run(_run())
    assert bus["last_status"] == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
    assert not bus.get("hallucination_caught")
    assert bus["critic_iterations"] == 1


def test_cost_reduction_levers_validator_whitelist():
    from src.adk_agent import _validate_multi_tool_narrative

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    lever_payload = {
        "baseline_landed_usd": 21.92,
        "baseline_labor_usd": 4.80,
        "levers": [
            {
                "lever_name": "Simplify stitch & seam construction",
                "new_labor_usd": 3.40,
                "new_landed_usd": 20.12,
                "labor_savings_usd": 1.40,
                "landed_savings_usd": 1.80,
                "total_order_savings_usd": 18000.0,
            }
        ],
    }
    approved_runs = [{"tool": "analyze_cost_reduction_options", "args": {"focus": "labor"}, "payload": lever_payload}]
    ok, failures = _validate_multi_tool_narrative(
        orch,
        "Simplifying stitch construction lowers labor from $4.80 to $3.40 and landed cost to $20.12, saving $1.80 per unit ($18,000.00 total).",
        approved_runs,
    )
    assert ok, f"Expected valid levers summary to pass, got: {failures}"
    ok_bad, _ = _validate_multi_tool_narrative(orch, "Saves $999.99 per unit.", approved_runs)
    assert not ok_bad


def test_multi_tool_ranking_mismatch_caught():
    from src.adk_agent import _build_compact_critic_json, _validate_multi_tool_narrative
    from src.schemas import GarmentSpecInput

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    user = UserContext(user_id="t-rank", role=UserRole.DESIGNER, session_token_valid=True)
    specs = [
        ("tier1_asia", 25.0),
        ("near_shore_latam", 10.0),
        ("domestic_us", 0.0),
    ]
    approved_runs = []
    for reg, shock in specs:
        r = orch.handle_costing_request(
            user,
            GarmentSpecInput(
                style_id=f"RANK-{reg}",
                garment_category="fleece_hoodie",
                fabric_type="recycled_poly_fleece",
                fabric_gsm=320.0,
                seam_complexity_score=3.0,
                trim_count=5,
                size_grade_span="standard_xs_xl",
                order_volume_units=10000,
                construction_region=reg,
                tariff_shock_pct=shock,
            ),
        )
        approved_runs.append(
            {"tool": "estimate_garment_landed_cost", "args": {"construction_region": reg, "tariff_shock_pct": shock}, "payload": r.raw_tool_payload}
        )

    p_asia = approved_runs[0]["payload"]["point_estimate_usd"]
    p_latam = approved_runs[1]["payload"]["point_estimate_usd"]
    p_us = approved_runs[2]["payload"]["point_estimate_usd"]
    assert p_latam < p_us and p_latam < p_asia

    compact = _build_compact_critic_json(approved_runs)
    by_reg = {c["region"]: c for c in compact}
    assert by_reg["near_shore_latam"]["is_lowest_cost"] is True
    assert by_reg["domestic_us"]["is_lowest_cost"] is False
    assert by_reg["tier1_asia"]["is_lowest_cost"] is False
    assert by_reg["near_shore_latam"]["region_display"] == "Latin America"

    wrong_rank = (
        f"Asia is ${p_asia:.2f}, Latin America is ${p_latam:.2f}, and Made in USA is ${p_us:.2f}. "
        f"The lowest cost is in Made in USA."
    )
    ok_bad, failures_bad = _validate_multi_tool_narrative(orch, wrong_rank, approved_runs)
    assert not ok_bad
    assert any("Ranking mismatch" in f for f in failures_bad)

    bullet_wrong = (
        f"- **Asia (+25% tariff)**: ${p_asia:.2f}. This is the highest cost.\n"
        f"- **Latin America (+10% tariff)**: ${p_latam:.2f}. This is the second lowest cost.\n"
        f"- **Made in USA**: ${p_us:.2f}. This is the lowest cost.\n\n"
        f"The lowest-cost option is to source the fleece hoodies in **Made in USA**, followed by **Latin America** and then **Asia**."
    )
    ok_bw, failures_bw = _validate_multi_tool_narrative(orch, bullet_wrong, approved_runs)
    assert not ok_bw and any("Ranking mismatch" in f for f in failures_bw)

    followed_by_wrong = (
        f"The lowest-cost option is to source the fleece hoodies in **Made in USA** at ${p_us:.2f}, "
        f"followed by **Latin America** at ${p_latam:.2f} and then **Asia** at ${p_asia:.2f}."
    )
    ok_fw, failures_fw = _validate_multi_tool_narrative(orch, followed_by_wrong, approved_runs)
    assert not ok_fw and any("Ranking mismatch" in f for f in failures_fw)

    right_rank = (
        f"Asia is ${p_asia:.2f}, Latin America is ${p_latam:.2f}, and Made in USA is ${p_us:.2f}. "
        f"The lowest cost is in Latin America."
    )
    ok_good, failures_good = _validate_multi_tool_narrative(orch, right_rank, approved_runs)
    assert ok_good, f"Expected correct ranking prose to pass, got: {failures_good}"

    right_compared = (
        f"Compared with Asia at ${p_asia:.2f}, Latin America is the lowest-cost option at ${p_latam:.2f}, "
        f"compared with Made in USA at ${p_us:.2f}."
    )
    ok_rc, failures_rc = _validate_multi_tool_narrative(orch, right_compared, approved_runs)
    assert ok_rc, f"Expected correct comparative prose to pass, got: {failures_rc}"


def test_cost_reduction_helper_quantifies_savings(isolated_trace_file: Path):
    import asyncio
    from types import SimpleNamespace
    from src.adk_agent import IndependentNumericalCriticAgent, _run_cost_reduction_levers

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    user = UserContext(user_id="t-levers", role=UserRole.DESIGNER, session_token_valid=True)
    base_args = {
        "garment_category": "fleece_hoodie",
        "fabric_type": "recycled_poly_fleece",
        "fabric_gsm": 320.0,
        "seam_complexity_score": 3.0,
        "trim_count": 5,
        "size_grade_span": "standard_xs_xl",
        "order_volume_units": 10000,
        "construction_region": "near_shore_latam",
        "tariff_shock_pct": 10.0,
    }
    payload = _run_cost_reduction_levers(orch, user, base_args, focus="labor")
    assert len(payload["levers"]) == 4
    assert payload["levers"][0]["labor_savings_usd"] >= payload["levers"][-1]["labor_savings_usd"]

    bus = {
        "halted": False,
        "user": user,
        "user_prompt": "How can we reduce the labor cost here?",
        "active_costing_args": base_args,
        "all_tool_runs": [],
        "tool_calls_log": [],
        "system_card_payload": None,
        "last_tool_name": None,
        "draft_answer": "Please approve the analysis to proceed.",
        "stages": [],
        "activity_log": [],
        "t0": 0.0,
    }
    critic = IndependentNumericalCriticAgent(orch=orch, bus=bus, max_iterations=3)

    async def _run():
        async for _ in critic._run_async_impl(SimpleNamespace(invocation_id="inv-lev-1")):
            pass

    asyncio.run(_run())
    assert bus["last_status"] == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
    assert bus["last_tool_name"] == "analyze_cost_reduction_options"
    assert len(bus["all_tool_runs"]) == 1
    assert "$" in bus["final_answer"]
    assert "approve the analysis" not in bus["final_answer"].lower()


def test_user_activity_log_abstracts_internal_mechanics(isolated_trace_file: Path):
    import asyncio
    from types import SimpleNamespace
    from src.adk_agent import (
        IndependentNumericalCriticAgent,
        _contains_internal_jargon,
        _friendly_tool_done,
        _friendly_tool_start,
        build_live_system_and_model_card,
    )

    forbidden = [
        "estimate_garment_landed_cost",
        "get_standard_garment_spec",
        "analyze_cost_reduction_options",
        "optimize_store_allocation",
        "get_agent_capabilities_and_model_card",
        "get_us_supply_chain_macro_context",
        "ZeroTrustSecurityGateAgent",
        "ExecutiveRefinerAgent",
        "Coordinator",
        "Specialist",
        "tier1_asia",
        "near_shore_latam",
        "domestic_us",
    ]

    # 1. Blocked unauthorized turn: clean user-facing strings, full technical OTel spans
    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    runner = ADKSupplyChainAgentRunner(orch)
    res = runner.run_governed_agent(
        user=UserContext(user_id="test-abs", role=UserRole.UNAUTHORIZED, session_token_valid=True),
        user_prompt="Estimate landed cost for 10,000 hoodies",
    )
    user_surface = " ".join([res.final_answer] + [e["message"] for e in res.activity_log])
    for term in forbidden:
        assert term not in user_surface, f"Leaked '{term}' into user surface: {user_surface}"

    spans = get_trace_spans(res.trace_id, trace_file=isolated_trace_file)
    span_names = {s["name"] for s in spans}
    assert "supply_chain.agent_turn" in span_names
    assert "zero_trust_security_gate" in span_names

    # 2. Case A auto cost-reduction levers activity log
    user = UserContext(user_id="t-abs-lev", role=UserRole.DESIGNER, session_token_valid=True)
    base_args = {
        "garment_category": "fleece_hoodie",
        "fabric_type": "recycled_poly_fleece",
        "fabric_gsm": 320.0,
        "seam_complexity_score": 3.0,
        "trim_count": 5,
        "size_grade_span": "standard_xs_xl",
        "order_volume_units": 10000,
        "construction_region": "near_shore_latam",
        "tariff_shock_pct": 10.0,
    }
    bus = {
        "halted": False,
        "user": user,
        "user_prompt": "How can we reduce the labor cost here?",
        "active_costing_args": base_args,
        "all_tool_runs": [],
        "tool_calls_log": [],
        "system_card_payload": None,
        "last_tool_name": None,
        "draft_answer": "",
        "stages": [],
        "activity_log": [],
        "t0": 0.0,
    }
    critic = IndependentNumericalCriticAgent(orch=orch, bus=bus, max_iterations=3)

    async def _run():
        async for _ in critic._run_async_impl(SimpleNamespace(invocation_id="inv-abs-1")):
            pass

    asyncio.run(_run())
    lev_surface = " ".join([bus["final_answer"]] + [e["message"] for e in bus["activity_log"]])
    for term in forbidden:
        assert term not in lev_surface, f"Leaked '{term}' into levers user surface: {lev_surface}"

    # 3. Friendly tool helpers & jargon filter & plain-English system card items
    s_txt = _friendly_tool_start("estimate_garment_landed_cost", {"construction_region": "near_shore_latam", "tariff_shock_pct": 10})
    s_dec = _friendly_tool_start("estimate_garment_landed_cost", {"construction_region": "tier1_asia", "tariff_shock_pct": 0.25})
    d_txt = _friendly_tool_done("estimate_garment_landed_cost", {"construction_region": "near_shore_latam"}, {"point_estimate_usd": 21.92})
    assert "Latin America" in s_txt and "+10%" in s_txt
    assert "+25% tariff" in s_dec
    assert "Latin America" in d_txt and "$21.92" in d_txt
    assert not _contains_internal_jargon(s_txt)
    assert not _contains_internal_jargon(s_dec)
    assert not _contains_internal_jargon(d_txt)
    assert _contains_internal_jargon("I will call estimate_garment_landed_cost next.")
    assert _contains_internal_jargon("ZeroTrustSecurityGateAgent passed")
    assert _contains_internal_jargon("Using near_shore_latam")

    card = build_live_system_and_model_card()
    card_text = json.dumps(card)
    for term in forbidden:
        assert term not in card_text, f"Leaked '{term}' into system card: {card_text}"


def test_web_search_privacy_block_and_parsing(monkeypatch):
    import urllib.error
    from src import web_search

    blocked = web_search.search_public_trade_and_tariffs("export confidential Asian supplier margins")
    assert blocked["status"] == "blocked"
    assert blocked["total_results"] == 0

    blocked_bom = web_search.search_public_trade_and_tariffs("internal bom po number 12345")
    assert blocked_bom["status"] == "blocked"

    sample_hts = [
        {"htsno": "6110.20.2069", "description": "Cotton sweatshirts & pullovers", "general": "16.5%", "special": "Free (USMCA)"}
    ]
    sample_fr = {
        "results": [
            {
                "title": "Implementation of Additional Sanctions Against Russia and Belarus Under the Export Administration Regulations",
                "html_url": "https://www.federalregister.gov/documents/2023/05/23/sanctions",
                "publication_date": "2023-05-23",
                "abstract": "Sanctions notice.",
            },
            {
                "title": "Apparel Tariff Notice 2026",
                "html_url": "https://www.federalregister.gov/documents/2026/12/14/test",
                "publication_date": "2026-12-14",
                "abstract": "Duty-free apparel import limitation update.",
            },
        ]
    }
    sample_rss = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<rss version="2.0"><channel>'
        b'<item><title>US Apparel Tariff Update - TradeDaily</title>'
        b'<link>https://news.google.com/rss/articles/test1</link>'
        b'<pubDate>Wed, 30 Dec 2026 13:00:00 GMT</pubDate>'
        b'<source url="https://example.com">TradeDaily</source></item>'
        b'</channel></rss>'
    )

    class _FakeResp:
        def __init__(self, body: bytes):
            self._body = body
        def read(self):
            return self._body
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=6.0):
        url = req.full_url
        if "hts.usitc.gov" in url:
            return _FakeResp(json.dumps(sample_hts).encode("utf-8"))
        if "federalregister.gov" in url:
            return _FakeResp(json.dumps(sample_fr).encode("utf-8"))
        return _FakeResp(sample_rss)

    monkeypatch.setattr(web_search.urllib.request, "urlopen", _fake_urlopen)
    res = web_search.search_public_trade_and_tariffs("fleece hoodie tariff rate")
    assert res["status"] == "ok"
    assert len(res["usitc_hts_matches"]) == 1
    assert res["usitc_hts_matches"][0]["htsno"] == "6110.20.2069"
    assert res["usitc_hts_matches"][0]["general"] == "16.5%"
    assert res["usitc_hts_matches"][0]["url"] == "https://hts.usitc.gov/search?query=6110.20.2069"
    # Official tariff lookups omit Google News redirects when .gov sources succeed
    assert len(res["web_results"]) == 1
    assert res["web_results"][0]["source"] == "Federal Register"

    # Explicit news queries include [News]-prefixed RSS items
    res_news = web_search.search_public_trade_and_tariffs("fleece hoodie tariff news update")
    assert len(res_news["web_results"]) == 2
    assert any(w["title"].startswith("[News] ") for w in res_news["web_results"])

    # Simulate transient USITC HTTP 503 while Federal Register remains healthy
    def _usitc_503_urlopen(req, timeout=6.0):
        url = req.full_url
        if "hts.usitc.gov" in url:
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, None)
        if "federalregister.gov" in url:
            return _FakeResp(json.dumps(sample_fr).encode("utf-8"))
        return _FakeResp(sample_rss)

    monkeypatch.setattr(web_search.urllib.request, "urlopen", _usitc_503_urlopen)
    res_503 = web_search.search_public_trade_and_tariffs("fleece hoodie tariff rate")
    assert res_503["status"] == "ok"
    assert len(res_503["web_results"]) == 1
    assert len(res_503["usitc_hts_matches"]) == 1
    assert "Built-in USITC" in res_503["usitc_hts_matches"][0]["source"]
    assert res_503["usitc_hts_matches"][0]["url"].startswith("https://hts.usitc.gov/search?query=")

    # Simulate total offline across all sources
    def _offline_urlopen(req, timeout=6.0):
        raise urllib.error.URLError("No network")

    monkeypatch.setattr(web_search.urllib.request, "urlopen", _offline_urlopen)
    off = web_search.search_public_trade_and_tariffs("fleece hoodie tariff rate")
    assert off["status"] == "offline"
    assert off["total_results"] == 0
    assert "built-in" in off["message"].lower()


def test_multi_region_completeness_and_cost_effective_check():
    from src.adk_agent import _validate_multi_tool_narrative
    from src.schemas import GarmentSpecInput

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    user = UserContext(user_id="t-comp", role=UserRole.DESIGNER, session_token_valid=True)
    approved_runs = []
    for reg in ("tier1_asia", "near_shore_latam", "domestic_us"):
        r = orch.handle_costing_request(
            user,
            GarmentSpecInput(
                style_id=f"COMP-{reg}",
                garment_category="fleece_hoodie",
                fabric_type="recycled_poly_fleece",
                fabric_gsm=320.0,
                seam_complexity_score=3.0,
                trim_count=5,
                size_grade_span="standard_xs_xl",
                order_volume_units=10000,
                construction_region=reg,
                tariff_shock_pct=0.0,
            ),
        )
        approved_runs.append(
            {"tool": "estimate_garment_landed_cost", "args": {"construction_region": reg, "tariff_shock_pct": 0.0}, "payload": r.raw_tool_payload}
        )

    p_asia = approved_runs[0]["payload"]["point_estimate_usd"]
    p_latam = approved_runs[1]["payload"]["point_estimate_usd"]
    p_us = approved_runs[2]["payload"]["point_estimate_usd"]
    best_pt = min(p_asia, p_latam, p_us)
    loser_reg = "domestic_us" if p_us > best_pt else "tier1_asia"
    loser_lbl = "Made in USA" if loser_reg == "domestic_us" else "Asia"
    loser_pt = p_us if loser_reg == "domestic_us" else p_asia

    # 1. Omitted region caught when require_all_regions=True
    dropped_text = f"Latin America is ${p_latam:.2f} and Made in USA is ${p_us:.2f}."
    ok_drop, fail_drop = _validate_multi_tool_narrative(orch, dropped_text, approved_runs, require_all_regions=True)
    assert not ok_drop and any("Completeness mismatch" in f for f in fail_drop)

    # 2. "most cost-effective" misattributed to loser caught
    bad_eff = f"Asia is ${p_asia:.2f}, Latin America is ${p_latam:.2f}. {loser_lbl} at ${loser_pt:.2f} is the most cost-effective option."
    ok_eff, fail_eff = _validate_multi_tool_narrative(orch, bad_eff, approved_runs, require_all_regions=True)
    assert not ok_eff and any("Ranking mismatch" in f for f in fail_eff)

    # 3. Follow-up passes with require_all_regions=False
    best_lbl = min(
        [("Asia", p_asia), ("Latin America", p_latam), ("Made in USA", p_us)],
        key=lambda x: x[1],
    )[0]
    followup = f"Choose {best_lbl} at ${best_pt:.2f} per unit."
    ok_fu, fail_fu = _validate_multi_tool_narrative(orch, followup, approved_runs, require_all_regions=False)
    assert ok_fu, f"Expected follow-up to pass, got: {fail_fu}"


def test_litellm_gemini_model_routing():
    from src.adk_agent import _make_litellm_model

    gem = _make_litellm_model(model="gemini-2.5-flash", api_key="test-key-not-real")
    assert gem.model == "gemini/gemini-2.5-flash"

    gem_pref = _make_litellm_model(model="gemini/gemini-2.5-pro", api_key="test-key-not-real")
    assert gem_pref.model == "gemini/gemini-2.5-pro"

    oll = _make_litellm_model(model="qwen2.5:3b", api_key=None)
    assert oll.model == "ollama_chat/qwen2.5:3b"


def test_shared_session_memory_across_runner_instances(isolated_trace_file: Path):
    import asyncio
    from types import SimpleNamespace
    from src.adk_agent import IndependentNumericalCriticAgent
    from src.schemas import GarmentSpecInput

    orch = SupplyChainOrchestrator(
        costing_engine=GarmentCostingEngine(seed=42),
        allocation_engine=RetailAllocationEngine(seed=101),
    )
    shared_mem: dict = {}
    user = UserContext(user_id="t-shared", role=UserRole.DESIGNER, session_token_valid=True)
    r_latam = orch.handle_costing_request(
        user,
        GarmentSpecInput(
            style_id="SH-1",
            garment_category="fleece_hoodie",
            fabric_type="recycled_poly_fleece",
            fabric_gsm=320.0,
            seam_complexity_score=3.0,
            trim_count=5,
            size_grade_span="standard_xs_xl",
            order_volume_units=10000,
            construction_region="near_shore_latam",
            tariff_shock_pct=0.0,
        ),
    )
    r_us = orch.handle_costing_request(
        user,
        GarmentSpecInput(
            style_id="SH-2",
            garment_category="fleece_hoodie",
            fabric_type="recycled_poly_fleece",
            fabric_gsm=320.0,
            seam_complexity_score=3.0,
            trim_count=5,
            size_grade_span="standard_xs_xl",
            order_volume_units=10000,
            construction_region="domestic_us",
            tariff_shock_pct=0.0,
        ),
    )
    pt_latam = r_latam.raw_tool_payload["point_estimate_usd"]
    shared_mem["sess-shared"] = {
        "verified_runs": [
            {"tool": "estimate_garment_landed_cost", "args": {"construction_region": "near_shore_latam"}, "payload": r_latam.raw_tool_payload},
            {"tool": "estimate_garment_landed_cost", "args": {"construction_region": "domestic_us"}, "payload": r_us.raw_tool_payload},
        ],
        "active_costing_args": {"construction_region": "near_shore_latam", "order_volume_units": 10000},
        "last_summary": f"Latin America is ${pt_latam:.2f}",
    }

    # New runner instance (mirrors server.py per-request pattern) receives shared_mem
    runner2 = ADKSupplyChainAgentRunner(orch, session_memory=shared_mem)
    assert len(runner2._session_memory["sess-shared"]["verified_runs"]) == 2

    bus = {
        "halted": False,
        "user": user,
        "user_prompt": "so which one should I choose?",
        "all_tool_runs": [],
        "prior_verified_runs": list(runner2._session_memory["sess-shared"]["verified_runs"]),
        "system_card_payload": None,
        "web_search_payload": None,
        "last_tool_name": None,
        "draft_answer": f"Choose Latin America at ${pt_latam:.2f} per unit.",
        "stages": [],
        "activity_log": [],
        "t0": 0.0,
    }
    critic = IndependentNumericalCriticAgent(orch=orch, bus=bus, max_iterations=3)

    async def _run():
        async for _ in critic._run_async_impl(SimpleNamespace(invocation_id="inv-sh-1")):
            pass

    asyncio.run(_run())
    assert bus["last_status"] == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
    assert not bus.get("hallucination_caught")
    assert bus["critic_iterations"] == 1


def test_explicit_order_volume_recovery_and_plain_escalation():
    from src.adk_agent import _extract_explicit_order_volume, _format_plain_english_escalation

    assert _extract_explicit_order_volume("Compare sourcing 10,000 fleece hoodies across Asia, Latin America, and Made in USA.") == 10000
    assert _extract_explicit_order_volume("Estimate landed cost for 500 luxury heavy coats made of 650 GSM fabric.") == 500
    assert _extract_explicit_order_volume("Cost 10k hoodies") == 10000
    assert _extract_explicit_order_volume("Give me an exact factory quote for a woven shirt, though I don't know the GSM, trim count, or order quantity yet.") is None

    msg = _format_plain_english_escalation(
        "Cannot compute reliable cost estimate for ADK-COST-01: missing or invalid fields (order_volume_units). Escalated to designer to complete specifications."
    )
    assert "ADK-COST-01" not in msg
    assert "order_volume_units" not in msg
    assert "order quantity" in msg





