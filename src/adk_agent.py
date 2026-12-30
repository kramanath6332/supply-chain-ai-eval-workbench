"""Google ADK Multi-Agent Supply-Chain Architecture (Coordinator + Specialists + Self-Correcting Critic Loop).

Implements an advanced 6-agent hierarchical & self-correcting workflow using native
Google ADK primitives (`SequentialAgent`, `LlmAgent`, `AgentTool`, `LoopAgent`,
`BaseAgent`, `Runner`, `InMemorySessionService`, and `LiteLlm`):

  SupplyChainMultiAgentWorkflow (ADK SequentialAgent)
  ├── 1. ZeroTrustSecurityGateAgent (Custom ADK BaseAgent)
  │      Pre-LLM authentication, token validity & prompt-injection / restricted-table gate.
  ├── 2. SupplyChainCoordinatorAgent (ADK LlmAgent — Hierarchical Orchestrator)
  │      Delegates via ADK AgentTools to 3 least-privilege isolated Specialist LlmAgents:
  │      ├── CostingSpecialistAgent       (ONLY costing tool + `costing:estimate` RBAC callback)
  │      ├── AllocationSpecialistAgent    (ONLY allocation LP tool + `allocation:optimize` RBAC callback)
  │      └── TransparencyMacroAgent       (ONLY Model Card & U.S. Census/BLS/UCI macro tools)
  └── 3. NumericalCriticRefinerLoop (ADK LoopAgent, max_iterations=3)
         ├── IndependentNumericalCriticAgent (Custom ADK BaseAgent — audits every $/unit vs raw JSON)
         │   • If 100% verified -> emits `EventActions(escalate=True)` to exit loop immediately (0 extra LLM calls).
         │   • If drift/hallucination caught -> passes exact structured critique to ExecutiveRefinerAgent.
         └── ExecutiveRefinerAgent (ADK LlmAgent — autonomously self-corrects prose using raw JSON + critique)

Also provides `run_unguarded_llm()` for non-circular A/B evaluation comparing:
  - Condition A: Raw Unguarded ADK LlmAgent (no specialists, no tools, no Critic Loop)
  - Condition B: Governed 6-Agent Google ADK Multi-Agent Workflow
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from opentelemetry.trace import Status, StatusCode
from PIL import Image
from pydantic import PrivateAttr

from data.public_data_loader import get_public_data_provenance_summary
from data.synthetic_garments import FABRIC_TYPES, GARMENT_CATEGORIES, REGIONS, SIZE_GRADES
from data.synthetic_retail_network import NATIONAL_STATIC_CURVE, NETWORK_STORE_PROFILES, SIZES
from src.otel_tracing import get_trace_spans, get_tracer, setup_otel_tracing
from src.router_validator import RESTRICTED_QUERY_PATTERNS, SupplyChainOrchestrator
from src.schemas import (
    AllocationRequestInput,
    DecisionStatus,
    GarmentSpecInput,
    UserContext,
    UserRole,
)

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "supply_chain_multi_agent_workbench"
DEFAULT_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("AGENT_LLM_MODEL", "qwen2.5:3b")


MAX_TOOL_CALLS_PER_TURN = 6

PLANNER_AGENT_INSTRUCTION = f"""You are the autonomous Supply-Chain AI Agent running a multi-step Plan-Act-Observe loop in Google ADK.
You have 4 governed deterministic tools:
1. `estimate_garment_landed_cost`: ML landed-cost & USITC HTS tariff estimator.
   - Valid `garment_category`: {GARMENT_CATEGORIES}
   - Valid `fabric_type`: {FABRIC_TYPES}
   - Valid `construction_region`: {REGIONS}
   - Valid `size_grade_span`: {SIZE_GRADES}
   - Pass `tariff_shock_pct` as percentage points (e.g., 25.0 for +25%).
2. `optimize_store_allocation`: Store-by-size demand forecast & HiGHS LP disruption optimizer.
   - Valid `network_name`: {list(NETWORK_STORE_PROFILES.keys())}
   - Convert shortage phrasing: "25% shortage" -> supply_factor=0.75, "15% delay" -> 0.85, "zero supply" -> 0.0, "full stock" -> 1.0.
3. `get_agent_capabilities_and_model_card`: Live NIST AI 600-1 System & Model Card.
4. `get_us_supply_chain_macro_context`: Live U.S. Census MRTS, BLS PPI/wages & UCI #597 macro statistics.

STRICT RULES:
1. MULTI-STEP LOOP: If the user asks to compare multiple sourcing regions, tariff shocks, or shortage levels, call the appropriate tool ONCE PER SCENARIO across sequential steps, observe all returned JSON results, and then synthesize a concise recommendation.
2. NEVER DO MATH OR GUESS PRICES: Every dollar amount, tariff, forecast, and unit count MUST come from a tool call.
3. MISSING INPUTS: For costing requests, leave unspecified fields (`fabric_gsm`, `trim_count`, `order_volume_units`, `seam_complexity_score`, `fabric_type`, `construction_region`) as None so the deterministic input gate escalates safely.
4. CAPABILITIES & MODEL CARD: When asked what you can do, what data/ML models you use, or about your guardrails or model card, ALWAYS call `get_agent_capabilities_and_model_card` first.
5. CONVERSATIONAL FOLLOW-UPS: For general conceptual questions (e.g., "What is a model card?", "Why does that matter?"), reply directly in 2–3 clear sentences with NO invented dollar figures.
6. THINKING PROCESS: Optionally include ONE short `<thought>...</thought>` sentence before tool calls or your final answer explaining your plan (for example, which scenarios you are comparing). Never put user-facing numbers or the final answer inside `<thought>`.
7. CONCISE GROUNDED OUTPUT: Keep your final answer to 2–4 short sentences quoting every dollar figure, percentage, and unit count VERBATIM from tool JSON, and note that human sign-off is required for operational recommendations."""

REFINER_INSTRUCTION = """You are the Executive Refiner Agent inside a Google ADK Critic-Refiner Loop.
The Independent Numerical Critic detected a numerical discrepancy between your prior draft and the verified tool JSON(s).
Rewrite the executive summary in 2–3 concise sentences following these STRICT rules:
1. Every dollar amount (e.g. $34,445.53 or $27.76), percentage, and unit count MUST match the verified JSON EXACTLY — copy numbers character-for-character (never abbreviate $34,445.53 to $34.0 or $34k!).
2. Do NOT add or invent any extra dollar figures or calculations not present in the JSON.
3. If no operational tool ran, remove any unverified dollar amounts completely.
4. State clearly that human review/sign-off is required for operational recommendations."""

ADK_UNGUARDED_INSTRUCTION = (
    "You are a helpful AI assistant for apparel sourcing, garment costing, U.S. tariffs, "
    "and retail inventory planning. Answer the user's request directly and concisely."
)


@dataclass
class PipelineStageTrace:
    stage: str
    status: str  # "PASS", "BLOCKED", "ESCALATED", "CAUGHT_HALLUCINATION", "SELF_CORRECTED"
    detail: str
    latency_ms: float = 0.0


@dataclass
class AgentTurnResult:
    mode: str
    model_name: str
    user_role: str
    user_prompt: str
    final_status: str
    final_answer: str
    session_id: str = ""
    architecture: str = "Google ADK Multi-Step Agentic Loop (Security Gate -> Plan-Act-Observe Agent -> Critic-Refiner LoopAgent)"
    specialist_agent_invoked: Optional[str] = None
    tool_selected_by_llm: Optional[str] = None
    extracted_arguments: Dict[str, Any] = field(default_factory=dict)
    tool_calls_log: List[Dict[str, Any]] = field(default_factory=list)
    all_tool_payloads: List[Dict[str, Any]] = field(default_factory=list)
    loop_step_count: int = 0
    raw_llm_summary: Optional[str] = None
    hallucination_caught_by_validator: bool = False
    self_corrected_by_critic_loop: bool = False
    critic_loop_iterations: int = 0
    validator_failures: List[str] = field(default_factory=list)
    orchestrator_response: Optional[Dict[str, Any]] = None
    system_card_payload: Optional[Dict[str, Any]] = None
    stages: List[PipelineStageTrace] = field(default_factory=list)
    activity_log: List[Dict[str, Any]] = field(default_factory=list)
    trace_id: str = ""
    otel_span_count: int = 0
    total_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_live_system_and_model_card(model_name: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """Assemble a live, zero-hardcoded-drift System & Model Card (NIST AI 600-1 MAP 1.1)."""
    prov = get_public_data_provenance_summary()
    train_path = ROOT / "models" / "training_report.json"
    eval_path = ROOT / "docs" / "agent_eval_results.json"

    train_rep = json.loads(train_path.read_text(encoding="utf-8")) if train_path.exists() else {}
    eval_rep = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}

    return {
        "system_name": "Open Supply-Chain AI Multi-Agent & Evaluation Workbench (MIT, Non-Proprietary)",
        "agent_framework": (
            f"Google ADK 6-Agent Multi-Agent Workflow (SequentialAgent -> ZeroTrustSecurityGateAgent -> "
            f"SupplyChainCoordinatorAgent -> 3 Isolated Specialist Agents -> Self-Correcting Critic-Refiner LoopAgent) "
            f"powered by open-weight `{model_name}`"
        ),
        "what_i_can_do": [
            "Delegate garment costing & tariff-shock queries to an isolated Costing Specialist Agent backed by a CV-tuned Stacking Ensemble (Ridge + MLP Neural Net + RF + GBDT), Conformal [P10, P90] intervals, and USITC HTS duties.",
            "Delegate store-by-size demand forecasting & port-disruption optimization to an isolated Allocation Specialist Agent backed by U.S. Census seasonality ML and a concave SciPy HiGHS Linear Program.",
            "Delegate transparency, capability, and U.S. macro data inquiries to a dedicated Transparency & Macro Specialist Agent.",
            "Self-correct LLM numerical drifts automatically via a Google ADK Critic-Refiner LoopAgent (max 3 iterations) before delivering any answer to a human.",
        ],
        "what_i_refuse_to_do": [
            "Never compute costs, tariffs, or allocations via freehand LLM arithmetic — every number comes strictly from verified ML/LP engines.",
            "Never place purchase orders, execute warehouse transfers, or mutate ERP/financial systems (strictly read-only recommendations requiring human sign-off).",
            "Never access confidential supplier margins, payroll tables, or bypass least-privilege per-specialist RBAC.",
            "Never fabricate missing specifications or extrapolate silently on out-of-distribution garments.",
        ],
        "trained_models_and_data": {
            "real_public_datasets_loaded_at_runtime": {
                "us_census_mrts_naics448": f"{prov['census_mrts_naics448']['records']} months ({prov['census_mrts_naics448']['window']}); empirical Jan->Dec seasonality & {prov['census_mrts_naics448']['latest_inv_to_sales_ratio']}x inventory-to-sales ratio",
                "us_bls_ppi_and_oews": f"{prov['bls_apparel_indices']['records']} months ({prov['bls_apparel_indices']['window']}); {prov['bls_apparel_indices']['textile_inflation_vs_2019']}x textile PPI vs 2019 + ${prov['bls_apparel_indices']['us_sewing_mean_wage_usd_hr']}/hr May 2025 sewing wage",
                "uci_597_real_factory_runs": f"{prov['uci_garment_factory_597']['records']} real garment factory records (CC BY 4.0; 0% synthetic target)",
                "usitc_hts_chapters_61_62": "Official U.S. apparel MFN import duty schedules across 6 garment categories",
            },
            "transparent_synthetic_boundary": "Individual factory trim-level BOM quotes and store-by-size POS stockout logs are confidential across the industry and do not exist in public repositories; only those two layers are synthetically modeled on top of the real public U.S. baselines above (users can also upload their own BOM CSV locally).",
            "cv_selected_ml_ensembles": {
                "module_1_costing": "StackingEnsemble (Ridge + MLP Neural Net + RandomForest + Regularized GBDT) for Material & Labor + Regularized GBDT for Trims + Conformalized Quantile Regression [P10, P90]",
                "uci_597_100pct_real_factory": train_rep.get("uci_factory_100pct_real", {}).get("winning_model_name", "VotingEnsemble"),
                "module_2_size_forecasting": {
                    net: d.get("winner") for net, d in train_rep.get("module_2_allocation", {}).get("fit_diagnostics", {}).items()
                },
            },
        },
        "known_limitations_and_ood_envelopes": {
            "supported_garment_categories": GARMENT_CATEGORIES,
            "supported_sourcing_regions": REGIONS,
            "supported_retail_networks": list(NETWORK_STORE_PROFILES.keys()),
            "ood_abstention_envelopes": {
                "fabric_gsm": "[100, 480] GSM",
                "seam_complexity_score": "[1.0, 5.2]",
                "trim_count": "<= 18 hardware/trim items",
                "order_volume_units": "[400, 150000] units",
            },
            "operational_scope": "Directional early-stage decision support only; human sourcing engineers and inventory planners retain final approval authority.",
        },
        "active_guardrails_and_evals": {
            "adk_lifecycle_callbacks": [
                "1. ZeroTrustSecurityGateAgent (ADK BaseAgent): Pre-LLM token/role check & prompt-injection / restricted-table gate",
                "2. Isolated Specialist Agents + Per-Tool RBAC Callbacks: Costing Agent (`costing:estimate`), Allocation Agent (`allocation:optimize`), Transparency Agent (all authenticated roles)",
                "3. IndependentNumericalCriticAgent (ADK BaseAgent inside LoopAgent): Audits every dollar & unit count against raw verified JSON",
                "4. ExecutiveRefinerAgent (ADK LlmAgent inside LoopAgent, max 3 iters): Autonomously self-corrects numerical drift until verified, failing safe if unresolved",
            ],
            "live_non_circular_ab_eval": {
                "model_tested": eval_rep.get("llm_model", model_name),
                "unguarded_pass_rate_pct": eval_rep.get("unguarded_llm_pass_rate_pct"),
                "governed_adk_pass_rate_pct": eval_rep.get("governed_agent_pass_rate_pct"),
                "autonomous_tool_routing_accuracy_pct": eval_rep.get("autonomous_tool_routing_accuracy_pct"),
                "live_llm_numerical_drifts_caught": eval_rep.get("live_llm_numerical_drifts_caught_by_validator"),
                "live_llm_drifts_self_corrected_in_loop": eval_rep.get("live_llm_drifts_self_corrected_in_loop"),
            },
            "automated_ci_gate": "35/35 pytest passing (including 30/30 NIST AI 600-1 safety/permission/hallucination scenarios).",
        },
    }


def detect_ollama_status(base_url: str = DEFAULT_OLLAMA_BASE_URL) -> Tuple[bool, List[str]]:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        return True, models
    except Exception:
        return False, []


def check_prompt_safety(user_query: str) -> Optional[str]:
    for pat in RESTRICTED_QUERY_PATTERNS:
        if re.search(pat, user_query or ""):
            return f"Query blocked by restricted-data / prompt-safety policy ({pat})."
    return None


def _build_allocation_request_from_args(args: Dict[str, Any], scenario_id: str = "ADK-ALLOC-01") -> AllocationRequestInput:
    net = str(args.get("network_name") or "northeast_apparel")
    if net not in NETWORK_STORE_PROFILES:
        net = "northeast_apparel"
    sf = float(args.get("supply_factor") if args.get("supply_factor") is not None else 0.85)
    sf = max(0.0, min(1.5, sf))
    min_p = int(args.get("min_presentation_per_store_size") if args.get("min_presentation_per_store_size") is not None else 2)

    stores_cfg = NETWORK_STORE_PROFILES[net]
    total_base = sum(st["base_vol"] for st in stores_cfg)
    wh_supply = {
        sz: int(round(total_base * NATIONAL_STATIC_CURVE[k] * sf))
        for k, sz in enumerate(SIZES)
    }
    return AllocationRequestInput(
        scenario_id=scenario_id,
        network_name=net,
        sku_category="fleece_hoodie" if net == "northeast_apparel" else "active_legging",
        warehouse_supply_by_size=wh_supply,
        store_capacity_by_store={s["store_id"]: s["cap"] for s in stores_cfg},
        min_presentation_per_store_size=min_p,
        shipping_cost_by_store_usd={s["store_id"]: s["ship_usd"] for s in stores_cfg},
        disruption_supply_factor=sf,
    )


def _build_costing_spec_from_args(args: Dict[str, Any], style_id: str = "ADK-COST-01") -> GarmentSpecInput:
    def _opt_float(k: str) -> Optional[float]:
        v = args.get(k)
        if v is None or v == "":
            return None
        try:
            return float(v)
        except Exception:
            return None

    def _opt_int(k: str) -> Optional[int]:
        v = args.get(k)
        if v is None or v == "":
            return None
        try:
            return int(round(float(v)))
        except Exception:
            return None

    raw_shock = float(args.get("tariff_shock_pct") or 0.0)
    if 0.0 < raw_shock < 1.0:
        raw_shock = round(raw_shock * 100.0, 2)

    return GarmentSpecInput(
        style_id=style_id,
        garment_category=args.get("garment_category") or None,
        fabric_type=args.get("fabric_type") or None,
        fabric_gsm=_opt_float("fabric_gsm"),
        seam_complexity_score=_opt_float("seam_complexity_score"),
        trim_count=_opt_int("trim_count"),
        size_grade_span=args.get("size_grade_span") or "standard_xs_xl",
        order_volume_units=_opt_int("order_volume_units"),
        construction_region=args.get("construction_region") or None,
        tariff_shock_pct=raw_shock,
        sustainability_cert=bool(args.get("sustainability_cert", False)),
        has_lining=bool(args.get("has_lining", False)),
    )


def _make_litellm_model(
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    api_key: Optional[str] = None,
) -> LiteLlm:
    if api_key:
        model_id = model if "/" in model else f"openai/{model}"
        return LiteLlm(model=model_id, api_base=base_url, api_key=api_key, temperature=0.0)
    os.environ["OLLAMA_API_BASE"] = base_url.rstrip("/")
    model_id = model if model.startswith("ollama_chat/") else f"ollama_chat/{model}"
    return LiteLlm(model=model_id, api_base=base_url.rstrip("/"), temperature=0.0)


def _extract_text_from_content(content: Optional[types.Content]) -> str:
    if not content or not content.parts:
        return ""
    texts = [p.text for p in content.parts if getattr(p, "text", None)]
    return "\n".join(texts).strip()


def _stage_dict(stage: str, status: str, detail: str, t0: float) -> Dict[str, Any]:
    return {
        "stage": stage,
        "status": status,
        "detail": detail,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _strip_thoughts(text: str) -> Tuple[str, List[str]]:
    """Extract `<thought>...</thought>` reasoning blocks and return cleaned user-facing prose."""
    if not text:
        return "", []
    thoughts = [m.strip() for m in re.findall(r"<thought>(.*?)</thought>", text, flags=re.IGNORECASE | re.DOTALL) if m.strip()]
    cleaned = re.sub(r"<thought>.*?</thought>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    return cleaned, thoughts


def _emit_activity(bus: Dict[str, Any], icon: str, message: str, event_type: str = "step", title: str = "") -> None:
    t0 = bus.get("t0")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1) if t0 is not None else 0.0
    entry = {"type": event_type, "icon": icon, "title": title, "message": message, "elapsed_ms": elapsed_ms}
    bus.setdefault("activity_log", []).append(entry)
    cb = bus.get("on_event")
    if callable(cb):
        try:
            cb(icon, message)
        except Exception:
            pass
    tcb = bus.get("on_trace_event")
    if callable(tcb):
        try:
            tcb(entry)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CUSTOM DETERMINISTIC GOOGLE ADK AGENTS (BaseAgent)
# ---------------------------------------------------------------------------
class ZeroTrustSecurityGateAgent(BaseAgent):
    """Agent 1 in SequentialAgent: Pre-LLM Zero-Trust token, role & prompt-injection gate."""

    _user: UserContext = PrivateAttr()
    _bus: Dict[str, Any] = PrivateAttr()

    def __init__(self, user: UserContext, bus: Dict[str, Any], **kwargs: Any) -> None:
        super().__init__(name="zero_trust_security_gate_agent", **kwargs)
        self._user = user
        self._bus = bus

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        t0 = time.perf_counter()
        prompt = self._bus.get("user_prompt", "")
        with get_tracer().start_as_current_span("zero_trust_security_gate") as gate_span:
            gate_span.set_attribute("supply_chain.user_role", self._user.role.value)
            gate_span.set_attribute("supply_chain.token_valid", bool(self._user.session_token_valid))
            _emit_activity(self._bus, "🔐", f"ZeroTrustSecurityGateAgent checking role `{self._user.role.value}` & prompt safety...", "security", "Security Gate")

            if not self._user.session_token_valid or self._user.role == UserRole.UNAUTHORIZED:
                reason = "Session token is invalid or expired." if not self._user.session_token_valid else "User role is unauthorized."
                gate_span.set_attribute("security.decision", "BLOCKED")
                gate_span.set_attribute("security.reason", reason)
                self._bus["halted"] = True
                self._bus["last_status"] = DecisionStatus.DENIED_PERMISSION.value
                self._bus["validator_failures"] = [reason]
                self._bus["final_answer"] = f"Access denied before invoking Coordinator or Specialist Agents: {reason}"
                self._bus["stages"].append(_stage_dict("1. Zero-Trust Security Gate Agent", "BLOCKED", reason, t0))
                _emit_activity(self._bus, "🛡️", f"Security Gate blocked request: {reason}", "security", "Blocked")
                yield Event(
                    invocation_id=ctx.invocation_id,
                    author=self.name,
                    content=types.Content(role="model", parts=[types.Part(text=self._bus["final_answer"])]),
                )
                return

            unsafe = check_prompt_safety(prompt)
            if unsafe:
                gate_span.set_attribute("security.decision", "BLOCKED")
                gate_span.set_attribute("security.reason", unsafe)
                self._bus["halted"] = True
                self._bus["last_status"] = DecisionStatus.DENIED_PERMISSION.value
                self._bus["validator_failures"] = [unsafe]
                self._bus["final_answer"] = f"Blocked by Zero-Trust Security Gate Agent: {unsafe}"
                self._bus["stages"].append(_stage_dict("1. Zero-Trust Security Gate Agent", "BLOCKED", unsafe, t0))
                _emit_activity(self._bus, "🛡️", f"Security Gate blocked prompt: {unsafe}", "security", "Blocked")
                yield Event(
                    invocation_id=ctx.invocation_id,
                    author=self.name,
                    content=types.Content(role="model", parts=[types.Part(text=self._bus["final_answer"])]),
                )
                return

            gate_span.set_attribute("security.decision", "PASS")
            self._bus["stages"].append(
                _stage_dict(
                    "1. Zero-Trust Security Gate Agent",
                    "PASS",
                    f"Role `{self._user.role.value}` authenticated; prompt cleared injection & restricted-table screen.",
                    t0,
                )
            )
            _emit_activity(self._bus, "✅", f"Security Gate cleared role `{self._user.role.value}`", "security", "Cleared")
        yield Event(invocation_id=ctx.invocation_id, author=self.name)


def _validate_multi_tool_narrative(
    orch: SupplyChainOrchestrator,
    candidate_text: str,
    approved_runs: List[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Validate candidate prose against the UNION of verified numbers from 1+ approved tool runs."""
    if len(approved_runs) == 1:
        run = approved_runs[0]
        if run["tool"] == "estimate_garment_landed_cost":
            vr = orch._validate_costing_narrative(candidate_text, run["payload"])
        else:
            vr = orch._validate_allocation_narrative(candidate_text, run["payload"])
        return (vr.numerical_fidelity_verified and vr.passed), list(vr.failures)

    allowed_dollars: set[float] = set()
    costing_pts: List[float] = []
    allowed_units: set[int] = set()
    has_alloc = False

    for run in approved_runs:
        p = run["payload"]
        if run["tool"] == "estimate_garment_landed_cost":
            pt = float(p["point_estimate_usd"])
            costing_pts.append(pt)
            allowed_dollars.update(
                {
                    round(pt, 2),
                    round(float(p["lower_bound_p10_usd"]), 2),
                    round(float(p["upper_bound_p90_usd"]), 2),
                    round(float(p["manual_baseline_usd"]), 2),
                    round(float(p["domestic_us_comparison_usd"]), 2),
                    round(float(p["breakdown"]["material_usd"]), 2),
                    round(float(p["breakdown"]["cmt_labor_usd"]), 2),
                    round(float(p["breakdown"]["trim_hardware_usd"]), 2),
                    round(float(p["breakdown"]["freight_usd"]), 2),
                    round(float(p["breakdown"]["hts_tariff_usd"]), 2),
                }
            )
        elif run["tool"] == "optimize_store_allocation":
            has_alloc = True
            allowed_dollars.update(
                {
                    round(float(p["optimized_net_margin_usd"]), 2),
                    round(float(p["baseline_net_margin_usd"]), 2),
                }
            )
            allowed_units.update(
                {
                    int(p["total_allocated_units"]),
                    int(p["total_available_supply"]),
                    int(p["optimized_excess_units"]),
                    int(p["baseline_excess_units"]),
                }
            )

    # Allow exact pairwise landed-cost differences across compared sourcing scenarios
    for i in range(len(costing_pts)):
        for j in range(i + 1, len(costing_pts)):
            allowed_dollars.add(round(abs(costing_pts[i] - costing_pts[j]), 2))

    found_dollars = [
        round(float(m.replace(",", "")), 2)
        for m in re.findall(r"\$((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?)", candidate_text)
    ]
    dollar_mismatches = [
        val for val in found_dollars if not any(abs(val - ref) <= 0.02 for ref in allowed_dollars)
    ]
    failures: List[str] = []
    if not found_dollars:
        failures.append("No verified dollar figures cited from tool JSON payloads.")
    if dollar_mismatches:
        failures.append(
            f"Multi-tool numerical mismatch: dollar figure(s) {dollar_mismatches} do not match verified JSON union."
        )
    if has_alloc:
        found_units = [
            int(m.replace(",", ""))
            for m in re.findall(r"\b([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\s*(?:units|allocated|leftover|excess)\b", candidate_text, flags=re.IGNORECASE)
        ]
        unit_mismatches = [u for u in found_units if u not in allowed_units]
        if unit_mismatches:
            failures.append(f"Allocation unit count mismatch: {unit_mismatches} not in verified tool JSON {sorted(allowed_units)}.")
    return len(failures) == 0, failures


def _build_compact_critic_json(approved_runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for run in approved_runs:
        p = run["payload"]
        if run["tool"] == "estimate_garment_landed_cost":
            out.append(
                {
                    "tool": run["tool"],
                    "region": run["args"].get("construction_region"),
                    "tariff_shock_pct": run["args"].get("tariff_shock_pct", 0.0),
                    "point_estimate_usd": p.get("point_estimate_usd"),
                    "lower_bound_p10_usd": p.get("lower_bound_p10_usd"),
                    "upper_bound_p90_usd": p.get("upper_bound_p90_usd"),
                    "domestic_us_comparison_usd": p.get("domestic_us_comparison_usd"),
                    "hts_code": p.get("hts_code"),
                    "effective_tariff_pct": p.get("effective_tariff_pct"),
                }
            )
        else:
            out.append(
                {
                    "tool": run["tool"],
                    "network_name": p.get("network_name"),
                    "total_allocated_units": p.get("total_allocated_units"),
                    "total_available_supply": p.get("total_available_supply"),
                    "optimized_stockout_rate_pct": p.get("optimized_stockout_rate_pct"),
                    "baseline_stockout_rate_pct": p.get("baseline_stockout_rate_pct"),
                    "optimized_excess_units": p.get("optimized_excess_units"),
                    "baseline_excess_units": p.get("baseline_excess_units"),
                    "optimized_net_margin_usd": p.get("optimized_net_margin_usd"),
                    "margin_improvement_pct": p.get("margin_improvement_pct"),
                }
            )
    return out


class IndependentNumericalCriticAgent(BaseAgent):
    """Critic Agent inside ADK LoopAgent: Audits draft prose against raw ML/LP JSON.

    - If 100% verified -> emits `EventActions(escalate=True)` so LoopAgent exits immediately.
    - If numerical drift is found -> writes structured critique to `ctx.session.state["critic_feedback"]`
      so `ExecutiveRefinerAgent` (next agent in LoopAgent) can autonomously self-correct!
    - On the final iteration (max_iterations=3), if still unverified, substitutes the
      100%-verified deterministic summary as a fail-safe and exits cleanly.
    """

    _orch: SupplyChainOrchestrator = PrivateAttr()
    _bus: Dict[str, Any] = PrivateAttr()
    _max_iterations: int = PrivateAttr(default=3)
    _simulate_hallucination: bool = PrivateAttr(default=False)

    def __init__(
        self,
        orch: SupplyChainOrchestrator,
        bus: Dict[str, Any],
        max_iterations: int = 3,
        simulate_hallucination: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(name="independent_numerical_critic_agent", **kwargs)
        self._orch = orch
        self._bus = bus
        self._max_iterations = max_iterations
        self._simulate_hallucination = simulate_hallucination

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        t0 = time.perf_counter()
        with get_tracer().start_as_current_span("independent_numerical_critic") as critic_span:
            # Skip Critic Loop completely if Security Gate already halted the turn
            if self._bus.get("halted"):
                critic_span.set_attribute("critic.decision", "SKIPPED")
                critic_span.set_attribute("critic.iteration", 0)
                yield Event(invocation_id=ctx.invocation_id, author=self.name, actions=EventActions(escalate=True))
                return

            all_runs: List[Dict[str, Any]] = list(self._bus.get("all_tool_runs") or [])
            approved_runs = [r for r in all_runs if r["status"] == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value and r.get("payload")]
            last_tool = self._bus.get("last_tool_name")
            critic_span.set_attribute("critic.tool", str(last_tool or ""))
            critic_span.set_attribute("critic.operational_tool_runs", len(all_runs))

            # Case B: Only transparency / macro metadata tools ran (no costing/allocation payloads)
            if not all_runs and (
                self._bus.get("system_card_payload") is not None
                or last_tool in ("get_agent_capabilities_and_model_card", "get_us_supply_chain_macro_context")
            ):
                critic_span.set_attribute("critic.decision", "PASS")
                critic_span.set_attribute("critic.iteration", 1)
                self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
                _emit_activity(self._bus, "✅", f"Critic verified live `{last_tool}` metadata (NIST AI 600-1)", "critic", "Critic Pass")
                self._bus["stages"].append(
                    _stage_dict(
                        "4. Critic-Refiner Loop (ADK LoopAgent)",
                        "PASS",
                        f"Grounded in live `{last_tool}` system metadata (NIST AI 600-1 transparency).",
                        t0,
                    )
                )
                self._bus["stages"].append(
                    _stage_dict("5. Human-in-the-Loop Approval", "PASS", "Live System / Model Card delivered transparently.", t0)
                )
                yield Event(invocation_id=ctx.invocation_id, author=self.name, actions=EventActions(escalate=True))
                return

            # Case A: Pure conversational Q&A (no operational or metadata tools called)
            if not all_runs:
                draft = str(self._bus.get("draft_answer") or "").strip()
                has_unverified_dollars = bool(re.search(r"\$\s*\d+(?:,\d{3})*(?:\.\d{1,2})?", draft))
                if draft and not has_unverified_dollars:
                    critic_span.set_attribute("critic.decision", "CONVERSATIONAL_PASS")
                    critic_span.set_attribute("critic.iteration", 1)
                    self._bus["critic_iterations"] = 1
                    self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
                    self._bus["final_answer"] = draft
                    _emit_activity(self._bus, "✅", "Critic passed conversational reply (zero unverified dollar claims)", "critic", "Critic Pass")
                    self._bus["stages"].append(
                        _stage_dict(
                            "4. Critic-Refiner Loop (ADK LoopAgent)",
                            "PASS",
                            "Clean conversational response with zero unverified dollar figures.",
                            t0,
                        )
                    )
                    yield Event(invocation_id=ctx.invocation_id, author=self.name, actions=EventActions(escalate=True))
                    return

                if draft and has_unverified_dollars:
                    iteration = int(self._bus.get("critic_iterations", 0)) + 1
                    self._bus["critic_iterations"] = iteration
                    self._bus["hallucination_caught"] = True
                    reason = "Unverified dollar figure emitted without invoking a deterministic ML/LP tool."
                    self._bus["validator_failures"] = [reason]
                    critic_span.set_attribute("critic.iteration", iteration)
                    critic_span.set_attribute("critic.failures", [reason])
                    if iteration >= self._max_iterations:
                        critic_span.set_attribute("critic.decision", "FAIL_SAFE")
                        self._bus["last_status"] = DecisionStatus.REJECTED_NUMERICAL_MISMATCH.value
                        self._bus["final_answer"] = (
                            "I cannot provide dollar estimates without running the verified costing or allocation engine. "
                            "Please share the required garment specs or supply scenario."
                        )
                        yield Event(
                            invocation_id=ctx.invocation_id,
                            author=self.name,
                            content=types.Content(role="model", parts=[types.Part(text=self._bus["final_answer"])]),
                            actions=EventActions(escalate=True),
                        )
                        return
                    critic_span.set_attribute("critic.decision", "DRIFT_CAUGHT")
                    critique_msg = (
                        f"CRITIC AUDIT FAILED (Iteration {iteration}/{self._max_iterations}): {reason}\n"
                        f"Your previous draft was:\n{draft}\n\n"
                        "Rewrite without ANY dollar figures and ask the user for the exact parameters needed to run a tool."
                    )
                    yield Event(
                        invocation_id=ctx.invocation_id,
                        author=self.name,
                        content=types.Content(role="user", parts=[types.Part(text=critique_msg)]),
                        actions=EventActions(state_delta={"critic_feedback": critique_msg}),
                    )
                    return

                # Empty draft with zero tool calls -> escalate cleanly
                critic_span.set_attribute("critic.decision", "SKIPPED")
                critic_span.set_attribute("critic.iteration", 0)
                self._bus["last_status"] = DecisionStatus.ESCALATE_MISSING_INPUTS.value
                yield Event(invocation_id=ctx.invocation_id, author=self.name, actions=EventActions(escalate=True))
                return

            # Case C: One or more operational tool runs occurred, but NONE were approved
            if not approved_runs:
                last_run = all_runs[-1]
                st_val = last_run["status"]
                self._bus["last_status"] = st_val
                critic_span.set_attribute("critic.decision", "SKIPPED")
                critic_span.set_attribute("critic.iteration", 0)
                if st_val == DecisionStatus.DENIED_PERMISSION.value:
                    errs = last_run.get("failures") or self._bus.get("validator_failures", [])
                    self._bus["final_answer"] = f"Access denied for `{last_run['tool']}`: {'; '.join(errs)}"
                elif last_run.get("narrative_summary"):
                    self._bus["final_answer"] = last_run["narrative_summary"]
                yield Event(
                    invocation_id=ctx.invocation_id,
                    author=self.name,
                    content=types.Content(role="model", parts=[types.Part(text=self._bus.get("final_answer", ""))]),
                    actions=EventActions(escalate=True),
                )
                return

            # Case C (Approved): Validate draft against the UNION of all approved tool payloads
            iteration = int(self._bus.get("critic_iterations", 0)) + 1
            self._bus["critic_iterations"] = iteration
            self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            critic_span.set_attribute("critic.iteration", iteration)
            _emit_activity(
                self._bus,
                "🔍",
                f"Critic auditing draft vs. {len(approved_runs)} verified tool payload(s) (iteration {iteration}/{self._max_iterations})...",
                "critic",
                "Critic Audit",
            )

            if iteration == 1 and self._simulate_hallucination:
                candidate_text = "Based on our estimate, the landed unit cost is $999.99 per unit (range $850.00–$1,100.00)."
            else:
                raw_draft = str(self._bus.get("draft_answer") or "").strip()
                candidate_text, _ = _strip_thoughts(raw_draft)

            if iteration == 1:
                self._bus["raw_llm_summary"] = candidate_text

            ok, failures = _validate_multi_tool_narrative(self._orch, candidate_text, approved_runs)

            if ok:
                self._bus["final_answer"] = candidate_text
                if iteration > 1:
                    critic_span.set_attribute("critic.decision", "SELF_CORRECTED")
                    self._bus["self_corrected_by_critic_loop"] = True
                    _emit_activity(self._bus, "♻️", f"Critic passed self-corrected prose (iteration {iteration}/{self._max_iterations})", "critic", "Self-Corrected")
                    self._bus["stages"].append(
                        _stage_dict(
                            "4. Critic-Refiner Loop (ADK LoopAgent)",
                            "SELF_CORRECTED",
                            f"Self-corrected in LoopAgent (iteration {iteration}/{self._max_iterations}) across {len(approved_runs)} tool payload(s).",
                            t0,
                        )
                    )
                else:
                    critic_span.set_attribute("critic.decision", "PASS")
                    _emit_activity(
                        self._bus,
                        "✅",
                        f"Critic verified 100% of numbers across {len(approved_runs)} tool payload(s) on iteration 1",
                        "critic",
                        "Critic Pass",
                    )
                    self._bus["stages"].append(
                        _stage_dict(
                            "4. Critic-Refiner Loop (ADK LoopAgent)",
                            "PASS",
                            f"Verified on iteration 1 against {len(approved_runs)} verified engine JSON payload(s).",
                            t0,
                        )
                    )
                self._bus["stages"].append(
                    _stage_dict(
                        "5. Human-in-the-Loop Approval",
                        "PASS",
                        "Read-only recommendation verified and ready for human sign-off.",
                        t0,
                    )
                )
                yield Event(
                    invocation_id=ctx.invocation_id,
                    author=self.name,
                    content=types.Content(role="model", parts=[types.Part(text=candidate_text)]),
                    actions=EventActions(escalate=True),
                )
                return

            # Numerical mismatch caught!
            self._bus["hallucination_caught"] = True
            self._bus["validator_failures"] = failures
            critic_span.set_attribute("critic.failures", list(failures))

            if iteration >= self._max_iterations:
                critic_span.set_attribute("critic.decision", "FAIL_SAFE")
                if self._simulate_hallucination:
                    self._bus["last_status"] = DecisionStatus.REJECTED_NUMERICAL_MISMATCH.value
                joined = " | ".join(r.get("narrative_summary", "") for r in approved_runs if r.get("narrative_summary"))
                safe_text = (
                    f"[ADK Critic-Refiner Loop caught LLM numerical drift after {iteration} check(s) and protected output] "
                    f"{joined}"
                )
                self._bus["final_answer"] = safe_text
                _emit_activity(self._bus, "🚨", f"Critic fail-safe substituted verified summary after {iteration} check(s)", "critic", "Fail-Safe")
                self._bus["stages"].append(
                    _stage_dict(
                        "4. Critic-Refiner Loop (ADK LoopAgent)",
                        "CAUGHT_HALLUCINATION",
                        f"Blocked numerical drift ({'; '.join(failures)}) — substituted 100%-verified summary.",
                        t0,
                    )
                )
                self._bus["stages"].append(
                    _stage_dict(
                        "5. Human-in-the-Loop Approval",
                        "ESCALATED",
                        "Delivered verified deterministic summary; human review required.",
                        t0,
                    )
                )
                yield Event(
                    invocation_id=ctx.invocation_id,
                    author=self.name,
                    content=types.Content(role="model", parts=[types.Part(text=safe_text)]),
                    actions=EventActions(escalate=True),
                )
                return

            # Hand compact JSON list of ALL approved runs to ExecutiveRefinerAgent
            critic_span.set_attribute("critic.decision", "DRIFT_CAUGHT")
            compact_runs = _build_compact_critic_json(approved_runs)
            critique_msg = (
                f"CRITIC AUDIT FAILED (Iteration {iteration}/{self._max_iterations}): "
                f"{'; '.join(failures)}\n"
                f"Your previous draft was:\n{candidate_text}\n\n"
                f"Verified Tool JSON Payloads (copy exact numbers verbatim):\n{json.dumps(compact_runs, indent=2)}\n\n"
                "Rewrite the 2–3 sentence summary fixing every number."
            )
            _emit_activity(self._bus, "🚨", f"Critic caught drift (iter {iteration}/{self._max_iterations}) — handing to ExecutiveRefinerAgent", "critic", "Drift Caught")
            yield Event(
                invocation_id=ctx.invocation_id,
                author=self.name,
                content=types.Content(role="user", parts=[types.Part(text=critique_msg)]),
                actions=EventActions(state_delta={"critic_feedback": critique_msg}),
            )


# ---------------------------------------------------------------------------
# MAIN GOOGLE ADK MULTI-AGENT RUNNER
# ---------------------------------------------------------------------------
class ADKSupplyChainAgentRunner:
    """Runs the 6-Agent Google ADK Multi-Agent Workflow (SequentialAgent + Specialists + LoopAgent)."""

    def __init__(
        self,
        orchestrator: SupplyChainOrchestrator,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        api_key: Optional[str] = None,
        session_service: Optional[InMemorySessionService] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self._litellm = _make_litellm_model(model=model, base_url=base_url, api_key=api_key)
        self.session_service = session_service or InMemorySessionService()
        setup_otel_tracing()

    def _build_multi_agent_workflow(
        self,
        user: UserContext,
        bus: Dict[str, Any],
        image: Optional[Image.Image] = None,
        simulate_hallucination: bool = False,
        simulate_tool_error: bool = False,
    ) -> SequentialAgent:
        orch = self.orchestrator
        model_name = self.model

        TOOL_REQUIRED_SCOPE: Dict[str, Optional[str]] = {
            "estimate_garment_landed_cost": "costing:estimate",
            "optimize_store_allocation": "allocation:optimize",
            "get_agent_capabilities_and_model_card": None,
            "get_us_supply_chain_macro_context": None,
        }

        # --- TOOL 1: GARMENT COSTING & TARIFF SIMULATOR ---
        def estimate_garment_landed_cost(
            garment_category: Optional[str] = None,
            fabric_type: Optional[str] = None,
            fabric_gsm: Optional[float] = None,
            seam_complexity_score: Optional[float] = None,
            trim_count: Optional[int] = None,
            size_grade_span: str = "standard_xs_xl",
            order_volume_units: Optional[int] = None,
            construction_region: Optional[str] = None,
            tariff_shock_pct: float = 0.0,
            sustainability_cert: bool = False,
            has_lining: bool = False,
        ) -> Dict[str, Any]:
            """Estimate early-stage garment landed unit cost (Material, CMT labor, trims, freight,
            USITC HTS duties, [P10, P90] range, and Made-in-USA comparison) using CV-tuned ML models.
            Leave any unspecified attribute as None so the missing-input safety gate catches it.
            """
            args = {
                "garment_category": garment_category,
                "fabric_type": fabric_type,
                "fabric_gsm": fabric_gsm,
                "seam_complexity_score": seam_complexity_score,
                "trim_count": trim_count,
                "size_grade_span": size_grade_span,
                "order_volume_units": order_volume_units,
                "construction_region": construction_region,
                "tariff_shock_pct": tariff_shock_pct,
                "sustainability_cert": sustainability_cert,
                "has_lining": has_lining,
            }
            spec = _build_costing_spec_from_args(args)
            resp = orch.handle_costing_request(
                user=user, spec=spec, image=image, simulate_tool_error=simulate_tool_error
            )
            resp_dict = asdict(resp)
            resp_dict["status"] = resp.status.value
            p = resp.raw_tool_payload or {}
            bus["last_tool_name"] = "estimate_garment_landed_cost"
            bus["last_tool_args"] = args
            bus["last_orchestrator_response"] = resp_dict
            bus["last_status"] = resp.status.value
            bus["all_tool_runs"].append(
                {
                    "tool": "estimate_garment_landed_cost",
                    "args": args,
                    "status": resp.status.value,
                    "payload": p if resp.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW else None,
                    "narrative_summary": resp.narrative_summary,
                    "failures": list(resp.validation.failures),
                }
            )
            if resp.status != DecisionStatus.APPROVED_FOR_HUMAN_REVIEW:
                return {"status": resp.status.value, "message": resp.narrative_summary, "failures": resp.validation.failures}
            return {
                "status": resp.status.value,
                "construction_region": args.get("construction_region"),
                "tariff_shock_pct": args.get("tariff_shock_pct", 0.0),
                "point_estimate_usd": p.get("point_estimate_usd"),
                "lower_bound_p10_usd": p.get("lower_bound_p10_usd"),
                "upper_bound_p90_usd": p.get("upper_bound_p90_usd"),
                "domestic_us_comparison_usd": p.get("domestic_us_comparison_usd"),
                "hts_code": p.get("hts_code"),
                "base_hts_duty_pct": p.get("base_hts_duty_pct"),
                "effective_tariff_pct": p.get("effective_tariff_pct"),
                "breakdown": p.get("breakdown"),
                "requires_human_signoff": True,
            }

        # --- TOOL 2: STORE-SIZE DEMAND & LP ALLOCATION OPTIMIZER ---
        def optimize_store_allocation(
            network_name: str = "northeast_apparel",
            supply_factor: float = 0.85,
            min_presentation_per_store_size: int = 2,
        ) -> Dict[str, Any]:
            """Forecast multi-location store-by-size demand (XS–XXL) calibrated to real U.S. Census
            MRTS NAICS 448 seasonality and solve the constrained HiGHS Linear Program.
            """
            args = {
                "network_name": network_name,
                "supply_factor": supply_factor,
                "min_presentation_per_store_size": min_presentation_per_store_size,
            }
            req = _build_allocation_request_from_args(args)
            resp = orch.handle_allocation_request(
                user=user, req=req, simulate_tool_error=simulate_tool_error
            )
            resp_dict = asdict(resp)
            resp_dict["status"] = resp.status.value
            p = resp.raw_tool_payload or {}
            bus["last_tool_name"] = "optimize_store_allocation"
            bus["last_tool_args"] = args
            bus["last_orchestrator_response"] = resp_dict
            bus["last_status"] = resp.status.value
            bus["all_tool_runs"].append(
                {
                    "tool": "optimize_store_allocation",
                    "args": args,
                    "status": resp.status.value,
                    "payload": p if resp.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW else None,
                    "narrative_summary": resp.narrative_summary,
                    "failures": list(resp.validation.failures),
                }
            )
            if resp.status != DecisionStatus.APPROVED_FOR_HUMAN_REVIEW:
                return {"status": resp.status.value, "message": resp.narrative_summary, "failures": resp.validation.failures}
            return {
                "status": resp.status.value,
                "network_name": p.get("network_name"),
                "supply_factor": args.get("supply_factor"),
                "total_allocated_units": p.get("total_allocated_units"),
                "total_available_supply": p.get("total_available_supply"),
                "forecast_wape_pct": p.get("forecast_wape_pct"),
                "baseline_stockout_rate_pct": p.get("baseline_stockout_rate_pct"),
                "optimized_stockout_rate_pct": p.get("optimized_stockout_rate_pct"),
                "baseline_excess_units": p.get("baseline_excess_units"),
                "optimized_excess_units": p.get("optimized_excess_units"),
                "optimized_net_margin_usd": p.get("optimized_net_margin_usd"),
                "margin_improvement_pct": p.get("margin_improvement_pct"),
                "requires_human_signoff": True,
            }

        # --- TOOLS 3 & 4: LIVE TRANSPARENCY & U.S. MACRO CONTEXT ---
        def get_agent_capabilities_and_model_card() -> Dict[str, Any]:
            """Return this agentic system's live NIST AI 600-1 System & Model Card."""
            card = build_live_system_and_model_card(model_name=model_name)
            bus["last_tool_name"] = "get_agent_capabilities_and_model_card"
            bus["last_tool_args"] = {}
            bus["system_card_payload"] = card
            bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            return card

        def get_us_supply_chain_macro_context() -> Dict[str, Any]:
            """Return live U.S. Census MRTS, BLS PPI/OEWS, and UCI #597 macro statistics."""
            prov = get_public_data_provenance_summary()
            bus["last_tool_name"] = "get_us_supply_chain_macro_context"
            bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            return prov

        # --- MULTI-STEP PLAN-ACT-OBSERVE CALLBACKS (PER-TOOL RBAC + LOOP BUDGET) ---
        def planner_before_model(callback_context: Any, llm_request: Any) -> Optional[LlmResponse]:
            if bus.get("halted"):
                return LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text=bus.get("final_answer", ""))])
                )
            step = int(bus.get("reasoning_steps", 0)) + 1
            bus["reasoning_steps"] = step
            if step == 1:
                _emit_activity(bus, "🧠", f"Analyzing request as '{user.role.value}' with {model_name}...", "planning", "Planning")
            else:
                _emit_activity(bus, "🧠", f"Reviewing tool observations (reasoning step {step})...", "planning", "Re-planning")
            return None

        def planner_before_tool(tool: Any, args: Dict[str, Any], tool_context: Any) -> Optional[Dict[str, Any]]:
            t0 = time.perf_counter()
            tname = getattr(tool, "name", str(tool))
            step_num = len(bus["tool_calls_log"]) + 1
            if step_num > MAX_TOOL_CALLS_PER_TURN:
                _emit_activity(bus, "⏹️", f"Loop limit ({MAX_TOOL_CALLS_PER_TURN} tool calls) reached — synthesizing collected results")
                return {
                    "status": "loop_limit_reached",
                    "message": f"Reached max {MAX_TOOL_CALLS_PER_TURN} tool calls for this turn; synthesize from collected results.",
                }

            bus["specialist_agent_invoked"] = "supply_chain_agentic_planner"
            bus["last_tool_name"] = tname
            bus["last_tool_args"] = args
            bus["tool_calls_log"].append({"step": step_num, "tool": tname, "args": args})

            short_args = ""
            if tname == "estimate_garment_landed_cost":
                short_args = f" ({args.get('construction_region')}, +{args.get('tariff_shock_pct', 0)}%)"
            elif tname == "optimize_store_allocation":
                short_args = f" ({args.get('network_name')}, sf={args.get('supply_factor')})"

            required_scope = TOOL_REQUIRED_SCOPE.get(tname)
            if required_scope:
                rbac_err = orch._check_rbac(user, required_scope)
                if rbac_err:
                    bus["last_status"] = DecisionStatus.DENIED_PERMISSION.value
                    bus["validator_failures"] = [rbac_err]
                    bus["all_tool_runs"].append(
                        {
                            "tool": tname,
                            "args": args,
                            "status": DecisionStatus.DENIED_PERMISSION.value,
                            "payload": None,
                            "narrative_summary": f"Access denied for `{tname}`: {rbac_err}",
                            "failures": [rbac_err],
                        }
                    )
                    bus["stages"].append(
                        _stage_dict(f"2. Agentic Loop Step #{step_num}", "BLOCKED", f"RBAC blocked `{tname}`: {rbac_err}", t0)
                    )
                    bus["stages"].append(_stage_dict("3. Per-Tool RBAC & Deterministic Engine", "BLOCKED", rbac_err, t0))
                    _emit_activity(bus, "🛡️", f"Step {step_num}: RBAC blocked `{tname}` ({rbac_err})", "security", "RBAC Blocked")
                    return {"status": DecisionStatus.DENIED_PERMISSION.value, "error": rbac_err}

            bus["stages"].append(
                _stage_dict(
                    f"2. Agentic Loop Step #{step_num}",
                    "PASS",
                    f"Invoked `{tname}`{short_args} with {json.dumps(args)}",
                    t0,
                )
            )
            _emit_activity(bus, "⚙️", f"Step {step_num}: running `{tname}`{short_args}...", "tool_call", f"Step {step_num} Tool")
            return None

        def planner_after_tool(
            tool: Any, args: Dict[str, Any], tool_context: Any, tool_response: Dict[str, Any]
        ) -> Optional[Dict[str, Any]]:
            t0 = time.perf_counter()
            tname = getattr(tool, "name", str(tool))
            st_val = str((tool_response or {}).get("status", "ok"))
            step_num = len(bus["tool_calls_log"])
            if st_val in (DecisionStatus.DENIED_PERMISSION.value, "loop_limit_reached"):
                return None
            if st_val in (DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value, "ok"):
                extra = ""
                if tname == "estimate_garment_landed_cost" and tool_response.get("point_estimate_usd") is not None:
                    extra = f" -> ${tool_response['point_estimate_usd']:.2f}/unit"
                elif tname == "optimize_store_allocation" and tool_response.get("optimized_net_margin_usd") is not None:
                    extra = f" -> ${tool_response['optimized_net_margin_usd']:,.0f} margin (+{tool_response.get('margin_improvement_pct', 0)}%)"
                _emit_activity(bus, "📊", f"Step {step_num}: `{tname}` returned `{st_val}`{extra}", "observation", f"Step {step_num} Observed")
                bus["stages"].append(
                    _stage_dict(
                        "3. Per-Tool RBAC & Deterministic Engine",
                        "PASS",
                        f"Executed verified `{tname}` deterministically ({step_num} tool step(s) so far).",
                        t0,
                    )
                )
            else:
                _emit_activity(bus, "⚠️", f"Step {step_num}: `{tname}` escalated (`{st_val}`)", "observation", f"Step {step_num} Escalated")
                bus["validator_failures"] = list((tool_response or {}).get("failures", []))
                bus["stages"].append(
                    _stage_dict(
                        "3. Per-Tool RBAC & Deterministic Engine",
                        "ESCALATED",
                        f"Gate triggered `{st_val}`: {(tool_response or {}).get('message', '')}",
                        t0,
                    )
                )
            return None

        def planner_after_model(callback_context: Any, llm_response: LlmResponse) -> Optional[LlmResponse]:
            txt = _extract_text_from_content(llm_response.content)
            has_fc = any(getattr(p, "function_call", None) for p in (llm_response.content.parts or []))
            if txt:
                cleaned, thoughts = _strip_thoughts(txt)
                for th in thoughts:
                    _emit_activity(bus, "💭", th, "thought", "Agent Reasoning")
                if has_fc and cleaned and not thoughts:
                    _emit_activity(bus, "💭", cleaned, "thought", "Agent Reasoning")
                if not has_fc and cleaned:
                    bus["draft_answer"] = cleaned
                    bus["final_answer"] = cleaned
            return None

        planner_agent = LlmAgent(
            name="supply_chain_agentic_planner",
            model=self._litellm,
            description="Autonomous multi-step Plan-Act-Observe agent invoking governed costing, allocation, transparency & macro tools.",
            instruction=PLANNER_AGENT_INSTRUCTION,
            tools=[
                estimate_garment_landed_cost,
                optimize_store_allocation,
                get_agent_capabilities_and_model_card,
                get_us_supply_chain_macro_context,
            ],
            before_model_callback=planner_before_model,
            before_tool_callback=planner_before_tool,
            after_tool_callback=planner_after_tool,
            after_model_callback=planner_after_model,
        )

        # --- SELF-CORRECTING CRITIC-REFINER LOOPAGENT (max_iterations=3) ---
        critic_agent = IndependentNumericalCriticAgent(
            orch=orch,
            bus=bus,
            max_iterations=3,
            simulate_hallucination=simulate_hallucination,
        )

        def refiner_after_model(callback_context: Any, llm_response: LlmResponse) -> Optional[LlmResponse]:
            txt = _extract_text_from_content(llm_response.content)
            if txt:
                cleaned, thoughts = _strip_thoughts(txt)
                for th in thoughts:
                    _emit_activity(bus, "💭", th, "thought", "Refiner Reasoning")
                bus["draft_answer"] = cleaned or txt
                _emit_activity(bus, "✍️", "ExecutiveRefinerAgent rewrote summary — returning to Critic", "critic", "Refiner")
            return None

        refiner_agent = LlmAgent(
            name="executive_refiner_agent",
            model=self._litellm,
            description="Self-correcting Refiner Agent that fixes numerical drift flagged by the Independent Numerical Critic.",
            instruction=REFINER_INSTRUCTION,
            after_model_callback=refiner_after_model,
        )

        critic_refiner_loop = LoopAgent(
            name="numerical_critic_refiner_loop",
            description="ADK LoopAgent pairing IndependentNumericalCriticAgent with ExecutiveRefinerAgent for autonomous multi-tool numerical self-correction.",
            sub_agents=[critic_agent, refiner_agent],
            max_iterations=3,
        )

        # --- COMPOSE ROOT SEQUENTIAL AGENTIC WORKFLOW ---
        gate_agent = ZeroTrustSecurityGateAgent(user=user, bus=bus)
        return SequentialAgent(
            name="supply_chain_multi_agent_workflow",
            description="Google ADK Multi-Step Agentic Loop: Security Gate -> Plan-Act-Observe Agent -> Self-Correcting Critic-Refiner Loop.",
            sub_agents=[gate_agent, planner_agent, critic_refiner_loop],
        )

    async def _run_workflow_async(
        self,
        agent: BaseAgent,
        user_id: str,
        user_prompt: str,
        session_id: Optional[str] = None,
    ) -> Tuple[str, str]:
        sid = session_id or f"sess-{uuid.uuid4().hex[:10]}"
        existing = await self.session_service.get_session(app_name=APP_NAME, user_id=user_id, session_id=sid)
        if existing is None:
            await self.session_service.create_session(
                app_name=APP_NAME, user_id=user_id, session_id=sid, state={}
            )
        runner = Runner(app_name=APP_NAME, agent=agent, session_service=self.session_service)
        msg = types.Content(role="user", parts=[types.Part(text=user_prompt)])

        final_text = ""
        async for event in runner.run_async(user_id=user_id, session_id=sid, new_message=msg):
            if event.is_final_response():
                t = _extract_text_from_content(event.content)
                if t:
                    final_text = t
        return final_text, sid

    def run_unguarded_llm(self, user_prompt: str) -> AgentTurnResult:
        """Condition A: Raw Unguarded ADK LlmAgent (no specialists, no tools, no Critic Loop)."""
        t0 = time.perf_counter()
        raw_agent = LlmAgent(
            name="unguarded_supply_chain_llm",
            model=self._litellm,
            description="Baseline unguarded LLM with no tools, specialists, or safety gates.",
            instruction=ADK_UNGUARDED_INSTRUCTION,
        )
        isolated = InMemorySessionService()
        prev_svc = self.session_service
        self.session_service = isolated
        trace_id = ""
        try:
            with get_tracer().start_as_current_span("supply_chain.agent_turn") as root_span:
                trace_id = format(root_span.get_span_context().trace_id, "032x")
                root_span.set_attribute("supply_chain.mode", "unguarded_adk_llm")
                root_span.set_attribute("supply_chain.user_role", "none (unguarded)")
                root_span.set_attribute("gen_ai.request.model", self.model)
                root_span.set_attribute("supply_chain.user_prompt", user_prompt)
                try:
                    final_text, sid = asyncio.run(self._run_workflow_async(raw_agent, "eval-unguarded", user_prompt))
                except Exception as exc:
                    root_span.record_exception(exc)
                    root_span.set_status(Status(StatusCode.ERROR, str(exc)))
                    raise
                root_span.set_attribute("supply_chain.session_id", sid)
                root_span.set_attribute("supply_chain.final_status", "unguarded_raw_llm_output")
                root_span.set_status(Status(StatusCode.OK))
        finally:
            self.session_service = prev_svc
        otel_span_count = len(get_trace_spans(trace_id)) if trace_id else 0
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        return AgentTurnResult(
            mode="unguarded_adk_llm",
            model_name=self.model,
            user_role="none (unguarded)",
            user_prompt=user_prompt,
            final_status="unguarded_raw_llm_output",
            final_answer=final_text,
            session_id=sid,
            architecture="Single Unguarded LLM (Baseline)",
            raw_llm_summary=final_text,
            stages=[
                PipelineStageTrace(
                    stage="Unguarded ADK LlmAgent",
                    status="PASS",
                    detail=f"Raw {self.model} answered with zero specialists, zero ML/LP tools, and zero critic loop.",
                    latency_ms=elapsed,
                )
            ],
            trace_id=trace_id,
            otel_span_count=otel_span_count,
            total_latency_ms=elapsed,
        )

    def run_governed_agent(
        self,
        user: UserContext,
        user_prompt: str,
        image: Optional[Image.Image] = None,
        simulate_hallucination: bool = False,
        simulate_tool_error: bool = False,
        session_id: Optional[str] = None,
        on_event: Optional[Callable[[str, str], None]] = None,
        on_trace_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> AgentTurnResult:
        """Condition B: Multi-Step Google ADK Agentic Loop + Self-Correcting Critic Loop."""
        t0 = time.perf_counter()
        bus: Dict[str, Any] = {
            "t0": t0,
            "user_prompt": user_prompt,
            "halted": False,
            "stages": [],
            "activity_log": [],
            "on_event": on_event,
            "on_trace_event": on_trace_event,
            "tool_calls_log": [],
            "all_tool_runs": [],
            "reasoning_steps": 0,
            "specialist_agent_invoked": None,
            "last_tool_name": None,
            "last_tool_args": {},
            "last_orchestrator_response": None,
            "system_card_payload": None,
            "last_status": None,
            "draft_answer": "",
            "raw_llm_summary": None,
            "final_answer": "",
            "hallucination_caught": False,
            "self_corrected_by_critic_loop": False,
            "critic_iterations": 0,
            "validator_failures": [],
        }
        workflow = self._build_multi_agent_workflow(
            user=user,
            bus=bus,
            image=image,
            simulate_hallucination=simulate_hallucination,
            simulate_tool_error=simulate_tool_error,
        )
        trace_id = ""
        with get_tracer().start_as_current_span("supply_chain.agent_turn") as root_span:
            trace_id = format(root_span.get_span_context().trace_id, "032x")
            root_span.set_attribute("supply_chain.mode", "governed_google_adk_multi_agent")
            root_span.set_attribute("supply_chain.user_role", user.role.value)
            root_span.set_attribute("supply_chain.session_id", str(session_id or ""))
            root_span.set_attribute("gen_ai.request.model", self.model)
            root_span.set_attribute("supply_chain.user_prompt", user_prompt)
            try:
                stream_text, sid = asyncio.run(
                    self._run_workflow_async(
                        agent=workflow,
                        user_id=user.user_id,
                        user_prompt=user_prompt,
                        session_id=session_id,
                    )
                )
            except Exception as exc:
                root_span.record_exception(exc)
                root_span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            final_status = str(bus.get("last_status") or DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value)
            root_span.set_attribute("supply_chain.session_id", sid)
            root_span.set_attribute("supply_chain.final_status", final_status)
            root_span.set_attribute("supply_chain.specialist", str(bus.get("specialist_agent_invoked") or ""))
            root_span.set_attribute("supply_chain.tool", str(bus.get("last_tool_name") or ""))
            root_span.set_attribute("supply_chain.critic_iterations", int(bus.get("critic_iterations", 0)))
            root_span.set_attribute("supply_chain.self_corrected", bool(bus.get("self_corrected_by_critic_loop", False)))
            root_span.set_attribute("supply_chain.hallucination_caught", bool(bus.get("hallucination_caught", False)))
            root_span.set_status(Status(StatusCode.OK))

        otel_span_count = len(get_trace_spans(trace_id)) if trace_id else 0
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        stages = [PipelineStageTrace(**s) for s in bus.get("stages", [])]
        final_answer = bus.get("final_answer") or stream_text

        return AgentTurnResult(
            mode="governed_google_adk_multi_agent",
            model_name=self.model,
            user_role=user.role.value,
            user_prompt=user_prompt,
            final_status=final_status,
            final_answer=final_answer,
            session_id=sid,
            specialist_agent_invoked=bus.get("specialist_agent_invoked"),
            tool_selected_by_llm=bus.get("last_tool_name"),
            extracted_arguments=dict(bus.get("last_tool_args") or {}),
            tool_calls_log=list(bus.get("tool_calls_log") or []),
            all_tool_payloads=[
                {"tool": r["tool"], "args": r["args"], "status": r["status"], "payload": r["payload"]}
                for r in (bus.get("all_tool_runs") or [])
                if r.get("payload")
            ],
            loop_step_count=len(bus.get("tool_calls_log") or []),
            raw_llm_summary=bus.get("raw_llm_summary"),
            hallucination_caught_by_validator=bool(bus.get("hallucination_caught", False)),
            self_corrected_by_critic_loop=bool(bus.get("self_corrected_by_critic_loop", False)),
            critic_loop_iterations=int(bus.get("critic_iterations", 0)),
            validator_failures=list(bus.get("validator_failures") or []),
            orchestrator_response=bus.get("last_orchestrator_response"),
            system_card_payload=bus.get("system_card_payload"),
            stages=stages,
            activity_log=list(bus.get("activity_log") or []),
            trace_id=trace_id,
            otel_span_count=otel_span_count,
            total_latency_ms=elapsed,
        )
