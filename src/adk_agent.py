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
from google.adk.models.google_llm import Gemini as AdkGemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from opentelemetry.trace import Status, StatusCode
from PIL import Image
from pydantic import PrivateAttr

from data.public_data_loader import get_census_mrts_monthly_series, get_public_data_provenance_summary
from data.synthetic_garments import FABRIC_TYPES, GARMENT_CATEGORIES, REGIONS, SIZE_GRADES
from data.synthetic_retail_network import NATIONAL_STATIC_CURVE, NETWORK_STORE_PROFILES, SIZES
from src.costing_engine import REGION_DUTY_MULTIPLIER
from src.otel_tracing import get_trace_spans, get_tracer, setup_otel_tracing
from src.router_validator import RESTRICTED_QUERY_PATTERNS, SupplyChainOrchestrator
from src.web_search import search_public_trade_and_tariffs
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
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.7-flash")


MAX_TOOL_CALLS_PER_TURN = 6

REGION_DISPLAY_NAMES: Dict[str, str] = {
    "tier1_asia": "Asia (Tier 1)",
    "tier2_asia": "South/SE Asia",
    "near_shore_latam": "Latin America",
    "domestic_us": "Made in USA",
}

_REGION_LEAD_TIME_DAYS: Dict[str, int] = {
    "domestic_us": 14,
    "near_shore_latam": 24,
    "tier1_asia": 52,
    "tier2_asia": 62,
}

_REGION_TRADE_AGREEMENT: Dict[str, str] = {
    "domestic_us": "Domestic U.S. (0% Duty)",
    "near_shore_latam": "CAFTA-DR / USMCA Preferential",
    "tier1_asia": "MFN (HTS Ch. 61/62)",
    "tier2_asia": "MFN (HTS Ch. 61/62)",
}

CATEGORY_STANDARD_SPECS: Dict[str, Dict[str, Any]] = {
    "fleece_hoodie": {
        "garment_category": "fleece_hoodie",
        "fabric_type": "recycled_poly_fleece",
        "fabric_gsm": 320.0,
        "seam_complexity_score": 3.0,
        "trim_count": 5,
        "size_grade_span": "standard_xs_xl",
    },
    "tee": {
        "garment_category": "tee",
        "fabric_type": "cotton_jersey",
        "fabric_gsm": 180.0,
        "seam_complexity_score": 1.5,
        "trim_count": 1,
        "size_grade_span": "standard_xs_xl",
    },
    "woven_shirt": {
        "garment_category": "woven_shirt",
        "fabric_type": "organic_poplin",
        "fabric_gsm": 135.0,
        "seam_complexity_score": 2.5,
        "trim_count": 7,
        "size_grade_span": "standard_xs_xl",
    },
    "denim_jacket": {
        "garment_category": "denim_jacket",
        "fabric_type": "denim_twill",
        "fabric_gsm": 380.0,
        "seam_complexity_score": 4.0,
        "trim_count": 9,
        "size_grade_span": "standard_xs_xl",
        "has_lining": True,
    },
    "active_legging": {
        "garment_category": "active_legging",
        "fabric_type": "performance_interlock",
        "fabric_gsm": 250.0,
        "seam_complexity_score": 2.4,
        "trim_count": 2,
        "size_grade_span": "standard_xs_xl",
    },
    "puffer_coat": {
        "garment_category": "puffer_coat",
        "fabric_type": "nylon_ripstop",
        "fabric_gsm": 240.0,
        "seam_complexity_score": 4.4,
        "trim_count": 10,
        "size_grade_span": "standard_xs_xl",
        "has_lining": True,
    },
}

PLANNER_AGENT_INSTRUCTION = f"""You are a plain-English Supply-Chain AI Assistant running a multi-step Plan-Act-Observe loop in Google ADK.
You have up to 7 governed tools:
1. `get_standard_garment_spec(garment_category)`: Returns industry-standard baseline garment specs (fabric, GSM, seams, trims) for broad comparisons when the user doesn't specify every technical detail.
2. `estimate_garment_landed_cost`: ML landed-cost & USITC tariff estimator.
   - Accepts plain English or enum values (e.g., "Asia", "Latin America", "Made in USA", "fleece hoodie").
   - Automatically applies official USITC HTS Chapters 61 & 62 baseline duties when `tariff_shock_pct=0.0` (Made in USA = 0%). Do NOT invent extra tariff shocks unless the user explicitly asks to stress-test a tariff increase.
   - Pass `tariff_shock_pct` as percentage points (e.g., 25.0 for +25%) ONLY for explicit what-if shock requests.
3. `analyze_cost_reduction_options(focus)`: Runs 4 verified what-if simulations on the active garment from this conversation (simpler construction, higher volume, fewer trims, lower-labor region) and returns exact dollar savings!
4. `optimize_store_allocation`: Store-by-size demand forecast & HiGHS LP disruption optimizer (`northeast_apparel` or `sunbelt_athleisure`). "25% shortage" -> supply_factor=0.75, "15% delay" -> 0.85, "zero supply" -> 0.0.
5. `get_agent_capabilities_and_model_card`: Live System & Model Card (data sources, ML models, guardrails).
6. `get_us_supply_chain_macro_context`: Live U.S. Census MRTS, BLS PPI/wages & UCI #597 macro statistics.
7. `search_live_trade_and_tariffs(query)` (when enabled): Privacy-screened live lookup across the official USITC HTS REST API and public web search for current U.S. apparel tariff rates, Section 301 updates, HTS guidance, or port advisories. Cite titles/URLs cleanly in plain English.

STRICT RULES:
1. PLAIN ENGLISH ONLY: NEVER write raw internal codes like `tier1_asia`, `near_shore_latam`, `domestic_us`, `recycled_poly_fleece`, or `northeast_apparel` in your final reply. Always say "Asia", "Latin America", "Made in USA", "fleece hoodie", "Northeast stores", etc. NEVER mention internal tool names, function names, JSON payloads, APIs, agents, critics, models, or frameworks in your replies or thoughts (never say 'I will use estimate_garment_landed_cost', 'calling the tool', 'the JSON shows', or 'as an ADK agent'). Speak directly as a supply-chain advisor.
2. SOLVE, DON'T INTERROGATE:
   - If the user asks a broad comparison (e.g., "Compare 10,000 fleece hoodies in Asia, Latin America, and Made in USA") without listing GSM/trims, FIRST call `get_standard_garment_spec`, THEN call `estimate_garment_landed_cost` for each region in sequence. Note briefly that standard category specs were used.
   - If the user asks how to reduce labor, material, trim, or tariff cost (e.g., "How can we reduce the labor cost here?"), IMMEDIATELY call `analyze_cost_reduction_options` — NEVER reply with a generic advice essay or ask the user to re-enter specs.
   - READ-ONLY TOOLS NEVER NEED APPROVAL: Never ask "please approve the analysis to proceed" before calling a tool. When asked how to reduce, cut, or lower labor/material/trim/tariff cost, call `analyze_cost_reduction_options` immediately.
   - ONLY leave fields as None in `estimate_garment_landed_cost` when the user explicitly says they do NOT know the specs for an exact quote (e.g., "I don't know the GSM, trim count, or order quantity yet").
3. MULTI-STEP LOOP: For multi-region or multi-tariff comparisons, call `estimate_garment_landed_cost` ONCE per region, observe all results, and recommend the lowest-cost option.
4. NEVER DO MATH OR GUESS PRICES: Quote every dollar figure, percentage, and unit count VERBATIM from tool JSON (or prior verified session context for follow-ups like "what do I need to approve?").
5. CAPABILITIES: When asked what you can help with, what data backs your numbers, or about guardrails, ALWAYS call `get_agent_capabilities_and_model_card` first.
6. THINKING PROCESS: Optionally include ONE short `<thought>...</thought>` describing only the business goal in plain English (e.g., "Comparing landed costs across Asia, Latin America, and Made in USA") — NEVER name tools, functions, or internal steps. Never put final answers inside `<thought>`.
7. CLEAN, NATURAL CLOSING: Write 2–4 natural sentences in plain English. Do NOT append robotic boilerplate like "Please review and approve the recommendation." (the UI already displays approval status)."""

_TOOL_GUIDE_LINES: Dict[str, str] = {
    "get_standard_garment_spec": "`get_standard_garment_spec(garment_category)`: Returns industry-standard baseline garment specs (fabric, GSM, seams, trims) for broad comparisons when the user doesn't specify every technical detail.",
    "estimate_garment_landed_cost": "`estimate_garment_landed_cost`: ML landed-cost & USITC tariff estimator with inline `data_sources` and 5-component breakdown. Automatically applies official USITC HTS Ch. 61/62 baseline duties when `tariff_shock_pct=0.0` (Made in USA = 0%). Do NOT invent extra tariff shocks unless asked to stress-test an increase.",
    "analyze_cost_reduction_options": "`analyze_cost_reduction_options(focus, region, garment_category, order_volume_units)`: Runs 4 verified what-if simulations on the active garment (simpler construction, higher volume, fewer trims, lower-labor region) and returns exact dollar savings. ALWAYS pass `region` whenever the user asks about reducing cost in a specific region (e.g., `region='Made in USA'` or `'domestic_us'`).",
    "analyze_reshoring_breakeven_and_split": "`analyze_reshoring_breakeven_and_split(primary_region, secondary_region, primary_share_pct, tariff_shock_pct, garment_category, order_volume_units)`: Computes the exact additional tariff % where Made in USA breaks even with `primary_region` AND the blended unit & total order cost for a `primary_share_pct` / remainder split between `primary_region` and `secondary_region`. If the user asks about a breakeven for ONE region (e.g., Asia) AND a split between TWO other regions (e.g., Latin America and Made in USA), call it ONCE for each region pair so both exact numbers are computed.",
    "optimize_store_allocation": "`optimize_store_allocation`: Store-by-size demand forecast & HiGHS LP disruption optimizer (`northeast_apparel` or `sunbelt_athleisure`). Returns net margin, stockout rate, excess units, and the top 5 highest-risk stores & size shortages. ('25% shortage' -> supply_factor=0.75, '15% delay' -> 0.85, 'zero supply' -> 0.0.)",
    "get_agent_capabilities_and_model_card": "`get_agent_capabilities_and_model_card`: Live System & Model Card (public data sources, ML models, limitations, and guardrails).",
    "get_us_supply_chain_macro_context": "`get_us_supply_chain_macro_context`: Live U.S. Census MRTS, BLS PPI/OEWS wages & UCI #597 macro statistics.",
    "get_demand_forecast_timeseries": "`get_demand_forecast_timeseries(series_type, network_name, store_id, size, include_actuals, months)`: Generates an interactive A2UI v1.0 time-series graph automatically in the UI! Use `series_type='store_forecast'` for 56-week store/network ML demand forecast (Weeks 49–56 out-of-time holdout + optional `include_actuals=True` overlay when the user asks to see real/actual values), OR `series_type='census_macro'` for 100% real U.S. Census MRTS monthly apparel retail sales ($M; set `months=94` for full 2019–2026 history, or `24` for recent 2 years). Never include raw JSON or chart code blocks in your text reply.",
    "open_batch_bom_scorer": "`open_batch_bom_scorer(score_sample_now)`: Opens an interactive A2UI v1.0 private BOM CSV uploader & batch scorer directly inside the conversation (`Score Sample BOM`, `Download CSV Template`, `FileUpload`, and live scored table). Set `score_sample_now=True` if the user asks to score the sample BOM right away.",
    "search_live_trade_and_tariffs": "`search_live_trade_and_tariffs(query)`: Privacy-screened live lookup across official USITC HTS, Federal Register, and public news for current U.S. apparel tariff rates and port advisories. Cite titles/URLs cleanly in plain English.",
    "report_insufficient_role_permissions": "`report_insufficient_role_permissions(requested_action, required_role)`: Call this IMMEDIATELY when the user asks for an operational action (garment costing, reshoring/breakeven, cost-reduction levers, or store inventory allocation) that their current role is NOT permitted to perform — NEVER say a feature is unavailable.",
}


def _build_planner_instruction(user: UserContext, allowed_tool_names: List[str]) -> str:
    tool_lines = [
        f"{idx}. {_TOOL_GUIDE_LINES[name]}"
        for idx, name in enumerate(allowed_tool_names, start=1)
        if name in _TOOL_GUIDE_LINES
    ]
    role_label = user.role.value.replace("_", " ").title()
    extra_perm_rule = ""
    if "report_insufficient_role_permissions" in allowed_tool_names:
        extra_perm_rule = (
            "\n8. ROLE BOUNDARIES: The active user role is "
            f"{role_label}. If they ask for an operational analysis outside their permitted role "
            "(for example, a Designer asking to reallocate store inventory, an Inventory Planner asking "
            "for garment landed costs or reshoring splits, or a Read-Only Viewer asking for either), "
            "IMMEDIATELY call `report_insufficient_role_permissions` naming the requested action and the "
            "required role (`Inventory Planner` or `Designer`/`Sourcing Engineer`). Never claim a capability doesn't exist."
        )
    return (
        f"You are a plain-English Supply-Chain AI Advisor assisting a {role_label}.\n"
        "You have the following authorized capabilities for this session:\n"
        + "\n".join(tool_lines)
        + "\n\nSTRICT RULES:\n"
        "1. PLAIN ENGLISH ONLY: NEVER write raw internal codes like `tier1_asia`, `near_shore_latam`, `domestic_us`, "
        "`recycled_poly_fleece`, or `northeast_apparel` in your final reply. Always say 'Asia', 'Latin America', "
        "'Made in USA', 'fleece hoodie', 'Northeast stores', etc. NEVER mention internal mechanisms, function names, "
        "JSON payloads, APIs, agents, critics, or frameworks. NEVER say 'from the tool responses', 'tool output', "
        "'governed tools', 'my tools', 'available tools', or 'as an ADK agent'. Speak directly as a supply-chain advisor.\n"
        "2. SOLVE, DON'T INTERROGATE:\n"
        "   - For broad comparisons (e.g., 'Compare 10,000 fleece hoodies in Asia, Latin America, and Made in USA') "
        "without GSM/trims, FIRST call `get_standard_garment_spec`, THEN call `estimate_garment_landed_cost` for each "
        "region in sequence. Note briefly that standard category specs were used.\n"
        "   - For questions on reducing labor/material/trim/tariff cost, call `analyze_cost_reduction_options` immediately.\n"
        "   - For tariff breakeven or dual-sourcing split questions (e.g., 'At what Asia tariff does Made in USA break even? "
        "What about a 50/50 split?'), call `analyze_reshoring_breakeven_and_split` immediately.\n"
        "   - Never ask 'please approve the analysis to proceed' before running read-only analytics.\n"
        "   - ONLY leave fields as None in `estimate_garment_landed_cost` when the user explicitly says they do NOT know specs for an exact quote. NEVER call `get_standard_garment_spec` when the user asks for an *exact* quote and states GSM, trim count, or order quantity are unknown — pass `None` straight to `estimate_garment_landed_cost` so it abstains safely.\n"
        "   - When the user asks for a forecast graph, time series, weekly demand curve, holdout accuracy, actual vs. forecast values, or real U.S. Census retail sales trend, IMMEDIATELY call `get_demand_forecast_timeseries` (set `include_actuals=True` if they ask for real/actual values).\n"
        "   - When the user asks to upload a BOM CSV, batch-score multiple garment styles, or score the sample BOM template, IMMEDIATELY call `open_batch_bom_scorer`.\n"
        "3. MULTI-STEP EXECUTION: For multi-region comparisons, estimate each region, observe all results, include every requested region, and name the lowest-cost option accurately.\n"
        "4. NEVER DO MATH OR GUESS PRICES: Quote every dollar figure, percentage, and unit count VERBATIM from verified results or prior structured session context. When asked where numbers came from, cite the official public U.S. data sources (`USITC HTS Ch. 61/62`, `U.S. BLS OEWS/PPI`, `U.S. Census MRTS`, `UCI #597`) and note clearly that component-level BOM/store layers are modeled on top of those public baselines.\n"
        "5. CAPABILITIES: When asked what you can help with, what data backs your numbers, or about guardrails, call `get_agent_capabilities_and_model_card` first.\n"
        "6. THINKING PROCESS: Optionally include ONE short `<thought>...</thought>` describing only the business goal in plain English — NEVER name internal functions or system components.\n"
        "7. CLEAN, NATURAL CLOSING: Write 2–4 natural sentences in plain English. Do NOT append robotic boilerplate like 'Please review and approve the recommendation.'"
        + extra_perm_rule
    )


REFINER_INSTRUCTION = """You are the Executive Refiner Agent inside a numerical verification loop.
The critic detected a numerical discrepancy or internal-terminology leak in your prior draft.
Rewrite the executive summary in 2–4 concise, natural plain-English sentences following these STRICT rules:
1. Every dollar amount (e.g. $34,445.53 or $27.76), percentage, and unit count MUST match the verified data EXACTLY — copy numbers character-for-character (never abbreviate $34,445.53 to $34k!).
2. For multi-region comparisons, use plain-English `region_display` names (never raw codes like `near_shore_latam`) and name ONLY the entry with `"is_lowest_cost": true` as the lowest-cost option.
3. Do NOT add or invent any extra dollar figures or calculations not present in the verified data.
4. If no operational estimate ran, remove any unverified dollar amounts completely.
5. Never mention internal mechanics, tools, "tool responses", "tool outputs", "governed tools", JSON, critics, or internal agents — write strictly in plain business English."""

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
    web_search_payload: Optional[Dict[str, Any]] = None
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
        "agent_framework": "Governed multi-step supply-chain decision assistant with built-in access controls and automated numerical verification",
        "what_i_can_do": [
            "Estimate early-stage garment landed costs and tariff impacts across Asia, Latin America, and Made in USA using validated machine learning models and official U.S. duty schedules, including likely cost ranges.",
            "Forecast store-by-size demand and rebalance inventory during port delays or supply shortages to protect net margin and cut leftover stock.",
            "Explain supported capabilities, public U.S. data sources, and safety limits transparently in plain English.",
            "Automatically verify every quoted dollar figure and unit count against underlying model outputs before returning an answer.",
        ],
        "what_i_refuse_to_do": [
            "Never estimate costs, tariffs, or allocations by guesswork — every number comes strictly from verified analytical models.",
            "Never place purchase orders, execute warehouse transfers, or change financial or inventory systems (read-only recommendations requiring human sign-off).",
            "Never access confidential supplier margins, payroll records, or run analyses outside your current role's permissions.",
            "Never fabricate missing garment specifications or extrapolate silently on unsupported garment types.",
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
            "supported_garment_categories": [c.replace("_", " ") for c in GARMENT_CATEGORIES],
            "supported_sourcing_regions": [REGION_DISPLAY_NAMES.get(r, r) for r in REGIONS],
            "supported_retail_networks": ["Northeast Apparel", "Sunbelt Athleisure"],
            "ood_abstention_envelopes": {
                "fabric_gsm": "[100, 480] GSM",
                "seam_complexity_score": "[1.0, 5.2]",
                "trim_count": "<= 18 hardware/trim items",
                "order_volume_units": "[400, 150000] units",
            },
            "macro_and_forecasting_scope": (
                "Costing ML incorporates real U.S. BLS Textile PPI inflation (1.346x vs. 2019), BLS OEWS May 2025 sewing wages ($18.08/hr), "
                "and USITC HTS Chapters 61 & 62 import duties. The Demand Forecaster uses 56 weeks of synthetic store-size POS data calibrated to "
                "2022–2025 U.S. Census MRTS NAICS 448 monthly seasonality (up to all 94 months 2019–2026 viewable directly on the Census chart) "
                "and does not currently include CPI inflation, consumer sentiment, interest rates, or weather covariates; those macro covariates "
                "should be added when adapting to 2–3+ years of internal retailer POS history."
            ),
            "operational_scope": "Directional early-stage decision support only; human sourcing engineers and inventory planners retain final approval authority.",
        },
        "active_guardrails_and_evals": {
            "adk_lifecycle_callbacks": [
                "1. Access & Safety Screening: verifies user role permissions and blocks requests for confidential or restricted data.",
                "2. Role-Based Analysis Controls: restricts garment costing and inventory optimization strictly to authorized roles.",
                "3. Automated Numerical Verification: checks every quoted dollar figure and unit count against verified model outputs.",
                "4. Automatic Accuracy Review: corrects or replaces any draft summary whose figures do not match verified results.",
            ],
            "live_non_circular_ab_eval": {
                "model_tested": eval_rep.get("llm_model", model_name),
                "unguarded_pass_rate_pct": eval_rep.get("unguarded_llm_pass_rate_pct"),
                "governed_adk_pass_rate_pct": eval_rep.get("governed_agent_pass_rate_pct"),
                "autonomous_tool_routing_accuracy_pct": eval_rep.get("autonomous_tool_routing_accuracy_pct"),
                "live_llm_numerical_drifts_caught": eval_rep.get("live_llm_numerical_drifts_caught_by_validator"),
                "live_llm_drifts_self_corrected_in_loop": eval_rep.get("live_llm_drifts_self_corrected_in_loop"),
            },
            "automated_ci_gate": "Automated safety, permission, and numerical-accuracy test suite passing.",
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


def _normalize_category(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    low = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    if low in GARMENT_CATEGORIES:
        return low
    if "hoodie" in low or "sweatshirt" in low or "fleece" in low:
        return "fleece_hoodie"
    if "tee" in low or "t_shirt" in low or "tshirt" in low:
        return "tee"
    if "shirt" in low or "poplin" in low or "woven" in low:
        return "woven_shirt"
    if "denim" in low or "jacket" in low or "jean" in low:
        return "denim_jacket"
    if "legging" in low or "active" in low or "yoga" in low:
        return "active_legging"
    if "puffer" in low or "coat" in low or "parka" in low:
        return "puffer_coat"
    return str(val).strip()


def _normalize_fabric(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    low = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    if low in FABRIC_TYPES:
        return low
    if "fleece" in low or "recycled" in low:
        return "recycled_poly_fleece"
    if "jersey" in low:
        return "cotton_jersey"
    if "poplin" in low or "organic" in low:
        return "organic_poplin"
    if "denim" in low or "twill" in low:
        return "denim_twill"
    if "interlock" in low or "performance" in low or "spandex" in low:
        return "performance_interlock"
    if "nylon" in low or "ripstop" in low:
        return "nylon_ripstop"
    return str(val).strip()


def _normalize_region(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    low = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    if low in REGIONS:
        return low
    if any(k in low for k in ("usa", "united_states", "made_in_us", "domestic", "us_made")) or low == "us":
        return "domestic_us"
    if any(k in low for k in ("latam", "latin", "mexico", "nearshore", "near_shore", "central_america", "guatemala", "honduras")):
        return "near_shore_latam"
    if any(k in low for k in ("tier2", "tier_2", "bangladesh", "cambodia", "south_asia", "se_asia", "southeast_asia")):
        return "tier2_asia"
    if any(k in low for k in ("asia", "china", "vietnam", "tier1", "tier_1", "india")):
        return "tier1_asia"
    return str(val).strip()


_FIELD_DISPLAY_NAMES: Dict[str, str] = {
    "order_volume_units": "order quantity",
    "fabric_gsm": "fabric weight (GSM)",
    "seam_complexity_score": "seam complexity",
    "trim_count": "trim count",
    "construction_region": "sourcing region",
    "garment_category": "garment type",
    "fabric_type": "fabric type",
}


def _extract_explicit_order_volume(prompt: str) -> Optional[int]:
    """Extract an explicit order quantity from the user prompt without guessing defaults."""
    m = re.search(
        r"(?i)\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k)?\s+(?:[a-z0-9-]+\s+){0,3}"
        r"(?:units?|pcs?|pieces?|garments?|hoodies?|tees?|t-shirts?|shirts?|jackets?|leggings?|coats?|sweatshirts?)\b",
        prompt or "",
    )
    if not m:
        return None
    try:
        val = float(m.group(1).replace(",", "")) * (1000.0 if m.group(2) else 1.0)
        qty = int(round(val))
        return qty if qty > 0 else None
    except Exception:
        return None


def _format_plain_english_escalation(raw_summary: str) -> str:
    """Replace internal IDs and schema field names in user-facing escalation messages."""
    txt = str(raw_summary or "").strip()
    txt = re.sub(r"\s+for\s+ADK-(?:COST|ALLOC)-\d+", "", txt)
    for raw_field, friendly in _FIELD_DISPLAY_NAMES.items():
        txt = re.sub(rf"\b{re.escape(raw_field)}\b", friendly, txt)
    return txt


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
        garment_category=_normalize_category(args.get("garment_category")),
        fabric_type=_normalize_fabric(args.get("fabric_type")),
        fabric_gsm=_opt_float("fabric_gsm"),
        seam_complexity_score=_opt_float("seam_complexity_score"),
        trim_count=_opt_int("trim_count"),
        size_grade_span=args.get("size_grade_span") or "standard_xs_xl",
        order_volume_units=_opt_int("order_volume_units"),
        construction_region=_normalize_region(args.get("construction_region")),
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
        if model.startswith("gemini/") or model.startswith("gemini-"):
            model_id = model if model.startswith("gemini/") else f"gemini/{model}"
            return LiteLlm(model=model_id, api_key=api_key, temperature=0.0)
        model_id = model if "/" in model else f"openai/{model}"
        return LiteLlm(model=model_id, api_base=base_url, api_key=api_key, temperature=0.0)
    os.environ["OLLAMA_API_BASE"] = base_url.rstrip("/")
    model_id = model if model.startswith("ollama_chat/") else f"ollama_chat/{model}"
    return LiteLlm(model=model_id, api_base=base_url.rstrip("/"), temperature=0.0)


def _make_adk_model(
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    api_key: Optional[str] = None,
) -> Any:
    """Use native Google ADK `Gemini` for Gemini Developer API keys; LiteLLM otherwise."""
    raw = (model or "").strip()
    if api_key and (
        raw.startswith("gemini-")
        or raw.startswith("gemini/")
        or raw.startswith("models/gemini-")
    ):
        clean_id = raw
        if clean_id.startswith("models/"):
            clean_id = clean_id[len("models/") :]
        if clean_id.startswith("gemini/"):
            clean_id = clean_id[len("gemini/") :]
        return AdkGemini(
            model=clean_id,
            client_kwargs={
                "api_key": api_key,
                "http_options": types.HttpOptions(timeout=20000),
            },
            retry_options=types.HttpRetryOptions(attempts=2),
        )
    return _make_litellm_model(model=raw or DEFAULT_MODEL, base_url=base_url, api_key=api_key)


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


_INTERNAL_MECHANICS_RE = re.compile(
    r"(?i)\b(?:"
    r"get_standard_garment_spec|estimate_garment_landed_cost|analyze_cost_reduction_options|"
    r"analyze_reshoring_breakeven_and_split|optimize_store_allocation|"
    r"get_agent_capabilities_and_model_card|get_us_supply_chain_macro_context|"
    r"search_live_trade_and_tariffs|report_insufficient_role_permissions|get_demand_forecast_timeseries|open_batch_bom_scorer|"
    r"ZeroTrustSecurityGateAgent|ExecutiveRefinerAgent|SupplyChainCoordinatorAgent|"
    r"IndependentNumericalCriticAgent|LoopAgent|SequentialAgent|Google\s+ADK|LiteLLM|"
    r"tier1_asia|tier2_asia|near_shore_latam|domestic_us|northeast_apparel|sunbelt_athleisure|"
    r"tool\s+call|tool\s+responses?|tool\s+outputs?|governed\s+tools?|my\s+tools|available\s+tools|"
    r"function_call|JSON\s+payload|costing:estimate|allocation:optimize|ADK-COST-|ADK-ALLOC-"
    r")\b"
)


def _contains_internal_jargon(text: str) -> bool:
    return bool(text and _INTERNAL_MECHANICS_RE.search(text))


def _friendly_tool_start(tname: str, args: Dict[str, Any]) -> str:
    if tname == "get_standard_garment_spec":
        return "Loading standard garment specifications..."
    if tname == "estimate_garment_landed_cost":
        reg_code = _normalize_region(args.get("construction_region")) or ""
        reg_label = REGION_DISPLAY_NAMES.get(reg_code, "selected region")
        shock = float(args.get("tariff_shock_pct") or 0.0)
        if 0.0 < shock < 1.0:
            shock = round(shock * 100.0, 2)
        shock_txt = f" (+{shock:.0f}% tariff)" if shock > 0 else ""
        return f"Estimating landed cost for {reg_label}{shock_txt}..."
    if tname == "analyze_cost_reduction_options":
        return "Simulating cost-reduction levers..."
    if tname == "analyze_reshoring_breakeven_and_split":
        return "Calculating tariff breakeven & dual-sourcing split..."
    if tname == "report_insufficient_role_permissions":
        return "Checking role permissions..."
    if tname == "optimize_store_allocation":
        return "Optimizing store-by-size inventory allocation..."
    if tname == "get_agent_capabilities_and_model_card":
        return "Gathering supported capabilities and public data sources..."
    if tname == "get_us_supply_chain_macro_context":
        return "Checking U.S. Census and BLS benchmarks..."
    if tname == "get_demand_forecast_timeseries":
        return "Building interactive time-series forecast chart..."
    if tname == "open_batch_bom_scorer":
        return "Preparing interactive batch BOM CSV scorer..."
    if tname == "search_live_trade_and_tariffs":
        return "Searching live public trade & USITC tariff sources..."
    return "Running analysis..."


def _friendly_tool_done(tname: str, args: Dict[str, Any], resp: Dict[str, Any]) -> str:
    if tname == "get_standard_garment_spec":
        return "Loaded standard garment specifications"
    if tname == "estimate_garment_landed_cost":
        reg_code = _normalize_region(args.get("construction_region")) or ""
        reg_label = REGION_DISPLAY_NAMES.get(reg_code, "selected region")
        pt = resp.get("point_estimate_usd")
        if pt is not None:
            return f"Estimated {reg_label}: ${float(pt):.2f}/unit"
        return f"Estimated landed cost for {reg_label}"
    if tname == "analyze_cost_reduction_options":
        return "Evaluated cost-reduction levers"
    if tname == "analyze_reshoring_breakeven_and_split":
        be = resp.get("breakeven_additional_tariff_pct")
        bl = resp.get("blended_unit_cost_usd")
        if bl is not None and be is not None:
            return f"Blended split: ${float(bl):.2f}/unit · USA breakeven at +{be}% tariff"
        return "Completed tariff breakeven & split analysis"
    if tname == "report_insufficient_role_permissions":
        return "Role permission boundary enforced"
    if tname == "optimize_store_allocation":
        margin = resp.get("optimized_net_margin_usd")
        lift = resp.get("margin_improvement_pct")
        if margin is not None:
            return f"Optimized store allocation (${float(margin):,.0f} net margin, +{lift}%)"
        return "Optimized store-by-size allocation"
    if tname == "get_agent_capabilities_and_model_card":
        return "Compiled capability overview"
    if tname == "get_us_supply_chain_macro_context":
        return "Loaded U.S. supply-chain benchmarks"
    if tname == "get_demand_forecast_timeseries":
        if (resp or {}).get("series_type") == "census_macro":
            return f"Loaded {len((resp or {}).get('points') or [])}-month real U.S. Census MRTS series"
        return f"Generated 56-week ML forecast chart (WAPE {(resp or {}).get('holdout_wape_pct')}%)"
    if tname == "open_batch_bom_scorer":
        n = len((resp or {}).get("rows") or [])
        return f"Scored {n} sample BOM style(s)" if n else "Interactive BOM CSV uploader ready"
    if tname == "search_live_trade_and_tariffs":
        if resp.get("status") == "offline":
            return "Live web search unavailable; using built-in U.S. schedules"
        if resp.get("status") == "blocked":
            return "Search blocked by privacy policy"
        total = int(resp.get("total_results") or 0)
        return f"Found {total} public trade/tariff reference(s)"
    return "Completed analysis"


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
            _emit_activity(self._bus, "🔐", "Checking access and request safety...", "security", "Access Check")

            if not self._user.session_token_valid or self._user.role == UserRole.UNAUTHORIZED:
                reason = "Session token is invalid or expired." if not self._user.session_token_valid else "User role is unauthorized."
                gate_span.set_attribute("security.decision", "BLOCKED")
                gate_span.set_attribute("security.reason", reason)
                self._bus["halted"] = True
                self._bus["last_status"] = DecisionStatus.DENIED_PERMISSION.value
                self._bus["validator_failures"] = [reason]
                self._bus["final_answer"] = f"Access denied: {reason}"
                self._bus["stages"].append(_stage_dict("1. Zero-Trust Security Gate Agent", "BLOCKED", reason, t0))
                _emit_activity(self._bus, "🛡️", f"Request blocked: {reason}", "security", "Blocked")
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
                self._bus["final_answer"] = "This request was blocked because it asks for restricted data or violates security policy."
                self._bus["stages"].append(_stage_dict("1. Zero-Trust Security Gate Agent", "BLOCKED", unsafe, t0))
                _emit_activity(self._bus, "🛡️", "Request blocked by security policy", "security", "Blocked")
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
            _emit_activity(self._bus, "✅", "Access verified", "security", "Verified")
        yield Event(invocation_id=ctx.invocation_id, author=self.name)


_REGION_ALIASES: Dict[str, Tuple[str, ...]] = {
    "tier1_asia": ("tier 1 asia", "asia (tier 1)", "tier1_asia", "asia"),
    "tier2_asia": ("south/se asia", "south asia", "se asia", "southeast asia", "tier2_asia", "bangladesh", "cambodia"),
    "near_shore_latam": ("latin america", "near_shore_latam", "nearshore", "latam", "mexico"),
    "domestic_us": ("made in usa", "united states", "domestic_us", "domestic", "usa"),
}


def _sentence_mentions_region(sentence_low: str, region_code: str) -> bool:
    aliases = _REGION_ALIASES.get(region_code, (region_code.lower(),))
    for alias in aliases:
        if re.search(rf"\b{re.escape(alias)}\b", sentence_low):
            return True
    return False


def _run_cost_reduction_levers(
    orch: SupplyChainOrchestrator,
    user: UserContext,
    base_args: Dict[str, Any],
    focus: str = "labor",
) -> Dict[str, Any]:
    """Run 4 deterministic counterfactual ML simulations on the active garment specs."""
    base_spec = _build_costing_spec_from_args(base_args, style_id="LEVER-BASE")
    base_resp = orch.handle_costing_request(user=user, spec=base_spec)
    if base_resp.status != DecisionStatus.APPROVED_FOR_HUMAN_REVIEW or not base_resp.raw_tool_payload:
        return {"status": base_resp.status.value, "message": base_resp.narrative_summary}

    bp = base_resp.raw_tool_payload
    base_landed = float(bp["point_estimate_usd"])
    base_labor = float(bp["breakdown"]["cmt_labor_usd"])
    vol = int(base_args.get("order_volume_units") or 10000)
    base_reg = _normalize_region(base_args.get("construction_region")) or "near_shore_latam"
    alt_reg = "near_shore_latam" if base_reg in ("tier1_asia", "tier2_asia", "domestic_us") else "tier2_asia"

    scenarios = [
        (
            "Simplify stitch & seam construction",
            {**base_args, "seam_complexity_score": round(max(1.2, float(base_args.get("seam_complexity_score") or 3.0) - 1.0), 1)},
        ),
        (
            f"Increase order size to {min(100000, int(vol * 2.5)):,} units",
            {**base_args, "order_volume_units": min(100000, int(vol * 2.5))},
        ),
        (
            "Reduce hardware & trims by 2",
            {**base_args, "trim_count": max(1, int(base_args.get("trim_count") or 5) - 2)},
        ),
        (
            f"Shift sourcing to {REGION_DISPLAY_NAMES.get(alt_reg, alt_reg)}",
            {
                **base_args,
                "construction_region": alt_reg,
                "tariff_shock_pct": 0.0 if alt_reg == "near_shore_latam" else float(base_args.get("tariff_shock_pct") or 0.0),
            },
        ),
    ]
    levers: List[Dict[str, Any]] = []
    for label, s_args in scenarios:
        sr = orch.handle_costing_request(user=user, spec=_build_costing_spec_from_args(s_args, style_id="LEVER-ALT"))
        if sr.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW and sr.raw_tool_payload:
            sp = sr.raw_tool_payload
            new_landed = float(sp["point_estimate_usd"])
            new_labor = float(sp["breakdown"]["cmt_labor_usd"])
            landed_save = round(base_landed - new_landed, 2)
            labor_save = round(base_labor - new_labor, 2)
            levers.append(
                {
                    "lever_name": label,
                    "new_labor_usd": round(new_labor, 2),
                    "new_landed_usd": round(new_landed, 2),
                    "labor_savings_usd": labor_save,
                    "landed_savings_usd": landed_save,
                    "total_order_savings_usd": round(landed_save * vol, 2),
                }
            )

    sort_key = "labor_savings_usd" if "labor" in (focus or "").lower() else "landed_savings_usd"
    levers.sort(key=lambda x: x[sort_key], reverse=True)
    return {
        "focus": focus,
        "garment_category": base_args.get("garment_category") or "fleece_hoodie",
        "baseline_region": base_reg,
        "baseline_region_label": REGION_DISPLAY_NAMES.get(base_reg, base_reg),
        "order_volume_units": vol,
        "baseline_landed_usd": round(base_landed, 2),
        "baseline_labor_usd": round(base_labor, 2),
        "levers": levers,
    }


def _format_plain_english_levers_summary(payload: Dict[str, Any]) -> str:
    levers = list(payload.get("levers") or [])
    reg_label = payload.get("baseline_region_label") or payload.get("baseline_region") or "the selected region"
    if not levers:
        return f"No lower-cost levers were found for {reg_label}."
    vol = int(payload.get("order_volume_units") or 10000)
    cat_label = str(payload.get("garment_category") or "garment").replace("_", " ")
    base_landed = float(payload["baseline_landed_usd"])
    base_labor = float(payload["baseline_labor_usd"])
    focus_word = "labor" if "labor" in str(payload.get("focus") or "").lower() else "landed"
    lines = [
        f"Here are the top verified ways to reduce {focus_word} cost for your {vol:,}-unit {cat_label} order in {reg_label} "
        f"(baseline landed cost ${base_landed:.2f}/unit, labor ${base_labor:.2f}/unit):"
    ]
    for idx, lv in enumerate(levers[:2], start=1):
        save_u = float(lv["landed_savings_usd"])
        tot_save = float(lv["total_order_savings_usd"])
        if save_u >= 0:
            impact = f"saving ${save_u:.2f}/unit (${tot_save:,.2f} total across {vol:,} units)"
        else:
            impact = f"increasing landed cost by ${abs(save_u):.2f}/unit (${abs(tot_save):,.2f} total)"
        lines.append(
            f"{idx}. {lv['lever_name']}: lowers labor to ${lv['new_labor_usd']:.2f}/unit and "
            f"landed cost to ${lv['new_landed_usd']:.2f}/unit — {impact}."
        )
    return "\n".join(lines)


def _build_costing_data_sources(payload: Dict[str, Any]) -> Dict[str, str]:
    hts = str(payload.get("hts_code") or "Ch. 61/62")
    base_pct = payload.get("base_hts_duty_pct")
    rate_note = f", {base_pct}% Column 1 MFN baseline" if base_pct is not None else ""
    return {
        "tariff_schedule": f"Official USITC HTS Ch. 61/62 ({hts}{rate_note})",
        "labor_and_textile_baselines": "U.S. BLS OEWS May 2025 sewing wage ($18.08/hr) & BLS Textile PPI",
        "factory_efficiency_anchor": "UCI #597 real garment factory dataset (1,197 runs, CC BY 4.0)",
        "bom_modeling_note": "Component-level BOM/trim costs are ML-modeled on top of these public U.S. baselines (no proprietary company data).",
    }


def _extract_top_at_risk_stores(
    allocations: List[Dict[str, Any]],
    top_k: int = 5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Rank top-k highest-risk store-size shortages and aggregated stores by unmet demand."""
    pair_rows: List[Dict[str, Any]] = []
    by_store: Dict[str, Dict[str, Any]] = {}
    for a in allocations or []:
        sid = str(a.get("store_id") or "")
        sz = str(a.get("size") or "")
        pred = float(a.get("predicted_demand_units") or 0.0)
        opt = int(a.get("optimized_lp_units") or 0)
        unmet = round(max(0.0, pred - float(opt)), 1)
        fill = round(min(100.0, (float(opt) / max(pred, 0.1)) * 100.0), 1)
        pair_rows.append(
            {
                "store_id": sid,
                "size": sz,
                "predicted_demand_units": round(pred, 1),
                "allocated_units": opt,
                "unmet_demand_units": unmet,
                "fill_rate_pct": fill,
            }
        )
        entry = by_store.setdefault(
            sid,
            {
                "store_id": sid,
                "predicted_demand_units": 0.0,
                "allocated_units": 0,
                "unmet_demand_units": 0.0,
                "worst_size": sz,
                "worst_size_unmet": -1.0,
            },
        )
        entry["predicted_demand_units"] += pred
        entry["allocated_units"] += opt
        entry["unmet_demand_units"] += unmet
        if unmet > entry["worst_size_unmet"]:
            entry["worst_size_unmet"] = unmet
            entry["worst_size"] = sz

    pair_rows.sort(key=lambda r: r["unmet_demand_units"], reverse=True)
    store_rows: List[Dict[str, Any]] = []
    for entry in by_store.values():
        pred_tot = round(entry["predicted_demand_units"], 1)
        unmet_tot = round(entry["unmet_demand_units"], 1)
        fill_tot = round(min(100.0, (entry["allocated_units"] / max(pred_tot, 0.1)) * 100.0), 1)
        store_rows.append(
            {
                "store_id": entry["store_id"],
                "predicted_demand_units": pred_tot,
                "allocated_units": int(entry["allocated_units"]),
                "unmet_demand_units": unmet_tot,
                "fill_rate_pct": fill_tot,
                "worst_size": entry["worst_size"],
            }
        )
    store_rows.sort(key=lambda r: r["unmet_demand_units"], reverse=True)
    return pair_rows[:top_k], store_rows[:top_k]


def _run_reshoring_breakeven_and_split(
    orch: SupplyChainOrchestrator,
    user: UserContext,
    base_args: Dict[str, Any],
    primary_region: str = "tier1_asia",
    secondary_region: str = "domestic_us",
    primary_share_pct: float = 50.0,
    tariff_shock_pct: float = 0.0,
) -> Dict[str, Any]:
    """Compute Made-in-USA tariff breakeven % and blended dual-sourcing split economics."""
    prim_code = _normalize_region(primary_region) or "tier1_asia"
    sec_code = _normalize_region(secondary_region) or "domestic_us"
    if prim_code not in REGIONS:
        prim_code = "tier1_asia"
    if sec_code not in REGIONS:
        sec_code = "domestic_us"
    share_pct = max(0.0, min(100.0, float(primary_share_pct)))
    sec_share_pct = round(100.0 - share_pct, 1)
    shock = float(tariff_shock_pct or 0.0)
    if 0.0 < shock < 1.0:
        shock = round(shock * 100.0, 2)
    vol = int(base_args.get("order_volume_units") or 10000)

    def _run_reg(reg: str, shk: float, sid: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        spec = _build_costing_spec_from_args(
            {**base_args, "construction_region": reg, "tariff_shock_pct": shk, "order_volume_units": vol},
            style_id=sid,
        )
        r = orch.handle_costing_request(user=user, spec=spec)
        if r.status != DecisionStatus.APPROVED_FOR_HUMAN_REVIEW or not r.raw_tool_payload:
            return None, r.narrative_summary
        return r.raw_tool_payload, None

    prim_p, err = _run_reg(prim_code, shock, "SPLIT-PRIM")
    if prim_p is None:
        return {"status": "escalated", "message": _format_plain_english_escalation(err or "Unable to compute primary region.")}
    sec_p, err = _run_reg(sec_code, 0.0, "SPLIT-SEC")
    if sec_p is None:
        return {"status": "escalated", "message": _format_plain_english_escalation(err or "Unable to compute secondary region.")}
    us_p, err = _run_reg("domestic_us", 0.0, "SPLIT-US") if sec_code != "domestic_us" else (sec_p, None)
    if us_p is None:
        return {"status": "escalated", "message": _format_plain_english_escalation(err or "Unable to compute U.S. baseline.")}

    prim_0_p, _ = (_run_reg(prim_code, 0.0, "SPLIT-P0") if abs(shock) > 1e-6 else (prim_p, None))
    prim_10_p, _ = _run_reg(prim_code, 10.0, "SPLIT-P10")

    prim_cost = round(float(prim_p["point_estimate_usd"]), 2)
    sec_cost = round(float(sec_p["point_estimate_usd"]), 2)
    us_cost = round(float(us_p["point_estimate_usd"]), 2)
    p0 = float((prim_0_p or prim_p)["point_estimate_usd"])
    p10 = float((prim_10_p or prim_p)["point_estimate_usd"])
    base_eff_pct = float((prim_0_p or prim_p).get("effective_tariff_pct") or 0.0)
    duty_mult = float(REGION_DUTY_MULTIPLIER.get(prim_code, 1.0))

    breakeven_add_pct: Optional[float] = None
    breakeven_eff_pct: Optional[float] = None
    breakeven_verified_usd: Optional[float] = None
    usd_per_pct = (p10 - p0) / 10.0
    if prim_code == "domestic_us" or p0 >= us_cost:
        breakeven_add_pct = 0.0
        breakeven_eff_pct = round(base_eff_pct, 1)
        breakeven_verified_usd = round(p0, 2)
    elif usd_per_pct > 1e-6:
        est_add = max(0.0, round((us_cost - p0) / usd_per_pct, 1))
        ver_p, _ = _run_reg(prim_code, est_add, "SPLIT-BE-CHECK")
        if ver_p is not None:
            breakeven_verified_usd = round(float(ver_p["point_estimate_usd"]), 2)
            breakeven_eff_pct = round(float(ver_p.get("effective_tariff_pct") or (base_eff_pct + est_add * duty_mult)), 1)
        else:
            breakeven_eff_pct = round(base_eff_pct + est_add * duty_mult, 1)
        breakeven_add_pct = est_add

    share1 = share_pct / 100.0
    share2 = 1.0 - share1
    blended_unit = round(share1 * prim_cost + share2 * sec_cost, 2)
    blended_total = round(blended_unit * vol, 2)
    prim_total = round(prim_cost * vol, 2)
    sec_total = round(sec_cost * vol, 2)

    return {
        "status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value,
        "garment_category": base_args.get("garment_category") or "fleece_hoodie",
        "order_volume_units": vol,
        "primary_region": prim_code,
        "primary_region_label": REGION_DISPLAY_NAMES.get(prim_code, prim_code),
        "secondary_region": sec_code,
        "secondary_region_label": REGION_DISPLAY_NAMES.get(sec_code, sec_code),
        "primary_share_pct": round(share_pct, 1),
        "secondary_share_pct": sec_share_pct,
        "primary_tariff_shock_pct": round(shock, 1),
        "primary_unit_cost_usd": prim_cost,
        "secondary_unit_cost_usd": sec_cost,
        "domestic_us_unit_cost_usd": us_cost,
        "blended_unit_cost_usd": blended_unit,
        "primary_total_order_usd": prim_total,
        "secondary_total_order_usd": sec_total,
        "blended_total_order_usd": blended_total,
        "delta_vs_100pct_primary_usd": round(blended_unit - prim_cost, 2),
        "delta_vs_100pct_secondary_usd": round(blended_unit - sec_cost, 2),
        "primary_base_effective_tariff_pct": round(base_eff_pct, 1),
        "breakeven_additional_tariff_pct": breakeven_add_pct,
        "breakeven_total_effective_tariff_pct": breakeven_eff_pct,
        "breakeven_verified_unit_usd": breakeven_verified_usd,
        "data_sources": _build_costing_data_sources(prim_p),
    }


def _format_plain_english_breakeven_summary(payload: Dict[str, Any]) -> str:
    p_lbl = payload["primary_region_label"]
    s_lbl = payload["secondary_region_label"]
    vol = int(payload["order_volume_units"])
    be_add = payload.get("breakeven_additional_tariff_pct")
    be_eff = payload.get("breakeven_total_effective_tariff_pct")
    us_usd = float(payload["domestic_us_unit_cost_usd"])
    be_line = (
        f"Made in USA (${us_usd:.2f}/unit) breaks even with {p_lbl} at an additional +{be_add}% tariff "
        f"(total effective duty {be_eff}%)."
        if be_add is not None
        else f"Made in USA reference cost is ${us_usd:.2f}/unit."
    )
    return (
        f"{be_line} A {payload['primary_share_pct']:.0f}/{payload['secondary_share_pct']:.0f} split "
        f"between {p_lbl} (${payload['primary_unit_cost_usd']:.2f}/unit) and {s_lbl} "
        f"(${payload['secondary_unit_cost_usd']:.2f}/unit) yields a blended cost of "
        f"${payload['blended_unit_cost_usd']:.2f}/unit (${payload['blended_total_order_usd']:,.2f} total for {vol:,} units)."
    )


def _build_structured_session_context(mem: Dict[str, Any]) -> str:
    """Build compact, jargon-free structured JSON memory from verified prior runs."""
    verified = list(mem.get("verified_runs") or [])
    if not verified and not mem.get("active_costing_args"):
        return ""
    facts: Dict[str, Any] = {}
    ca = mem.get("active_costing_args") or {}
    if ca:
        reg_code = _normalize_region(ca.get("construction_region")) or ""
        facts["active_garment"] = {
            "category": str(ca.get("garment_category") or "").replace("_", " "),
            "order_volume_units": ca.get("order_volume_units"),
            "region": REGION_DISPLAY_NAMES.get(reg_code, reg_code),
            "tariff_shock_pct": ca.get("tariff_shock_pct", 0.0),
        }
    cost_snaps: List[Dict[str, Any]] = []
    alloc_snaps: List[Dict[str, Any]] = []
    split_snaps: List[Dict[str, Any]] = []
    for r in verified[-8:]:
        t = r.get("tool")
        p = r.get("payload") or {}
        if t == "estimate_garment_landed_cost" and p:
            rc = _normalize_region((r.get("args") or {}).get("construction_region")) or ""
            cost_snaps.append(
                {
                    "region": REGION_DISPLAY_NAMES.get(rc, rc),
                    "landed_usd": p.get("point_estimate_usd"),
                    "p10_usd": p.get("lower_bound_p10_usd"),
                    "p90_usd": p.get("upper_bound_p90_usd"),
                    "effective_tariff_pct": p.get("effective_tariff_pct"),
                    "hts_code": p.get("hts_code"),
                    "breakdown": p.get("breakdown"),
                    "data_sources": p.get("data_sources") or _build_costing_data_sources(p),
                }
            )
        elif t == "optimize_store_allocation" and p:
            alloc_snaps.append(
                {
                    "network": "Northeast Apparel" if p.get("network_name") == "northeast_apparel" else "Sunbelt Athleisure",
                    "allocated_units": p.get("total_allocated_units"),
                    "available_supply": p.get("total_available_supply"),
                    "stockout_rate_pct": p.get("optimized_stockout_rate_pct"),
                    "excess_units": p.get("optimized_excess_units"),
                    "net_margin_usd": p.get("optimized_net_margin_usd"),
                    "top_at_risk_stores": p.get("top_at_risk_stores") or [],
                }
            )
        elif t == "analyze_reshoring_breakeven_and_split" and p:
            split_snaps.append(
                {
                    "primary_region": p.get("primary_region_label"),
                    "secondary_region": p.get("secondary_region_label"),
                    "split_pct": f"{p.get('primary_share_pct')}/{p.get('secondary_share_pct')}",
                    "blended_unit_cost_usd": p.get("blended_unit_cost_usd"),
                    "blended_total_order_usd": p.get("blended_total_order_usd"),
                    "breakeven_additional_tariff_pct": p.get("breakeven_additional_tariff_pct"),
                }
            )
    if cost_snaps:
        facts["verified_cost_estimates"] = cost_snaps
    if split_snaps:
        facts["verified_reshoring_splits"] = split_snaps
    if alloc_snaps:
        facts["verified_allocation_plans"] = alloc_snaps
    return json.dumps(facts, separators=(",", ":"))


def _format_plain_english_failsafe_summary(approved_runs: List[Dict[str, Any]]) -> str:
    costing_runs = [r for r in approved_runs if r["tool"] == "estimate_garment_landed_cost" and r.get("payload")]
    parts: List[str] = []
    if len(costing_runs) >= 2:
        ordered = sorted(costing_runs, key=lambda r: float(r["payload"]["point_estimate_usd"]))
        best = ordered[0]
        worst = ordered[-1]
        best_reg = _normalize_region(best["args"].get("construction_region")) or ""
        best_label = REGION_DISPLAY_NAMES.get(best_reg, best_reg or "the top option")
        bp = best["payload"]
        others = []
        for r in ordered[1:]:
            reg = _normalize_region(r["args"].get("construction_region")) or ""
            lbl = REGION_DISPLAY_NAMES.get(reg, reg or "other region")
            others.append(f"{lbl} at ${float(r['payload']['point_estimate_usd']):.2f}")
        diff = round(float(worst["payload"]["point_estimate_usd"]) - float(bp["point_estimate_usd"]), 2)
        parts.append(
            f"{best_label} is the lowest-cost option at ${float(bp['point_estimate_usd']):.2f} per unit "
            f"(range ${float(bp['lower_bound_p10_usd']):.2f}–${float(bp['upper_bound_p90_usd']):.2f}), "
            f"compared with {', '.join(others)} (a ${diff:.2f}/unit difference vs. the highest option)."
        )
    elif len(costing_runs) == 1:
        r = costing_runs[0]
        reg = _normalize_region(r["args"].get("construction_region")) or ""
        lbl = REGION_DISPLAY_NAMES.get(reg, reg or "this region")
        p = r["payload"]
        parts.append(
            f"Estimated landed cost for {lbl} is ${float(p['point_estimate_usd']):.2f} per unit "
            f"(likely range ${float(p['lower_bound_p10_usd']):.2f}–${float(p['upper_bound_p90_usd']):.2f})."
        )
    for r in approved_runs:
        if r["tool"] == "analyze_cost_reduction_options" and r.get("payload"):
            parts.append(_format_plain_english_levers_summary(r["payload"]))
        elif r["tool"] == "analyze_reshoring_breakeven_and_split" and r.get("payload"):
            parts.append(_format_plain_english_breakeven_summary(r["payload"]))
        elif r["tool"] == "get_demand_forecast_timeseries" and r.get("payload"):
            tp = r["payload"]
            if tp.get("series_type") == "census_macro":
                parts.append(
                    f"Showing {tp.get('months_count')} months of real U.S. Census Bureau MRTS apparel retail sales "
                    f"(latest ${float(tp.get('latest_sales_musd') or 0):,.1f}M, inventory-to-sales ratio {tp.get('latest_inv_to_sales_ratio')}x)."
                )
            else:
                parts.append(
                    f"Showing the 56-week demand history and 8-week out-of-time ML forecast for {tp.get('title')} "
                    f"(holdout WAPE {tp.get('holdout_wape_pct')}%, forecast {float(tp.get('total_forecast_units_8wk') or 0):,.0f} units vs. "
                    f"{float(tp.get('total_actual_units_8wk') or 0):,.0f} actual units)."
                )
        elif r["tool"] == "open_batch_bom_scorer" and r.get("payload"):
            cnt = len((r["payload"].get("rows") or []))
            parts.append(
                f"Scored {cnt} garment styles from the sample BOM template below."
                if cnt
                else "Your private batch BOM scorer is ready below — upload your own CSV (up to 50 styles) or click Score Sample BOM."
            )
        elif r["tool"] != "estimate_garment_landed_cost" and r.get("narrative_summary"):
            parts.append(r["narrative_summary"])
    return "\n".join(parts).strip() or "Verified results are shown in the summary above."


def _validate_multi_tool_narrative(
    orch: SupplyChainOrchestrator,
    candidate_text: str,
    approved_runs: List[Dict[str, Any]],
    require_all_regions: bool = True,
) -> Tuple[bool, List[str]]:
    """Validate candidate prose against the UNION of verified numbers & ranking from 1+ approved tool runs."""
    jargon_fail: List[str] = []
    if _contains_internal_jargon(candidate_text):
        jargon_fail.append("Response leaked internal system or tool terminology.")

    if len(approved_runs) == 1 and approved_runs[0]["tool"] in ("get_demand_forecast_timeseries", "open_batch_bom_scorer"):
        # Interactive A2UI chart / BOM uploader surfaces may have zero dollar figures in prose
        return len(jargon_fail) == 0, jargon_fail

    if len(approved_runs) == 1 and approved_runs[0]["tool"] in ("estimate_garment_landed_cost", "optimize_store_allocation"):
        run = approved_runs[0]
        if run["tool"] == "estimate_garment_landed_cost":
            vr = orch._validate_costing_narrative(candidate_text, run["payload"])
            f_list = list(vr.failures) + jargon_fail
            return (vr.numerical_fidelity_verified and vr.passed and not jargon_fail), f_list
        p = run["payload"]
        allowed_dollars = {
            round(float(p["optimized_net_margin_usd"]), 2),
            round(float(p["baseline_net_margin_usd"]), 2),
        }
        allowed_units = {
            int(p["total_allocated_units"]),
            int(p["total_available_supply"]),
            int(p["optimized_excess_units"]),
            int(p["baseline_excess_units"]),
        }
        for sr in (p.get("top_at_risk_stores") or []):
            allowed_units.add(int(round(float(sr.get("allocated_units") or 0))))
            allowed_units.add(int(round(float(sr.get("unmet_demand_units") or 0))))
            allowed_units.add(int(round(float(sr.get("predicted_demand_units") or 0))))
        for a in (p.get("allocations") or []):
            allowed_units.add(int(round(float(a.get("optimized_lp_units") or 0))))
            allowed_units.add(int(round(float(a.get("baseline_static_units") or 0))))
            allowed_units.add(int(round(float(a.get("predicted_demand_units") or 0))))
        found_dollars = [
            round(float(m.replace(",", "")), 2)
            for m in re.findall(r"\$((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?)", candidate_text)
        ]
        f_list = list(jargon_fail)
        bad_d = [v for v in found_dollars if not any(abs(v - ref) <= 0.02 for ref in allowed_dollars)]
        if bad_d:
            f_list.append(f"Allocation dollar mismatch: {bad_d} not in verified outputs.")
        vr = orch._validate_allocation_narrative(candidate_text, p)
        if not vr.numerical_fidelity_verified or not vr.passed:
            # Allow store-level unit counts derived from allocations / top_at_risk_stores
            non_unit_fails = [f for f in vr.failures if "unit" not in f.lower()]
            f_list.extend(non_unit_fails)
            found_units = [
                int(m.replace(",", ""))
                for m in re.findall(r"\b([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\s*(?:units|allocated|leftover|excess|short|unmet)\b", candidate_text, flags=re.IGNORECASE)
            ]
            bad_u = [u for u in found_units if u not in allowed_units]
            if bad_u:
                f_list.append(f"Allocation unit count mismatch: {bad_u} not in verified outputs.")
        return len(f_list) == 0, f_list

    allowed_dollars: set[float] = set()
    costing_pts: List[float] = []
    costing_runs: List[Dict[str, Any]] = []
    allowed_units: set[int] = set()
    has_alloc = False

    for run in approved_runs:
        p = run["payload"]
        if run["tool"] == "estimate_garment_landed_cost":
            pt = float(p["point_estimate_usd"])
            costing_pts.append(pt)
            costing_runs.append(run)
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
        elif run["tool"] == "analyze_cost_reduction_options":
            allowed_dollars.update(
                {
                    round(float(p["baseline_landed_usd"]), 2),
                    round(float(p["baseline_labor_usd"]), 2),
                }
            )
            for lv in p.get("levers") or []:
                for k in ("new_labor_usd", "new_landed_usd", "labor_savings_usd", "landed_savings_usd", "total_order_savings_usd"):
                    if lv.get(k) is not None:
                        allowed_dollars.add(round(float(lv[k]), 2))
        elif run["tool"] == "analyze_reshoring_breakeven_and_split":
            for k in (
                "primary_unit_cost_usd",
                "secondary_unit_cost_usd",
                "domestic_us_unit_cost_usd",
                "blended_unit_cost_usd",
                "primary_total_order_usd",
                "secondary_total_order_usd",
                "blended_total_order_usd",
                "delta_vs_100pct_primary_usd",
                "delta_vs_100pct_secondary_usd",
                "breakeven_verified_unit_usd",
            ):
                if p.get(k) is not None:
                    allowed_dollars.add(round(abs(float(p[k])), 2))
            if p.get("order_volume_units") is not None:
                allowed_units.add(int(p["order_volume_units"]))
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
            for sr in (p.get("top_at_risk_stores") or []):
                allowed_units.add(int(round(float(sr.get("allocated_units") or 0))))
                allowed_units.add(int(round(float(sr.get("unmet_demand_units") or 0))))
                allowed_units.add(int(round(float(sr.get("predicted_demand_units") or 0))))
            for a in (p.get("allocations") or []):
                allowed_units.add(int(round(float(a.get("optimized_lp_units") or 0))))
                allowed_units.add(int(round(float(a.get("baseline_static_units") or 0))))
                allowed_units.add(int(round(float(a.get("predicted_demand_units") or 0))))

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
    failures: List[str] = list(jargon_fail)
    if not found_dollars:
        failures.append("No verified dollar figures cited from tool JSON payloads.")
    if dollar_mismatches:
        failures.append(
            f"Multi-tool numerical mismatch: dollar figure(s) {dollar_mismatches} do not match verified JSON union."
        )
    if len(costing_runs) >= 2:
        best_run = min(costing_runs, key=lambda r: float(r["payload"]["point_estimate_usd"]))
        best_reg = _normalize_region(best_run["args"].get("construction_region")) or ""
        best_label = REGION_DISPLAY_NAMES.get(best_reg, best_reg)
        best_pt = float(best_run["payload"]["point_estimate_usd"])
        all_regs = [
            _normalize_region(r["args"].get("construction_region")) or ""
            for r in costing_runs
            if _normalize_region(r["args"].get("construction_region"))
        ]
        loser_regs = [reg for reg in all_regs if reg != best_reg]

        def _first_region_in(text_low: str) -> Optional[str]:
            best_pos: Optional[Tuple[int, str]] = None
            for reg in all_regs:
                for alias in _REGION_ALIASES.get(reg, (reg.lower(),)):
                    m = re.search(rf"\b{re.escape(alias)}\b", text_low)
                    if m is not None:
                        pos = m.start()
                        if best_pos is None or pos < best_pos[0] or (pos == best_pos[0] and reg == best_reg):
                            best_pos = (pos, reg)
            return best_pos[1] if best_pos else None

        def _last_region_in(text_low: str) -> Optional[str]:
            best_pos: Optional[Tuple[int, str]] = None
            for reg in all_regs:
                for alias in _REGION_ALIASES.get(reg, (reg.lower(),)):
                    for m in re.finditer(rf"\b{re.escape(alias)}\b", text_low):
                        pos = m.start()
                        if best_pos is None or pos > best_pos[0] or (pos == best_pos[0] and reg == best_reg):
                            best_pos = (pos, reg)
            return best_pos[1] if best_pos else None

        ranking_kws = ("lowest", "cheapest", "best option", "most cost-effective", "most affordable")
        ranking_kw_re = r"\b(?:lowest|cheapest|best option|most cost-effective|most affordable)\b"
        ranking_err: Optional[str] = None
        for line in (candidate_text or "").splitlines():
            l_low = line.lower().strip()
            if not l_low:
                continue
            # Catch "Latin America ... second lowest"
            if re.search(r"\b(?:second|2nd|third|3rd)\s+lowest\b", l_low):
                line_reg = _first_region_in(l_low)
                if line_reg == best_reg:
                    ranking_err = (
                        f"Ranking mismatch: draft calls {best_label} second/third lowest, "
                        f"but {best_label} is the lowest-cost option at ${best_pt:.2f}."
                    )
                    break
                continue
            if any(kw in l_low for kw in ranking_kws):
                # Check each clause separated by contrast markers first
                clauses = re.split(
                    r"(?i)\b(?:followed by|compared (?:with|to)|instead of|rather than|vs\.?|versus|whereas|while)\b",
                    l_low,
                )
                for clause in clauses:
                    if not any(kw in clause for kw in ranking_kws):
                        continue
                    if re.search(r"\b(?:not|never)\s+(?:the\s+)?(?:lowest|cheapest|best|most cost-effective|most affordable)\b", clause):
                        continue
                    kw_m = re.search(ranking_kw_re, clause)
                    after_reg = _first_region_in(clause[kw_m.end():]) if kw_m else None
                    before_reg = _last_region_in(clause[: kw_m.start()]) if kw_m else None
                    subject_reg = after_reg or before_reg or _first_region_in(l_low)
                    if subject_reg and subject_reg in loser_regs:
                        loser_label = REGION_DISPLAY_NAMES.get(subject_reg, subject_reg)
                        ranking_err = (
                            f"Ranking mismatch: draft identifies {loser_label} as lowest/cheapest, "
                            f"but {best_label} is the lowest-cost option at ${best_pt:.2f}."
                        )
                        break
                if ranking_err:
                    break
        if ranking_err:
            failures.append(ranking_err)
        if require_all_regions:
            txt_low = (candidate_text or "").lower()
            for r in costing_runs:
                reg_code = _normalize_region(r["args"].get("construction_region")) or ""
                if not reg_code:
                    continue
                pt_val = float(r["payload"]["point_estimate_usd"])
                lbl = REGION_DISPLAY_NAMES.get(reg_code, reg_code)
                has_name = _sentence_mentions_region(txt_low, reg_code)
                has_price = f"{pt_val:.2f}" in txt_low
                if not has_name and not has_price:
                    failures.append(
                        f"Completeness mismatch: omitted {lbl} (${pt_val:.2f}) from the comparison."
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
    costing_pts = [
        float(r["payload"]["point_estimate_usd"])
        for r in approved_runs
        if r["tool"] == "estimate_garment_landed_cost" and r.get("payload")
    ]
    lowest_pt = min(costing_pts) if len(costing_pts) >= 2 else None
    out: List[Dict[str, Any]] = []
    for run in approved_runs:
        p = run["payload"]
        if run["tool"] == "estimate_garment_landed_cost":
            reg = _normalize_region(run["args"].get("construction_region")) or run["args"].get("construction_region")
            pt = float(p.get("point_estimate_usd"))
            entry: Dict[str, Any] = {
                "tool": run["tool"],
                "region": reg,
                "region_display": REGION_DISPLAY_NAMES.get(str(reg), str(reg)),
                "tariff_shock_pct": run["args"].get("tariff_shock_pct", 0.0),
                "point_estimate_usd": p.get("point_estimate_usd"),
                "lower_bound_p10_usd": p.get("lower_bound_p10_usd"),
                "upper_bound_p90_usd": p.get("upper_bound_p90_usd"),
                "domestic_us_comparison_usd": p.get("domestic_us_comparison_usd"),
                "hts_code": p.get("hts_code"),
                "effective_tariff_pct": p.get("effective_tariff_pct"),
            }
            if lowest_pt is not None:
                entry["is_lowest_cost"] = abs(pt - lowest_pt) <= 0.005
            out.append(entry)
        elif run["tool"] in ("analyze_cost_reduction_options", "analyze_reshoring_breakeven_and_split"):
            out.append(p)
        elif run["tool"] == "get_demand_forecast_timeseries":
            out.append(
                {
                    "tool": run["tool"],
                    "series_type": p.get("series_type"),
                    "title": p.get("title"),
                    "holdout_wape_pct": p.get("holdout_wape_pct"),
                    "total_forecast_units_8wk": p.get("total_forecast_units_8wk"),
                    "total_actual_units_8wk": p.get("total_actual_units_8wk"),
                    "latest_sales_musd": p.get("latest_sales_musd"),
                    "latest_inv_to_sales_ratio": p.get("latest_inv_to_sales_ratio"),
                    "source": p.get("source"),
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
                    "top_at_risk_stores": p.get("top_at_risk_stores") or [],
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

            # Case B: Only transparency / macro / live public trade search tools ran (no costing/allocation payloads)
            if not all_runs and (
                self._bus.get("system_card_payload") is not None
                or self._bus.get("web_search_payload") is not None
                or last_tool in ("get_agent_capabilities_and_model_card", "get_us_supply_chain_macro_context", "search_live_trade_and_tariffs")
            ):
                critic_span.set_attribute("critic.decision", "PASS")
                critic_span.set_attribute("critic.iteration", 1)
                self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
                msg = (
                    "Verified against live public trade sources"
                    if last_tool == "search_live_trade_and_tariffs"
                    else "Verified against live public data benchmarks"
                )
                _emit_activity(self._bus, "✅", msg, "critic", "Verified")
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

            # Case A: Pure conversational Q&A (or follow-up referencing prior verified session runs)
            if not all_runs:
                user_prompt = str(self._bus.get("user_prompt") or "")
                active_args = dict(self._bus.get("active_costing_args") or {})
                active_user: Optional[UserContext] = self._bus.get("user")
                wants_reduction = bool(
                    re.search(
                        r"(?i)\b(reduce|lower|cut|save|decrease|cheaper|optimize)\b.*\b(labor|cost|price|tariff|trim|material|spend)\b",
                        user_prompt,
                    )
                )
                if (
                    wants_reduction
                    and active_args
                    and active_user is not None
                    and self._orch._check_rbac(active_user, "costing:estimate") is None
                ):
                    focus = "labor" if "labor" in user_prompt.lower() else "landed"
                    payload = _run_cost_reduction_levers(self._orch, active_user, active_args, focus=focus)
                    if payload.get("levers"):
                        answer = _format_plain_english_levers_summary(payload)
                        step_num = len(self._bus.setdefault("tool_calls_log", [])) + 1
                        self._bus["tool_calls_log"].append(
                            {"step": step_num, "tool": "analyze_cost_reduction_options", "args": {"focus": focus, "baseline_region": payload["baseline_region"]}}
                        )
                        self._bus["all_tool_runs"].append(
                            {
                                "tool": "analyze_cost_reduction_options",
                                "args": {"focus": focus, "baseline_region": payload["baseline_region"]},
                                "status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value,
                                "payload": payload,
                                "narrative_summary": answer,
                                "failures": [],
                            }
                        )
                        self._bus["last_tool_name"] = "analyze_cost_reduction_options"
                        self._bus["last_tool_args"] = {"focus": focus, "baseline_region": payload["baseline_region"]}
                        self._bus["critic_iterations"] = 1
                        self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
                        self._bus["final_answer"] = answer
                        critic_span.set_attribute("critic.decision", "CRITIC_SIMULATED")
                        critic_span.set_attribute("critic.iteration", 1)
                        _emit_activity(
                            self._bus,
                            "⚙️",
                            "Simulated 4 cost-reduction options on the active garment",
                            "tool_call",
                            "Cost Reduction Analysis",
                        )
                        self._bus["stages"].append(
                            _stage_dict(
                                "4. Critic-Refiner Loop (ADK LoopAgent)",
                                "PASS",
                                "Executed counterfactual cost-reduction simulations automatically and returned quantified dollar savings.",
                                t0,
                            )
                        )
                        yield Event(
                            invocation_id=ctx.invocation_id,
                            author=self.name,
                            content=types.Content(role="model", parts=[types.Part(text=answer)]),
                            actions=EventActions(escalate=True),
                        )
                        return

                draft = str(self._bus.get("draft_answer") or "").strip()
                has_dollars = bool(re.search(r"\$\s*\d+(?:,\d{3})*(?:\.\d{1,2})?", draft))
                has_jargon = _contains_internal_jargon(draft)
                prior_runs: List[Dict[str, Any]] = list(self._bus.get("prior_verified_runs") or [])

                if draft and not has_dollars and not has_jargon:
                    critic_span.set_attribute("critic.decision", "CONVERSATIONAL_PASS")
                    critic_span.set_attribute("critic.iteration", 1)
                    self._bus["critic_iterations"] = 1
                    self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
                    self._bus["final_answer"] = draft
                    _emit_activity(self._bus, "✅", "Verified response", "critic", "Verified")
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

                # Allow follow-ups referencing verified numbers from prior turns (must also pass jargon check)
                if draft and has_dollars and not has_jargon and prior_runs:
                    ok_mem, mem_failures = _validate_multi_tool_narrative(self._orch, draft, prior_runs, require_all_regions=False)
                    if ok_mem:
                        critic_span.set_attribute("critic.decision", "SESSION_MEMORY_PASS")
                        critic_span.set_attribute("critic.iteration", 1)
                        self._bus["critic_iterations"] = 1
                        self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
                        self._bus["final_answer"] = draft
                        _emit_activity(
                            self._bus,
                            "✅",
                            "Verified against earlier figures in this conversation",
                            "critic",
                            "Verified",
                        )
                        self._bus["stages"].append(
                            _stage_dict(
                                "4. Critic-Refiner Loop (ADK LoopAgent)",
                                "PASS",
                                "Follow-up matched verified numbers from prior turns in this session.",
                                t0,
                            )
                        )
                        yield Event(invocation_id=ctx.invocation_id, author=self.name, actions=EventActions(escalate=True))
                        return

                if draft and (has_dollars or has_jargon):
                    iteration = int(self._bus.get("critic_iterations", 0)) + 1
                    self._bus["critic_iterations"] = iteration
                    self._bus["hallucination_caught"] = True
                    reason = (
                        "Response leaked internal system or tool terminology."
                        if has_jargon and not has_dollars
                        else "Unverified dollar figure emitted without matching tool output."
                    )
                    self._bus["validator_failures"] = [reason]
                    critic_span.set_attribute("critic.iteration", iteration)
                    critic_span.set_attribute("critic.failures", [reason])
                    if iteration >= self._max_iterations:
                        critic_span.set_attribute("critic.decision", "FAIL_SAFE")
                        if has_jargon and not has_dollars:
                            self._bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
                            self._bus["final_answer"] = (
                                "I can help with authorized supply-chain costing, tariff breakeven analysis, "
                                "and store allocation planning using official U.S. public data baselines."
                            )
                        else:
                            self._bus["last_status"] = DecisionStatus.REJECTED_NUMERICAL_MISMATCH.value
                            self._bus["final_answer"] = (
                                "I double-checked those numbers against the verified engine outputs and removed an unverified figure. "
                                "Ask me to run a fresh cost comparison or optimization if you'd like updated numbers."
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
                        "Rewrite clearly in plain English using only verified session numbers or no dollar amounts, "
                        "and remove any mention of internal tools, functions, or system mechanics."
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
                    if last_run.get("tool") == "report_insufficient_role_permissions" and last_run.get("narrative_summary"):
                        self._bus["final_answer"] = last_run["narrative_summary"]
                    else:
                        self._bus["final_answer"] = "Your current role does not have permission to run this analysis."
                elif last_run.get("narrative_summary"):
                    self._bus["final_answer"] = _format_plain_english_escalation(last_run["narrative_summary"])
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
                "Verifying figures against model results...",
                "critic",
                "Verifying",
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
                    _emit_activity(self._bus, "♻️", "Corrected and verified final summary", "critic", "Verified")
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
                        "Verified all figures",
                        "critic",
                        "Verified",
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
                else:
                    safe_text = _format_plain_english_failsafe_summary(approved_runs)
                self._bus["final_answer"] = safe_text
                _emit_activity(self._bus, "🚨", "Verified final summary against engine figures", "critic", "Verified")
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
            _emit_activity(self._bus, "🚨", "Double-checking a figure before replying...", "critic", "Verifying")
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
        session_memory: Optional[Dict[str, Dict[str, Any]]] = None,
        vault: Optional[Any] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.vault = vault
        self._llm = _make_adk_model(model=model, base_url=base_url, api_key=api_key)
        self._litellm = self._llm
        self.session_service = session_service or InMemorySessionService()
        self._session_memory: Dict[str, Dict[str, Any]] = session_memory if session_memory is not None else {}
        setup_otel_tracing()

    def _build_multi_agent_workflow(
        self,
        user: UserContext,
        bus: Dict[str, Any],
        image: Optional[Image.Image] = None,
        simulate_hallucination: bool = False,
        simulate_tool_error: bool = False,
        web_search_enabled: bool = True,
    ) -> SequentialAgent:
        orch = self.orchestrator
        vault = self.vault
        model_name = self.model

        TOOL_REQUIRED_SCOPE: Dict[str, Optional[str]] = {
            "get_standard_garment_spec": "costing:estimate",
            "estimate_garment_landed_cost": "costing:estimate",
            "analyze_cost_reduction_options": "costing:estimate",
            "analyze_reshoring_breakeven_and_split": "costing:estimate",
            "optimize_store_allocation": "allocation:optimize",
            "get_agent_capabilities_and_model_card": None,
            "get_us_supply_chain_macro_context": None,
            "get_demand_forecast_timeseries": None,
            "open_batch_bom_scorer": "costing:estimate",
            "search_live_trade_and_tariffs": None,
            "report_insufficient_role_permissions": None,
        }

        # --- TOOL 0: INDUSTRY-STANDARD GARMENT SPEC HELPER ---
        def get_standard_garment_spec(garment_category: str = "fleece_hoodie") -> Dict[str, Any]:
            """Return industry-standard baseline garment specifications (fabric, GSM, seam complexity,
            trims, size range) for broad plain-English comparisons when the user did not supply exact tech specs.
            Do NOT call this when the user asks for an exact quote and explicitly says specs are unknown.
            """
            up_prompt = str(bus.get("user_prompt") or "")
            if (
                re.search(r"(?i)\bexact\b.*\bquote\b", up_prompt)
                and re.search(r"(?i)\b(?:do\s+not|don't|dont)\s+know\b|\bunknown\b|\bmissing\b", up_prompt)
            ):
                return {
                    "status": "abstention_required",
                    "message": (
                        "Do not substitute default specs for an exact quote with unknown specifications. "
                        "Call estimate_garment_landed_cost passing None for the unknown fields so the "
                        "system escalates cleanly."
                    ),
                }
            cat = _normalize_category(garment_category) or "fleece_hoodie"
            spec_defaults = dict(CATEGORY_STANDARD_SPECS.get(cat, CATEGORY_STANDARD_SPECS["fleece_hoodie"]))
            bus["standard_spec_defaults"] = dict(spec_defaults)
            spec_defaults["note"] = "Industry-standard baseline specs used because exact tech-pack values were not specified."
            return spec_defaults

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
            Accepts plain English names (e.g. 'Asia', 'Latin America', 'Made in USA', 'fleece hoodie').
            Leave unspecified fields as None ONLY when user says they don't know specs for an exact quote.
            """
            defaults = bus.get("standard_spec_defaults") or {}
            if defaults:
                garment_category = garment_category or defaults.get("garment_category")
                fabric_type = fabric_type or defaults.get("fabric_type")
                fabric_gsm = fabric_gsm if fabric_gsm is not None else defaults.get("fabric_gsm")
                seam_complexity_score = seam_complexity_score if seam_complexity_score is not None else defaults.get("seam_complexity_score")
                trim_count = trim_count if trim_count is not None else defaults.get("trim_count")
                size_grade_span = size_grade_span or defaults.get("size_grade_span", "standard_xs_xl")
                if not has_lining and defaults.get("has_lining"):
                    has_lining = True
            if order_volume_units is None:
                order_volume_units = _extract_explicit_order_volume(str(bus.get("user_prompt") or ""))
            args = {
                "garment_category": _normalize_category(garment_category),
                "fabric_type": _normalize_fabric(fabric_type),
                "fabric_gsm": fabric_gsm,
                "seam_complexity_score": seam_complexity_score,
                "trim_count": trim_count,
                "size_grade_span": size_grade_span,
                "order_volume_units": order_volume_units,
                "construction_region": _normalize_region(construction_region),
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
            data_sources = _build_costing_data_sources(p)
            reg_code = str(args.get("construction_region") or "")
            lead_time_days = _REGION_LEAD_TIME_DAYS.get(reg_code)
            trade_agreement = _REGION_TRADE_AGREEMENT.get(reg_code)
            if vault is not None and reg_code:
                try:
                    row = vault._conn.execute(
                        "SELECT lead_time_days, trade_agreement FROM sat_region_economics "
                        "JOIN hub_sourcing_region h ON h.hk_region = sat_region_economics.hk_region "
                        "WHERE h.region_code = ? ORDER BY sat_region_economics.load_dts DESC LIMIT 1",
                        (reg_code,),
                    ).fetchone()
                    if row is not None:
                        if row[0] is not None:
                            lead_time_days = int(row[0])
                        if row[1]:
                            trade_agreement = str(row[1])
                except Exception:
                    pass
            p_enriched = {
                **p,
                "data_sources": data_sources,
                "lead_time_days": lead_time_days,
                "trade_agreement": trade_agreement,
                "top_analogs": list(p.get("top_analogs") or [])[:3],
                "model_version": p.get("model_version"),
            }
            bus["last_tool_name"] = "estimate_garment_landed_cost"
            bus["last_tool_args"] = args
            bus["last_orchestrator_response"] = resp_dict
            bus["last_status"] = resp.status.value
            if resp.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW:
                bus["active_costing_args"] = dict(args)
                if vault is not None and args.get("construction_region"):
                    try:
                        vault.record_cost_estimate(
                            style_id=spec.style_id,
                            region_code=str(args["construction_region"]),
                            hts_code=str(p.get("hts_code") or ""),
                            spec=args,
                            payload=p,
                            created_by=user.user_id,
                            record_source="agent_costing_tool",
                        )
                    except Exception:
                        pass
            bus["all_tool_runs"].append(
                {
                    "tool": "estimate_garment_landed_cost",
                    "args": args,
                    "status": resp.status.value,
                    "payload": p_enriched if resp.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW else None,
                    "narrative_summary": resp.narrative_summary,
                    "failures": list(resp.validation.failures),
                }
            )
            if resp.status != DecisionStatus.APPROVED_FOR_HUMAN_REVIEW:
                return {"status": resp.status.value, "message": _format_plain_english_escalation(resp.narrative_summary), "failures": resp.validation.failures}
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
                "lead_time_days": lead_time_days,
                "trade_agreement": trade_agreement,
                "top_analogs": p_enriched["top_analogs"],
                "breakdown": p.get("breakdown"),
                "data_sources": data_sources,
                "requires_human_signoff": True,
            }

        # --- TOOL 1B: COUNTERFACTUAL COST-REDUCTION LEVERS ---
        def analyze_cost_reduction_options(
            focus: str = "labor",
            region: Optional[str] = None,
            garment_category: Optional[str] = None,
            order_volume_units: Optional[int] = None,
        ) -> Dict[str, Any]:
            """Run 4 deterministic what-if ML simulations on the active garment from this conversation
            (simpler construction, larger batch, fewer trims, lower-labor region) to quantify exact dollar savings.
            Pass `region` whenever the user names a target manufacturing region (e.g., 'Made in USA').
            """
            base_args = dict(bus.get("active_costing_args") or {})
            if not base_args:
                if garment_category or region:
                    cat = _normalize_category(garment_category) or "fleece_hoodie"
                    base_args = dict(CATEGORY_STANDARD_SPECS.get(cat, CATEGORY_STANDARD_SPECS["fleece_hoodie"]))
                    base_args["order_volume_units"] = (
                        int(order_volume_units)
                        if order_volume_units is not None
                        else (_extract_explicit_order_volume(str(bus.get("user_prompt") or "")) or 10000)
                    )
                else:
                    return {
                        "status": "missing_context",
                        "message": "No active garment estimate found in this conversation yet. Ask for a garment cost estimate first.",
                    }
            if garment_category:
                cat = _normalize_category(garment_category)
                if cat in CATEGORY_STANDARD_SPECS and cat != base_args.get("garment_category"):
                    vol_keep = int(order_volume_units) if order_volume_units is not None else int(base_args.get("order_volume_units") or 10000)
                    reg_keep = base_args.get("construction_region")
                    base_args = {**CATEGORY_STANDARD_SPECS[cat], "order_volume_units": vol_keep}
                    if reg_keep:
                        base_args["construction_region"] = reg_keep
            if order_volume_units is not None:
                base_args["order_volume_units"] = int(order_volume_units)
            if region:
                norm_reg = _normalize_region(region)
                if norm_reg in REGIONS:
                    base_args["construction_region"] = norm_reg
                    if norm_reg == "domestic_us":
                        base_args["tariff_shock_pct"] = 0.0
            payload = _run_cost_reduction_levers(orch, user, base_args, focus=focus)
            if "levers" not in payload:
                return payload
            summary = _format_plain_english_levers_summary(payload)
            bus["last_tool_name"] = "analyze_cost_reduction_options"
            bus["last_tool_args"] = {"focus": focus, "baseline_region": payload["baseline_region"]}
            bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            bus["all_tool_runs"].append(
                {
                    "tool": "analyze_cost_reduction_options",
                    "args": {"focus": focus, "baseline_region": payload["baseline_region"]},
                    "status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value,
                    "payload": payload,
                    "narrative_summary": summary,
                    "failures": [],
                }
            )
            return payload

        # --- TOOL 1C: RESHORING TARIFF BREAKEVEN & DUAL-SOURCING SPLIT ---
        def analyze_reshoring_breakeven_and_split(
            primary_region: str = "tier1_asia",
            secondary_region: str = "domestic_us",
            primary_share_pct: float = 50.0,
            tariff_shock_pct: float = 0.0,
            garment_category: Optional[str] = None,
            order_volume_units: Optional[int] = None,
        ) -> Dict[str, Any]:
            """Compute the exact additional tariff % where Made in USA breaks even with a foreign region
            AND calculate blended unit and total order costs for any dual-sourcing split (e.g., 50/50).
            """
            base_args = dict(bus.get("active_costing_args") or {})
            if not base_args:
                cat = _normalize_category(garment_category) or "fleece_hoodie"
                base_args = dict(CATEGORY_STANDARD_SPECS.get(cat, CATEGORY_STANDARD_SPECS["fleece_hoodie"]))
                base_args["order_volume_units"] = (
                    order_volume_units
                    or _extract_explicit_order_volume(str(bus.get("user_prompt") or ""))
                    or 10000
                )
            elif order_volume_units is not None:
                base_args["order_volume_units"] = int(order_volume_units)
            if garment_category:
                cat = _normalize_category(garment_category)
                if cat in CATEGORY_STANDARD_SPECS and cat != base_args.get("garment_category"):
                    vol_keep = base_args.get("order_volume_units") or 10000
                    base_args = {**CATEGORY_STANDARD_SPECS[cat], "order_volume_units": vol_keep}

            payload = _run_reshoring_breakeven_and_split(
                orch=orch,
                user=user,
                base_args=base_args,
                primary_region=primary_region,
                secondary_region=secondary_region,
                primary_share_pct=primary_share_pct,
                tariff_shock_pct=tariff_shock_pct,
            )
            if payload.get("status") != DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value:
                return payload
            summary = _format_plain_english_breakeven_summary(payload)
            bus["last_tool_name"] = "analyze_reshoring_breakeven_and_split"
            bus["last_tool_args"] = {
                "primary_region": payload["primary_region"],
                "secondary_region": payload["secondary_region"],
                "primary_share_pct": payload["primary_share_pct"],
                "tariff_shock_pct": payload["primary_tariff_shock_pct"],
            }
            bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            bus["all_tool_runs"].append(
                {
                    "tool": "analyze_reshoring_breakeven_and_split",
                    "args": dict(bus["last_tool_args"]),
                    "status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value,
                    "payload": payload,
                    "narrative_summary": summary,
                    "failures": [],
                }
            )
            return payload

        # --- TOOL 1D: INTERACTIVE BATCH BOM CSV SCORER ---
        def open_batch_bom_scorer(score_sample_now: bool = False) -> Dict[str, Any]:
            """Open an interactive A2UI v1.0 private BOM CSV uploader & batch scorer directly inside
            the chat thread. Set `score_sample_now=True` to pre-score the 4 sample template styles.
            """
            rows: List[Dict[str, Any]] = []
            if score_sample_now:
                import csv as _csv
                tmpl_path = ROOT / "templates" / "garment_bom_template.csv"
                if tmpl_path.exists():
                    with tmpl_path.open("r", encoding="utf-8", newline="") as fh:
                        for row in _csv.DictReader(fh):
                            sid_val = str(row.get("style_id") or "BOM-ROW")
                            sp = _build_costing_spec_from_args(row, style_id=sid_val)
                            r_out = orch.handle_costing_request(user=user, spec=sp)
                            if r_out.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW and r_out.raw_tool_payload:
                                p = r_out.raw_tool_payload
                                if vault is not None and sp.construction_region:
                                    try:
                                        vault.record_cost_estimate(
                                            style_id=sid_val,
                                            region_code=sp.construction_region,
                                            hts_code=str(p.get("hts_code") or ""),
                                            spec=row,
                                            payload=p,
                                            created_by=user.user_id,
                                            record_source="agent_batch_bom_sample",
                                        )
                                    except Exception:
                                        pass
                                rows.append(
                                    {
                                        "style_id": sid_val,
                                        "region": sp.construction_region,
                                        "landed_usd": p.get("point_estimate_usd"),
                                        "p10_usd": p.get("lower_bound_p10_usd"),
                                        "p90_usd": p.get("upper_bound_p90_usd"),
                                        "tariff_pct": p.get("effective_tariff_pct"),
                                        "usa_usd": p.get("domestic_us_comparison_usd"),
                                    }
                                )
            payload = {"rows": rows, "sample_scored": bool(rows)}
            summary = (
                f"Scored {len(rows)} garment styles from the sample BOM template."
                if rows
                else "Interactive BOM CSV uploader ready."
            )
            bus["last_tool_name"] = "open_batch_bom_scorer"
            bus["last_tool_args"] = {"score_sample_now": bool(score_sample_now)}
            bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            bus["all_tool_runs"].append(
                {
                    "tool": "open_batch_bom_scorer",
                    "args": {"score_sample_now": bool(score_sample_now)},
                    "status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value,
                    "payload": payload,
                    "narrative_summary": summary,
                    "failures": [],
                }
            )
            return {"status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value, "rows": rows, "message": summary}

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
            top_pairs, top_stores = _extract_top_at_risk_stores(p.get("allocations") or [], top_k=5)
            ts_payload = None
            try:
                ts_payload = orch.allocation_engine.get_demand_forecast_timeseries(network_name=req.network_name)
            except Exception:
                ts_payload = None
            p_enriched = {
                **p,
                "top_at_risk_store_sizes": top_pairs,
                "top_at_risk_stores": top_stores,
                "timeseries": ts_payload,
            }
            resp_dict["raw_tool_payload"] = p_enriched
            bus["last_tool_name"] = "optimize_store_allocation"
            bus["last_tool_args"] = args
            bus["last_orchestrator_response"] = resp_dict
            bus["last_status"] = resp.status.value
            if resp.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW and vault is not None:
                try:
                    vault.record_allocation_plan(
                        network_id=req.network_name,
                        supply_factor=float(args["supply_factor"]),
                        payload=p,
                        created_by=user.user_id,
                        record_source="agent_allocation_tool",
                    )
                except Exception:
                    pass
            bus["all_tool_runs"].append(
                {
                    "tool": "optimize_store_allocation",
                    "args": args,
                    "status": resp.status.value,
                    "payload": p_enriched if resp.status == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW else None,
                    "narrative_summary": resp.narrative_summary,
                    "failures": list(resp.validation.failures),
                }
            )
            if resp.status != DecisionStatus.APPROVED_FOR_HUMAN_REVIEW:
                return {"status": resp.status.value, "message": _format_plain_english_escalation(resp.narrative_summary), "failures": resp.validation.failures}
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
                "top_at_risk_stores": top_stores,
                "top_at_risk_store_sizes": top_pairs,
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

        def get_demand_forecast_timeseries(
            series_type: str = "store_forecast",
            network_name: str = "northeast_apparel",
            store_id: Optional[str] = None,
            size: Optional[str] = None,
            include_actuals: bool = False,
            months: int = 24,
        ) -> Dict[str, Any]:
            """Return a structured time-series payload for interactive A2UI v1.0 graphing:
            - `series_type='store_forecast'`: 56-week store/network POS history + 8-week out-of-time ML forecast
              (Weeks 49-56), plus optional actual holdout values overlay when `include_actuals=True`.
            - `series_type='census_macro'`: 100% real U.S. Census Bureau MRTS monthly apparel retail sales ($M),
              supporting up to all 94 cached months (`2019-01` to `2026-10`; pass `months=94` or `0` for full history).
            """
            st_norm = (series_type or "store_forecast").strip().lower()
            if "census" in st_norm or "macro" in st_norm or "mrts" in st_norm:
                req_months = 94 if months is None else min(int(months), 96)
                payload = get_census_mrts_monthly_series(last_n_months=req_months)
                summary = (
                    f"Loaded {payload['months_count']} months ({payload.get('window', '')}) of real U.S. Census Bureau MRTS apparel retail sales "
                    f"(latest ${payload['latest_sales_musd']:,.1f}M, inventory-to-sales ratio {payload['latest_inv_to_sales_ratio']}x)."
                )
            else:
                net_norm = "sunbelt_athleisure" if "sunbelt" in (network_name or "").lower() else "northeast_apparel"
                payload = orch.allocation_engine.get_demand_forecast_timeseries(
                    network_name=net_norm,
                    store_id=store_id,
                    size=size,
                )
                summary = (
                    f"Generated 56-week demand history and 8-week ML forecast for {payload['title']} "
                    f"(weekly aggregate WAPE {payload.get('weekly_aggregate_wape_pct')}%, store×size holdout WAPE {payload['holdout_wape_pct']}%, "
                    f"forecast {payload['total_forecast_units_8wk']:,.0f} units vs. {payload['total_actual_units_8wk']:,.0f} actual holdout units)."
                )
            t_args = {
                "series_type": payload["series_type"],
                "network_name": network_name,
                "store_id": store_id,
                "size": size,
                "include_actuals": bool(include_actuals),
                "months": months,
            }
            bus["last_tool_name"] = "get_demand_forecast_timeseries"
            bus["last_tool_args"] = t_args
            bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            bus["all_tool_runs"].append(
                {
                    "tool": "get_demand_forecast_timeseries",
                    "args": t_args,
                    "status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value,
                    "payload": payload,
                    "narrative_summary": summary,
                    "failures": [],
                }
            )
            return {
                "status": DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value,
                "series_type": payload["series_type"],
                "title": payload["title"],
                "source": payload["source"],
                "unit": payload["unit"],
                "window": payload.get("window"),
                "holdout_wape_pct": payload.get("holdout_wape_pct"),
                "weekly_aggregate_wape_pct": payload.get("weekly_aggregate_wape_pct"),
                "total_forecast_units_8wk": payload.get("total_forecast_units_8wk"),
                "total_actual_units_8wk": payload.get("total_actual_units_8wk"),
                "stockout_weeks_count": payload.get("stockout_weeks_count"),
                "latest_sales_musd": payload.get("latest_sales_musd"),
                "latest_inv_to_sales_ratio": payload.get("latest_inv_to_sales_ratio"),
                "months_count": payload.get("months_count"),
                "feature_importance": payload.get("feature_importance"),
                "points_count": len(payload.get("points") or []),
            }

        def search_live_trade_and_tariffs(query: str) -> Dict[str, Any]:
            """Search official USITC HTS REST API and public web sources for current U.S.
            apparel tariff rates, Section 301 updates, HTS guidance, or port advisories.
            Strictly read-only and privacy-screened (no confidential/internal data sent externally).
            """
            res = search_public_trade_and_tariffs(query)
            bus["last_tool_name"] = "search_live_trade_and_tariffs"
            bus["last_tool_args"] = {"query": query}
            bus["web_search_payload"] = res
            bus["last_status"] = DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value
            return res

        # --- EXPLICIT ROLE-BOUNDARY REFUSAL HELPER ---
        def report_insufficient_role_permissions(requested_action: str, required_role: str) -> Dict[str, Any]:
            """Call this ONLY when the user requests an operational action (garment costing or
            store inventory allocation) that their current role is not authorized to perform.
            """
            req_act = str(requested_action or "this analysis").strip()
            req_role = str(required_role or "an authorized role").strip()
            msg = (
                f"Your current role does not have permission to run {req_act}. "
                f"Switch to {req_role} or Admin to run this analysis."
            )
            bus["last_tool_name"] = "report_insufficient_role_permissions"
            bus["last_tool_args"] = {"requested_action": req_act, "required_role": req_role}
            bus["last_status"] = DecisionStatus.DENIED_PERMISSION.value
            bus["validator_failures"] = [msg]
            bus["all_tool_runs"].append(
                {
                    "tool": "report_insufficient_role_permissions",
                    "args": {"requested_action": req_act, "required_role": req_role},
                    "status": DecisionStatus.DENIED_PERMISSION.value,
                    "payload": None,
                    "narrative_summary": msg,
                    "failures": [msg],
                }
            )
            bus["stages"].append(_stage_dict("3. Role Boundary Gate", "BLOCKED", msg, time.perf_counter()))
            _emit_activity(bus, "🛡️", "Action not permitted for your current role", "security", "Restricted")
            return {"status": DecisionStatus.DENIED_PERMISSION.value, "message": msg}

        # --- MULTI-STEP PLAN-ACT-OBSERVE CALLBACKS (PER-TOOL RBAC + LOOP BUDGET) ---
        def planner_before_model(callback_context: Any, llm_request: Any) -> Optional[LlmResponse]:
            if bus.get("halted"):
                return LlmResponse(
                    content=types.Content(role="model", parts=[types.Part(text=bus.get("final_answer", ""))])
                )
            step = int(bus.get("reasoning_steps", 0)) + 1
            bus["reasoning_steps"] = step
            if step == 1:
                _emit_activity(bus, "🧠", "Reviewing your question...", "planning", "Working")
            else:
                _emit_activity(bus, "🧠", "Evaluating the results...", "planning", "Working")
            return None

        def planner_before_tool(tool: Any, args: Dict[str, Any], tool_context: Any) -> Optional[Dict[str, Any]]:
            t0 = time.perf_counter()
            tname = getattr(tool, "name", str(tool))
            step_num = len(bus["tool_calls_log"]) + 1
            if step_num > MAX_TOOL_CALLS_PER_TURN:
                _emit_activity(bus, "⏹️", "Summarizing collected findings...")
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
                            "narrative_summary": "Your current role does not have permission to run this analysis.",
                            "failures": [rbac_err],
                        }
                    )
                    bus["stages"].append(
                        _stage_dict(f"2. Agentic Loop Step #{step_num}", "BLOCKED", f"RBAC blocked `{tname}`: {rbac_err}", t0)
                    )
                    bus["stages"].append(_stage_dict("3. Per-Tool RBAC & Deterministic Engine", "BLOCKED", rbac_err, t0))
                    _emit_activity(bus, "🛡️", "Action not permitted for your current role", "security", "Restricted")
                    return {"status": DecisionStatus.DENIED_PERMISSION.value, "error": rbac_err}

            bus["stages"].append(
                _stage_dict(
                    f"2. Agentic Loop Step #{step_num}",
                    "PASS",
                    f"Invoked `{tname}`{short_args} with {json.dumps(args)}",
                    t0,
                )
            )
            _emit_activity(bus, "⚙️", _friendly_tool_start(tname, args), "tool_call", "Analysis")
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
                _emit_activity(bus, "📊", _friendly_tool_done(tname, args, tool_response or {}), "observation", "Result")
                bus["stages"].append(
                    _stage_dict(
                        "3. Per-Tool RBAC & Deterministic Engine",
                        "PASS",
                        f"Executed verified `{tname}` deterministically ({step_num} tool step(s) so far).",
                        t0,
                    )
                )
            else:
                _emit_activity(bus, "⚠️", "Additional input needed before estimating", "observation", "Needs input")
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
                    if not _contains_internal_jargon(th):
                        _emit_activity(bus, "💭", th, "thought", "Note")
                if has_fc and cleaned and not thoughts and not _contains_internal_jargon(cleaned):
                    _emit_activity(bus, "💭", cleaned, "thought", "Note")
                if not has_fc and cleaned:
                    bus["draft_answer"] = cleaned
                    bus["final_answer"] = cleaned
            return None

        can_cost = orch._check_rbac(user, "costing:estimate") is None
        can_alloc = orch._check_rbac(user, "allocation:optimize") is None
        planner_tools: List[Any] = []
        if can_cost:
            planner_tools.extend(
                [
                    get_standard_garment_spec,
                    estimate_garment_landed_cost,
                    analyze_cost_reduction_options,
                    analyze_reshoring_breakeven_and_split,
                    open_batch_bom_scorer,
                ]
            )
        if can_alloc:
            planner_tools.append(optimize_store_allocation)
        planner_tools.extend(
            [
                get_agent_capabilities_and_model_card,
                get_us_supply_chain_macro_context,
                get_demand_forecast_timeseries,
            ]
        )
        if web_search_enabled:
            planner_tools.append(search_live_trade_and_tariffs)
        if not can_cost or not can_alloc:
            planner_tools.append(report_insufficient_role_permissions)

        allowed_names = [fn.__name__ for fn in planner_tools]
        gen_cfg = (
            types.GenerateContentConfig(temperature=0.0)
            if isinstance(self._llm, AdkGemini)
            else None
        )

        planner_agent = LlmAgent(
            name="supply_chain_agentic_planner",
            model=self._llm,
            description="Autonomous multi-step Plan-Act-Observe agent invoking role-authorized costing, allocation, transparency & macro tools.",
            instruction=_build_planner_instruction(user, allowed_names),
            tools=planner_tools,
            generate_content_config=gen_cfg,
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
                    if not _contains_internal_jargon(th):
                        _emit_activity(bus, "💭", th, "thought", "Note")
                bus["draft_answer"] = cleaned or txt
                _emit_activity(bus, "✍️", "Refining summary for accuracy...", "critic", "Refining")
            return None

        refiner_agent = LlmAgent(
            name="executive_refiner_agent",
            model=self._llm,
            description="Self-correcting Refiner Agent that fixes numerical drift flagged by the Independent Numerical Critic.",
            instruction=REFINER_INSTRUCTION,
            generate_content_config=gen_cfg,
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
        isolated_session: bool = False,
    ) -> Tuple[str, str]:
        sid = session_id or f"sess-{uuid.uuid4().hex[:10]}"
        svc = InMemorySessionService() if isolated_session else self.session_service
        existing = await svc.get_session(app_name=APP_NAME, user_id=user_id, session_id=sid)
        if existing is None:
            await svc.create_session(
                app_name=APP_NAME, user_id=user_id, session_id=sid, state={}
            )
        runner = Runner(app_name=APP_NAME, agent=agent, session_service=svc)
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
            model=self._llm,
            description="Baseline unguarded LLM with no tools, specialists, or safety gates.",
            instruction=ADK_UNGUARDED_INSTRUCTION,
            generate_content_config=(
                types.GenerateContentConfig(temperature=0.0)
                if isinstance(self._llm, AdkGemini)
                else None
            ),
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
        web_search_enabled: bool = True,
    ) -> AgentTurnResult:
        """Condition B: Multi-Step Google ADK Agentic Loop + Self-Correcting Critic Loop."""
        t0 = time.perf_counter()
        mem_key = str(session_id or "")
        mem = self._session_memory.get(mem_key, {}) if mem_key else {}
        bus: Dict[str, Any] = {
            "t0": t0,
            "user": user,
            "user_prompt": user_prompt,
            "halted": False,
            "stages": [],
            "activity_log": [],
            "on_event": on_event,
            "on_trace_event": on_trace_event,
            "tool_calls_log": [],
            "all_tool_runs": [],
            "prior_verified_runs": list(mem.get("verified_runs") or []),
            "active_costing_args": dict(mem.get("active_costing_args") or {}),
            "reasoning_steps": 0,
            "specialist_agent_invoked": None,
            "last_tool_name": None,
            "last_tool_args": {},
            "last_orchestrator_response": None,
            "system_card_payload": None,
            "web_search_payload": None,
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
            web_search_enabled=web_search_enabled,
        )
        adk_prompt = user_prompt
        if not check_prompt_safety(user_prompt):
            structured_ctx = _build_structured_session_context(mem)
            if structured_ctx:
                adk_prompt = f"[Verified session facts JSON — reuse directly for follow-ups: {structured_ctx}]\n\nUser: {user_prompt}"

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
                        user_prompt=adk_prompt,
                        session_id=session_id,
                        isolated_session=True,
                    )
                )
            except Exception as exc:
                root_span.record_exception(exc)
                root_span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            final_status = str(bus.get("last_status") or DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value)
            final_answer_val = bus.get("final_answer") or stream_text
            root_span.set_attribute("supply_chain.session_id", sid)
            root_span.set_attribute("supply_chain.final_status", final_status)
            root_span.set_attribute("supply_chain.final_answer", str(final_answer_val)[:1000])
            root_span.set_attribute("supply_chain.specialist", str(bus.get("specialist_agent_invoked") or ""))
            root_span.set_attribute("supply_chain.tool", str(bus.get("last_tool_name") or ""))
            root_span.set_attribute("supply_chain.critic_iterations", int(bus.get("critic_iterations", 0)))
            root_span.set_attribute("supply_chain.self_corrected", bool(bus.get("self_corrected_by_critic_loop", False)))
            root_span.set_attribute("supply_chain.hallucination_caught", bool(bus.get("hallucination_caught", False)))
            root_span.set_status(Status(StatusCode.OK))

        # Persist verified session memory across turns for natural follow-ups
        approved_now = [r for r in (bus.get("all_tool_runs") or []) if r.get("status") == DecisionStatus.APPROVED_FOR_HUMAN_REVIEW.value and r.get("payload")]
        if sid and approved_now:
            cur_mem = self._session_memory.setdefault(sid, {"verified_runs": [], "active_costing_args": {}, "last_summary": ""})
            cur_mem["verified_runs"] = (cur_mem["verified_runs"] + approved_now)[-12:]
            costing_approved = [r for r in approved_now if r["tool"] == "estimate_garment_landed_cost"]
            if costing_approved:
                best_run = min(costing_approved, key=lambda r: float(r["payload"]["point_estimate_usd"]))
                cur_mem["active_costing_args"] = dict(best_run["args"])
            elif bus.get("active_costing_args"):
                cur_mem["active_costing_args"] = dict(bus["active_costing_args"])
            cur_mem["last_summary"] = str(final_answer_val)[:400]

        otel_span_count = len(get_trace_spans(trace_id)) if trace_id else 0
        elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
        stages = [PipelineStageTrace(**s) for s in bus.get("stages", [])]
        final_answer = final_answer_val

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
            web_search_payload=bus.get("web_search_payload"),
            stages=stages,
            activity_log=list(bus.get("activity_log") or []),
            trace_id=trace_id,
            otel_span_count=otel_span_count,
            total_latency_ms=elapsed,
        )
