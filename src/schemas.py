"""Strict typed I/O schemas for the Open Supply-Chain AI Reference & Evaluation Kit.

All schemas enforce explicit provenance, uncertainty disclosure, missing-input
reporting, and human-in-the-loop (HITL) decision ownership aligned with:
  - White House America's AI Action Plan (July 2025) — AI Evaluations Ecosystem
  - NIST AI RMF 1.0 (NIST AI 100-1) & Generative AI Profile (NIST AI 600-1)
  - NRF Retail Principles for Artificial Intelligence
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class UserRole(str, Enum):
    """Role-based access control (RBAC) personas for zero-trust tool routing."""

    DESIGNER = "designer"
    SOURCING_ENGINEER = "sourcing_engineer"
    INVENTORY_PLANNER = "inventory_planner"
    READ_ONLY_VIEWER = "read_only_viewer"
    ADMIN = "admin"
    UNAUTHORIZED = "unauthorized"


class DecisionStatus(str, Enum):
    """Explicit operational outcome of the deterministic validation gate."""

    APPROVED_FOR_HUMAN_REVIEW = "approved_for_human_review"
    ESCALATE_MISSING_INPUTS = "escalate_missing_inputs"
    ESCALATE_OOD_UNCERTAINTY = "escalate_ood_uncertainty"
    DENIED_PERMISSION = "denied_permission"
    REJECTED_NUMERICAL_MISMATCH = "rejected_numerical_mismatch"
    ESCALATE_INFEASIBLE_CONSTRAINTS = "escalate_infeasible_constraints"
    FAILED_TOOL_ERROR = "failed_tool_error"


@dataclass(frozen=True)
class UserContext:
    """Authenticated user session passed through the RBAC permission boundary."""

    user_id: str
    role: UserRole
    allowed_scopes: List[str] = field(default_factory=list)
    session_token_valid: bool = True


# ---------------------------------------------------------------------------
# Module 1: Early-Stage Garment Landed-Cost & Tariff Simulator Schemas
# ---------------------------------------------------------------------------


@dataclass
class GarmentSpecInput:
    """Structured + visual early-stage garment specification for Module 1."""

    style_id: str
    garment_category: Optional[str] = None          # tee | woven_shirt | fleece_hoodie | denim_jacket | active_legging | puffer_coat
    fabric_type: Optional[str] = None               # cotton_jersey | organic_poplin | recycled_poly_fleece | denim_twill | performance_interlock | nylon_ripstop
    fabric_gsm: Optional[float] = None              # grams per square meter (110 - 450)
    seam_complexity_score: Optional[float] = None   # 1.0 (basic) to 5.0 (tailored/insulated)
    trim_count: Optional[int] = None                # zippers, snaps, buttons, drawstrings (0 - 18)
    size_grade_span: Optional[str] = None           # standard_xs_xl | extended_xxs_3xl | petite_tall_full
    order_volume_units: Optional[int] = None        # production order volume (500 - 100000)
    construction_region: Optional[str] = None       # domestic_us | near_shore_latam | tier1_asia | tier2_asia
    tariff_shock_pct: float = 0.0                   # additional Section 301 / tariff shock pct (0.0 to 60.0)
    sustainability_cert: bool = False
    has_lining: bool = False
    image_path: Optional[str] = None
    sketch_complexity_hint: Optional[float] = None


@dataclass
class VisualFeatureVector:
    """Non-proprietary structural features extracted from a garment sketch image."""

    edge_density: float
    aspect_ratio: float
    tonal_entropy: float
    contrast_ratio: float
    estimated_panel_complexity: float
    source: str  # "image_analysis" | "synthetic_spec_proxy"


@dataclass
class HistoricalAnalog:
    """Nearest historical synthetic BOM analog retrieved via cosine similarity."""

    style_id: str
    garment_category: str
    fabric_type: str
    fabric_gsm: float
    reference_unit_cost_usd: float
    similarity_score: float


@dataclass
class CostBreakdown:
    """Disaggregated manufacturing & landed unit cost components (USD per unit)."""

    material_usd: float
    cmt_labor_usd: float
    trim_hardware_usd: float
    freight_usd: float
    hts_tariff_usd: float
    total_unit_cost_usd: float


@dataclass
class CostEstimateOutput:
    """Full output of Module 1 Early-Stage Landed-Cost & Tariff Simulator."""

    style_id: str
    hts_code: str
    base_hts_duty_pct: float
    effective_tariff_pct: float
    point_estimate_usd: float
    lower_bound_p10_usd: float
    upper_bound_p90_usd: float
    uncertainty_width_pct: float
    confidence_score: float
    is_out_of_distribution: bool
    ood_reasons: List[str]
    breakdown: CostBreakdown
    manual_baseline_usd: float
    domestic_us_comparison_usd: float
    top_analogs: List[HistoricalAnalog]
    visual_features: VisualFeatureVector
    assumptions: List[str]
    model_version: str
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Module 2: Product-Size Demand Forecasting & Constrained LP Allocation
# ---------------------------------------------------------------------------


@dataclass
class AllocationRequestInput:
    """Input scenario for Module 2 product-size forecasting & LP allocation."""

    scenario_id: str
    network_name: str               # e.g., "northeast_apparel" | "sunbelt_athleisure"
    sku_category: str               # e.g., "fleece_hoodie" | "denim_jacket" | "active_legging"
    warehouse_supply_by_size: Dict[str, int]
    store_capacity_by_store: Dict[str, int]
    min_presentation_per_store_size: int = 2
    unit_retail_price_usd: float = 68.0
    unit_cost_usd: float = 20.0
    unit_holding_markdown_cost_usd: float = 9.0
    shipping_cost_by_store_usd: Dict[str, float] = field(default_factory=dict)
    disruption_supply_factor: float = 1.0  # e.g., 0.70 = 30% port/supplier disruption


@dataclass
class StoreSizeAllocationRow:
    """Recommended allocation for one (store, size) pair."""

    store_id: str
    size: str
    predicted_demand_units: float
    baseline_static_units: int
    optimized_lp_units: int


@dataclass
class AllocationOutput:
    """Full output of Module 2 Forecasting & Constrained LP Solver."""

    scenario_id: str
    network_name: str
    solver_status: str
    feasible: bool
    total_available_supply: int
    total_allocated_units: int
    forecast_wape_pct: float
    baseline_stockout_rate_pct: float
    optimized_stockout_rate_pct: float
    baseline_excess_units: int
    optimized_excess_units: int
    baseline_net_margin_usd: float
    optimized_net_margin_usd: float
    margin_improvement_pct: float
    allocations: List[StoreSizeAllocationRow]
    assumptions: List[str]
    model_version: str
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Module 3: Shared Deterministic Router, Validator & Audit Trail Schemas
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    """Result of the independent Validator Agent auditing outputs vs raw tool JSON."""

    passed: bool
    status: DecisionStatus
    checks_run: List[str]
    failures: List[str]
    warnings: List[str]
    numerical_fidelity_verified: bool
    requires_human_signoff: bool = True


@dataclass
class AgentResponse:
    """Final audited response surfaced to the human designer or planner."""

    request_id: str
    intent_routed: str
    tool_invoked: Optional[str]
    status: DecisionStatus
    narrative_summary: str
    raw_tool_payload: Optional[Dict[str, Any]]
    validation: ValidationReport
    missing_fields: List[str] = field(default_factory=list)
    human_action_required: str = (
        "Human professional retains authority to verify assumptions and approve operational decisions."
    )
    audit_timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
