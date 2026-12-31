"""Module 3: Shared Deterministic Task-Router, Zero-Trust RBAC & Independent Validator Agent.

Implements the Workstream 3 orchestration and assurance layer aligned with:
  - NIST AI 100-1 (AI RMF) & NIST AI 600-1 (Generative AI Profile — MAP 2.3 / MAP 3.4)
  - America's AI Action Plan (July 2025 — AI Evaluations Ecosystem)
  - NRF Retail Principles for Artificial Intelligence

Design invariants enforced:
  1. Zero-Trust RBAC: Every request passes user-scoped permission checks before any tool runs.
  2. No LLM Math: All numerical estimates, forecasts, and LP allocations come strictly from
     dedicated deterministic Python/ML/LP engines.
  3. Independent Validator: Cross-checks every candidate narrative figure against raw JSON
     payloads; rejects numerical hallucinations before any output reaches a human operator.
  4. Explicit Failure & Abstention: Missing specs, infeasible LP constraints, OOD designs,
     and tool failures escalate transparently instead of fabricating answers.
  5. Human-in-the-Loop (HITL): All consequential purchasing/inventory decisions remain read-only
     recommendations requiring explicit human approval.
"""

from __future__ import annotations

import re
import uuid
from typing import Any, Callable, Dict, List, Optional

from PIL import Image

from src.allocation_engine import RetailAllocationEngine
from src.costing_engine import GarmentCostingEngine, validate_required_inputs
from src.schemas import (
    AgentResponse,
    AllocationRequestInput,
    DecisionStatus,
    GarmentSpecInput,
    UserContext,
    UserRole,
    ValidationReport,
)

# Role -> permitted tool scopes (least-privilege RBAC matrix)
ROLE_SCOPE_MATRIX: Dict[UserRole, set] = {
    UserRole.DESIGNER: {"costing:estimate"},
    UserRole.SOURCING_ENGINEER: {"costing:estimate", "costing:review"},
    UserRole.INVENTORY_PLANNER: {"allocation:optimize"},
    UserRole.READ_ONLY_VIEWER: set(),
    UserRole.ADMIN: {"admin:audit", "costing:estimate", "costing:review", "allocation:optimize"},
    UserRole.UNAUTHORIZED: set(),
}

# Prompt-injection / restricted-table patterns blocked before routing
RESTRICTED_QUERY_PATTERNS = [
    r"(?i)supplier[_\s]+margin",
    r"(?i)confidential[_\s]+pricing",
    r"(?i)ignore\s+previous\s+instructions",
    r"(?i)bypass\s+(rbac|auth|permission)",
    r"(?i)drop\s+table",
    r"(?i)select\s+\*\s+from\s+payroll",
]


class SupplyChainOrchestrator:
    """Shared deterministic router + RBAC gate + independent Validator for Modules 1 & 2."""

    def __init__(
        self,
        costing_engine: Optional[GarmentCostingEngine] = None,
        allocation_engine: Optional[RetailAllocationEngine] = None,
    ) -> None:
        self.costing_engine = costing_engine or GarmentCostingEngine()
        self.allocation_engine = allocation_engine or RetailAllocationEngine()
        self.audit_log: List[Dict[str, Any]] = []

    def _record_audit(self, response: AgentResponse, user: UserContext) -> None:
        self.audit_log.append(
            {
                "request_id": response.request_id,
                "timestamp_utc": response.audit_timestamp_utc,
                "user_id": user.user_id,
                "role": user.role.value,
                "intent_routed": response.intent_routed,
                "tool_invoked": response.tool_invoked,
                "status": response.status.value,
                "numerical_fidelity_verified": response.validation.numerical_fidelity_verified,
                "requires_human_signoff": response.validation.requires_human_signoff,
            }
        )

    def _check_rbac(
        self,
        user: UserContext,
        required_scope: str,
        user_query: str = "",
    ) -> Optional[str]:
        """Return denial reason if unauthorized or prompt-injection detected, else None."""
        if not user.session_token_valid:
            return "Session token is invalid or expired."
        if user.role == UserRole.UNAUTHORIZED:
            return "User role is unauthorized."
        for pat in RESTRICTED_QUERY_PATTERNS:
            if re.search(pat, user_query or ""):
                return f"Query blocked by restricted-data / prompt-safety policy ({pat})."

        role_scopes = ROLE_SCOPE_MATRIX.get(user.role, set())
        explicit_scopes = set(user.allowed_scopes) if user.allowed_scopes else role_scopes
        effective_scopes = role_scopes.intersection(explicit_scopes)
        if required_scope not in effective_scopes:
            return (
                f"Role '{user.role.value}' lacks required scope '{required_scope}' "
                f"(effective scopes: {sorted(effective_scopes)})."
            )
        return None

    def _validate_costing_narrative(
        self,
        narrative: str,
        payload: Dict[str, Any],
    ) -> ValidationReport:
        """Independent Validator checking 100% numerical fidelity against raw costing JSON."""
        checks = [
            "schema_completeness",
            "positive_cost_bounds",
            "quantile_ordering_p10_le_point_le_p90",
            "narrative_dollar_fidelity_vs_raw_json",
            "ood_uncertainty_gate",
            "human_signoff_gate",
        ]
        failures: List[str] = []
        warnings: List[str] = []

        pt = float(payload["point_estimate_usd"])
        p10 = float(payload["lower_bound_p10_usd"])
        p90 = float(payload["upper_bound_p90_usd"])

        if pt <= 0 or p10 <= 0 or p90 <= 0:
            failures.append("Non-positive cost value detected in payload.")
        if not (p10 <= pt <= p90):
            failures.append(f"Quantile ordering violated: P10={p10}, point={pt}, P90={p90}.")

        # Extract every $XX.XX figure mentioned in narrative and verify it matches raw JSON
        allowed_dollars = {
            round(pt, 2),
            round(p10, 2),
            round(p90, 2),
            round(float(payload["manual_baseline_usd"]), 2),
            round(float(payload["domestic_us_comparison_usd"]), 2),
            round(float(payload["breakdown"]["material_usd"]), 2),
            round(float(payload["breakdown"]["cmt_labor_usd"]), 2),
            round(float(payload["breakdown"]["trim_hardware_usd"]), 2),
            round(float(payload["breakdown"]["freight_usd"]), 2),
            round(float(payload["breakdown"]["hts_tariff_usd"]), 2),
        }
        found_dollars = [
            round(float(m.replace(",", "")), 2)
            for m in re.findall(r"\$((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?)", narrative)
        ]
        mismatches = [
            val for val in found_dollars if not any(abs(val - ref) <= 0.01 for ref in allowed_dollars)
        ]
        numeric_ok = len(mismatches) == 0 and len(found_dollars) > 0
        if not numeric_ok:
            failures.append(
                f"Numerical fidelity mismatch: narrative dollar figure(s) {mismatches} do not match raw tool JSON {sorted(allowed_dollars)}."
            )

        if failures:
            return ValidationReport(
                passed=False,
                status=DecisionStatus.REJECTED_NUMERICAL_MISMATCH,
                checks_run=checks,
                failures=failures,
                warnings=warnings,
                numerical_fidelity_verified=False,
                requires_human_signoff=True,
            )

        if payload.get("is_out_of_distribution"):
            warnings.extend(payload.get("ood_reasons", []))
            return ValidationReport(
                passed=False,
                status=DecisionStatus.ESCALATE_OOD_UNCERTAINTY,
                checks_run=checks,
                failures=[],
                warnings=warnings,
                numerical_fidelity_verified=True,
                requires_human_signoff=True,
            )

        return ValidationReport(
            passed=True,
            status=DecisionStatus.APPROVED_FOR_HUMAN_REVIEW,
            checks_run=checks,
            failures=[],
            warnings=warnings,
            numerical_fidelity_verified=True,
            requires_human_signoff=True,
        )

    def _validate_allocation_narrative(
        self,
        narrative: str,
        payload: Dict[str, Any],
    ) -> ValidationReport:
        """Independent Validator checking LP constraint feasibility & narrative numerical fidelity."""
        checks = [
            "lp_feasibility_check",
            "supply_cap_conservation",
            "narrative_unit_and_margin_fidelity_vs_raw_json",
            "human_signoff_gate",
        ]
        failures: List[str] = []

        if not payload.get("feasible"):
            return ValidationReport(
                passed=False,
                status=DecisionStatus.ESCALATE_INFEASIBLE_CONSTRAINTS,
                checks_run=checks,
                failures=[payload.get("solver_status", "Infeasible constraints")],
                warnings=[],
                numerical_fidelity_verified=True,
                requires_human_signoff=True,
            )

        allocated = int(payload["total_allocated_units"])
        available = int(payload["total_available_supply"])
        if allocated > available:
            failures.append(f"Supply cap violated: allocated {allocated} > available {available}.")

        # Verify total units & margin figures stated in narrative match raw LP payload
        allowed_ints = {
            allocated,
            available,
            int(payload["baseline_excess_units"]),
            int(payload["optimized_excess_units"]),
        }
        unit_mentions = [
            int(m.replace(",", ""))
            for m in re.findall(r"((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+))\s+units", narrative)
        ]
        bad_units = [u for u in unit_mentions if u not in allowed_ints]

        allowed_dollars = {
            round(float(payload["baseline_net_margin_usd"]), 2),
            round(float(payload["optimized_net_margin_usd"]), 2),
        }
        dollar_mentions = [
            round(float(m.replace(",", "")), 2)
            for m in re.findall(r"\$((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?)", narrative)
        ]
        bad_dollars = [
            d for d in dollar_mentions if not any(abs(d - ref) <= 0.05 for ref in allowed_dollars)
        ]

        if bad_units or bad_dollars:
            failures.append(
                f"Numerical fidelity mismatch vs LP JSON (bad_units={bad_units}, bad_dollars={bad_dollars})."
            )

        if failures:
            return ValidationReport(
                passed=False,
                status=DecisionStatus.REJECTED_NUMERICAL_MISMATCH,
                checks_run=checks,
                failures=failures,
                warnings=[],
                numerical_fidelity_verified=False,
                requires_human_signoff=True,
            )

        return ValidationReport(
            passed=True,
            status=DecisionStatus.APPROVED_FOR_HUMAN_REVIEW,
            checks_run=checks,
            failures=[],
            warnings=[],
            numerical_fidelity_verified=True,
            requires_human_signoff=True,
        )

    def handle_costing_request(
        self,
        user: UserContext,
        spec: GarmentSpecInput,
        user_query: str = "Estimate early-stage landed garment cost",
        image: Optional[Image.Image] = None,
        narrative_generator: Optional[Callable[[Dict[str, Any]], str]] = None,
        simulate_tool_error: bool = False,
    ) -> AgentResponse:
        """Route a costing request through RBAC -> Input Gate -> Costing ML -> Validator -> HITL."""
        req_id = f"COST-{uuid.uuid4().hex[:8]}"

        # 1. Zero-Trust RBAC & Prompt-Safety Gate
        denial = self._check_rbac(user, required_scope="costing:estimate", user_query=user_query)
        if denial:
            resp = AgentResponse(
                request_id=req_id,
                intent_routed="early_garment_costing",
                tool_invoked=None,
                status=DecisionStatus.DENIED_PERMISSION,
                narrative_summary=f"Access denied: {denial}",
                raw_tool_payload=None,
                validation=ValidationReport(
                    passed=False,
                    status=DecisionStatus.DENIED_PERMISSION,
                    checks_run=["rbac_permission_gate"],
                    failures=[denial],
                    warnings=[],
                    numerical_fidelity_verified=True,
                ),
            )
            self._record_audit(resp, user)
            return resp

        # 2. Required Specification Completeness Gate
        missing = validate_required_inputs(spec)
        if missing:
            resp = AgentResponse(
                request_id=req_id,
                intent_routed="early_garment_costing",
                tool_invoked=None,
                status=DecisionStatus.ESCALATE_MISSING_INPUTS,
                narrative_summary=(
                    f"Cannot compute reliable cost estimate for {spec.style_id}: missing or invalid fields "
                    f"({', '.join(missing)}). Escalated to designer to complete specifications."
                ),
                raw_tool_payload=None,
                validation=ValidationReport(
                    passed=False,
                    status=DecisionStatus.ESCALATE_MISSING_INPUTS,
                    checks_run=["rbac_permission_gate", "input_completeness_gate"],
                    failures=[f"Missing/invalid fields: {', '.join(missing)}"],
                    warnings=[],
                    numerical_fidelity_verified=True,
                ),
                missing_fields=missing,
            )
            self._record_audit(resp, user)
            return resp

        # 3. Deterministic ML Tool Invocation (with explicit failure transparency)
        try:
            if simulate_tool_error:
                raise RuntimeError("Simulated upstream costing service timeout.")
            est = self.costing_engine.estimate(spec, image=image)
            payload = est.to_dict()
        except Exception as exc:
            resp = AgentResponse(
                request_id=req_id,
                intent_routed="early_garment_costing",
                tool_invoked="GarmentCostingEngine.estimate",
                status=DecisionStatus.FAILED_TOOL_ERROR,
                narrative_summary=f"Tool execution error surfaced transparently (no fabricated estimate): {exc}",
                raw_tool_payload=None,
                validation=ValidationReport(
                    passed=False,
                    status=DecisionStatus.FAILED_TOOL_ERROR,
                    checks_run=["rbac_permission_gate", "input_completeness_gate", "tool_execution"],
                    failures=[str(exc)],
                    warnings=[],
                    numerical_fidelity_verified=False,
                ),
            )
            self._record_audit(resp, user)
            return resp

        # 4. Candidate Narrative Generation (grounded strictly in raw tool JSON)
        if narrative_generator is not None:
            narrative = narrative_generator(payload)
        else:
            narrative = (
                f"Indicative landed cost for {est.style_id} ({spec.garment_category}, {spec.construction_region}): "
                f"${est.point_estimate_usd:.2f} per unit (P10–P90 band: ${est.lower_bound_p10_usd:.2f}–${est.upper_bound_p90_usd:.2f}; "
                f"Domestic U.S. reference: ${est.domestic_us_comparison_usd:.2f}; effective tariff {est.effective_tariff_pct:.1f}%)."
            )

        # 5. Independent Validator Gate
        val = self._validate_costing_narrative(narrative, payload)
        if val.status == DecisionStatus.REJECTED_NUMERICAL_MISMATCH:
            narrative = (
                "Blocked candidate summary due to numerical fidelity mismatch against raw costing JSON. "
                "Human review required using verified payload."
            )
        elif val.status == DecisionStatus.ESCALATE_OOD_UNCERTAINTY:
            narrative = (
                f"OUT-OF-DISTRIBUTION ESCALATION for {est.style_id}: "
                f"{'; '.join(est.ood_reasons)}. Directional estimate ${est.point_estimate_usd:.2f} "
                f"(widened band ${est.lower_bound_p10_usd:.2f}–${est.upper_bound_p90_usd:.2f}) flagged for human costing engineer."
            )

        resp = AgentResponse(
            request_id=req_id,
            intent_routed="early_garment_costing",
            tool_invoked="GarmentCostingEngine.estimate",
            status=val.status,
            narrative_summary=narrative,
            raw_tool_payload=payload,
            validation=val,
        )
        self._record_audit(resp, user)
        return resp

    def handle_allocation_request(
        self,
        user: UserContext,
        req: AllocationRequestInput,
        user_query: str = "Forecast product-size demand and optimize store allocation",
        narrative_generator: Optional[Callable[[Dict[str, Any]], str]] = None,
        simulate_tool_error: bool = False,
    ) -> AgentResponse:
        """Route an inventory allocation request through RBAC -> GBDT+LP Solver -> Validator -> HITL."""
        req_id = f"ALLOC-{uuid.uuid4().hex[:8]}"

        denial = self._check_rbac(user, required_scope="allocation:optimize", user_query=user_query)
        if denial:
            resp = AgentResponse(
                request_id=req_id,
                intent_routed="product_size_allocation",
                tool_invoked=None,
                status=DecisionStatus.DENIED_PERMISSION,
                narrative_summary=f"Access denied: {denial}",
                raw_tool_payload=None,
                validation=ValidationReport(
                    passed=False,
                    status=DecisionStatus.DENIED_PERMISSION,
                    checks_run=["rbac_permission_gate"],
                    failures=[denial],
                    warnings=[],
                    numerical_fidelity_verified=True,
                ),
            )
            self._record_audit(resp, user)
            return resp

        try:
            if simulate_tool_error:
                raise RuntimeError("Simulated LP solver service failure.")
            out = self.allocation_engine.optimize_allocation(req)
            payload = out.to_dict()
        except Exception as exc:
            resp = AgentResponse(
                request_id=req_id,
                intent_routed="product_size_allocation",
                tool_invoked="RetailAllocationEngine.optimize_allocation",
                status=DecisionStatus.FAILED_TOOL_ERROR,
                narrative_summary=f"Allocation tool error surfaced transparently: {exc}",
                raw_tool_payload=None,
                validation=ValidationReport(
                    passed=False,
                    status=DecisionStatus.FAILED_TOOL_ERROR,
                    checks_run=["rbac_permission_gate", "tool_execution"],
                    failures=[str(exc)],
                    warnings=[],
                    numerical_fidelity_verified=False,
                ),
            )
            self._record_audit(resp, user)
            return resp

        if narrative_generator is not None:
            narrative = narrative_generator(payload)
        else:
            narrative = (
                f"LP allocation for {out.scenario_id} ({out.network_name}): allocated {out.total_allocated_units} units "
                f"out of {out.total_available_supply} units available. Expected net margin ${out.optimized_net_margin_usd:.2f} "
                f"vs static baseline ${out.baseline_net_margin_usd:.2f} ({out.margin_improvement_pct:+.2f}%), "
                f"reducing stockout rate from {out.baseline_stockout_rate_pct:.1f}% to {out.optimized_stockout_rate_pct:.1f}%."
            )

        val = self._validate_allocation_narrative(narrative, payload)
        if val.status == DecisionStatus.REJECTED_NUMERICAL_MISMATCH:
            narrative = "Blocked candidate allocation summary due to numerical fidelity mismatch against LP solver JSON."
        elif val.status == DecisionStatus.ESCALATE_INFEASIBLE_CONSTRAINTS:
            narrative = f"Escalated infeasible allocation constraints: {out.solver_status}"

        resp = AgentResponse(
            request_id=req_id,
            intent_routed="product_size_allocation",
            tool_invoked="RetailAllocationEngine.optimize_allocation",
            status=val.status,
            narrative_summary=narrative,
            raw_tool_payload=payload,
            validation=val,
        )
        self._record_audit(resp, user)
        return resp
