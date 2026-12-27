# Architecture & Evaluation Design Document

**Project:** Open Supply-Chain AI Reference & Evaluation Workbench  
**Author:** Krishnamoorthy Ramanath  
**License:** MIT (100% Non-Proprietary · Synthetic & Public U.S. Trade/Retail Data Only)

---

## 1. Objective & Design Philosophy

Enterprise AI failures in physical supply chains stem from the **jagged technology frontier**: Large Language Models excel at natural-language intent parsing and explanation, yet fail unpredictably when asked to compute landed manufacturing costs, reconcile inventory tables, or solve constrained allocation schedules.

This reference architecture enforces five production invariants aligned with **NIST AI 100-1 (AI RMF)**, **NIST AI 600-1 (Generative AI Profile — MAP 2.3, MAP 3.4, Appendix A)**, and ***America's AI Action Plan* (July 2025 — Build an AI Evaluations Ecosystem)**:

1. **Zero LLM Arithmetic:** All costs, forecasts, and inventory allocations originate strictly from dedicated Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog`).
2. **Zero-Trust RBAC Gateway:** Role and token checks execute *before* any tool or data lookup, blocking cross-role invocation, expired sessions, and prompt-injection/restricted-table queries.
3. **Independent Numerical-Fidelity Validator:** Every candidate narrative is audited against the raw tool JSON payload; any numeric divergence blocks delivery.
4. **Explicit Uncertainty & Abstention:** Missing specs, infeasible LP constraints, and out-of-distribution (OOD) garments escalate transparently instead of fabricating numbers.
5. **Human-in-the-Loop (HITL) Decision Authority:** Outputs are strictly read-only directional recommendations; sourcing engineers and planners retain final approval authority.

---

## 2. System Architecture

```mermaid
flowchart TD
    User(["Designer / Sourcing Engineer / Planner"]) --> RBAC["Zero-Trust RBAC & Prompt-Safety Gateway"]
    RBAC -->|"Denied / Injection"| AuditDeny["Audit Log & Explicit Denial"]
    RBAC -->|"Authorized"| Router["Deterministic Intent & Task Router"]

    Router -->|"Early Costing"| M1["Module 1: Landed-Cost & USITC Tariff Engine\n(Disaggregated GBDT + Conformal P10/P90 CQR + OOD Gate)"]
    Router -->|"Inventory Allocation"| M2["Module 2: Size-Level Forecast & HiGHS LP Solver\n(POS Velocity De-Censoring + Piecewise-Linear Concave LP)"]

    M1 --> Val["Independent Validator Agent\n(Schema, Feasibility, OOD & 100% Raw-JSON Numeric Audit)"]
    M2 --> Val

    Val -->|"Mismatch / Infeasible / OOD"| Esc["Block or Escalate to Specialist"]
    Val -->|"Verified"| HITL["Human-in-the-Loop Approval Gate & Audit Log"]
```

---

## 3. Adapting to Real Organizational Data

Organizations can evaluate and adapt this reference implementation using their own authorized records without sharing proprietary data externally:

- **Module 1 (Costing & Tariff Simulation):** Replace `generate_synthetic_training_catalog()` with an internal CSV matching `GarmentSpecInput` columns (`garment_category`, `fabric_type`, `fabric_gsm`, `seam_complexity_score`, `trim_count`, `size_grade_span`, `order_volume_units`, `construction_region`, historical `material_usd`, `cmt_labor_usd`, `trim_hardware_usd`) and update HTS duty schedules in `src/costing_engine.py`.
- **Module 2 (Size-Level Allocation):** Supply weekly store-SKU-size POS sales + on-hand inventory logs (`week`, `store_id`, `size`, `observed_sales`, `on_hand_start`, `stocked_out`) to `decensor_stockout_history()` and pass real warehouse supply and store fixture capacities into `AllocationRequestInput`.
- **Module 3 (Assurance & Governance):** Wire `UserContext` to enterprise OAuth 2.0 / OIDC On-Behalf-Of (OBO) claims and run `pytest tests/test_nist_safety_suite.py` as a mandatory CI/CD release gate (`100%` pass required before deployment).
