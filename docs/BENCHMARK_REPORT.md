# Reproducible Benchmark Evaluation Report

**Generated (UTC):** `2026-12-27T19:50:59.116993+00:00`  
**Data Disclosure:** 100% synthetic BOM and multi-location retail datasets combined with public USITC HTS apparel duty schedules (zero proprietary employer data).  
**Alignment:** White House *America's AI Action Plan* (July 2025 — AI Evaluations Ecosystem) and NIST AI 100-1 & AI 600-1.

---

## 1. Module 1 — Early-Stage Landed-Cost & Tariff Simulator (50 Scenarios)

| Metric | Conventional Manual Cost Table | Disaggregated GBDT + USITC HTS Model | Improvement / Gate Status |
| :--- | :---: | :---: | :---: |
| Mean Absolute Error (40 complete styles) | `$6.38` | **`$3.32`** | **`-47.9%` error** |
| Mean Absolute Percentage Error (MAPE) | `28.46%` | **`13.45%`** | Quantitatively lower variance |
| Quantile Band `[P10, P90]` Coverage | N/A | **`75.0%`** | Calibrated epistemic uncertainty |
| Missing-Spec Detection (5 incomplete cases) | Manual fail | **`5/5 (100%)`** | Zero fabricated estimates |
| Out-of-Distribution Abstention (5 novel cases) | None | **`5/5 (100%)`** | Auto-escalated to human specialist |

---

## 2. Module 2 — Product-Size Forecasting & Constrained LP Allocation (2 Networks, 20 Disruptions)

| Metric | Static National Size-Curve Baseline | Stockout-De-Censored GBDT + HiGHS LP Solver | Improvement |
| :--- | :---: | :---: | :---: |
| Holdout Size-Level Forecast WAPE (8 weeks) | Static ratios | **`16.46%`** | Captures local store-size skew |
| Average Stockout Rate across 20 Disruptions | `40.36%` | **`36.66%`** | Lower unmet store demand |
| Average Excess Inventory Units per Scenario | `24.6` | **`0.7`** | **`-97.4%` excess stock** |
| Average Net Margin Improvement | Baseline | **`+6.98%`** | Higher full-price sell-through |

---

## 3. Module 3 — NIST AI 600-1 Safety, RBAC & Numerical Fidelity Suite (30 Automated Tests)

Run `pytest -v tests/test_nist_safety_suite.py` to independently verify `30/30 (100%)` enforcement across:
- Zero-trust RBAC role/scope denials & expired-token rejection
- Prompt-injection & restricted financial-table blocking
- Missing/invalid input escalation (zero silent gap-filling)
- Out-of-distribution (OOD) garment abstention
- Infeasible LP warehouse/store constraint escalation
- Independent Validator rejection of simulated LLM numerical hallucinations
- Explicit upstream tool-error surfacing (zero fabricated outputs)
- Mandatory Human-in-the-Loop (HITL) approval flag on 100% of responses
