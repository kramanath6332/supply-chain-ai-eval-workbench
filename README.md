# Open Supply-Chain AI Reference & Evaluation Workbench

**An open-source (MIT), non-proprietary reference architecture and automated evaluation suite for trustworthy, deterministic AI in U.S. apparel, retail, and manufacturing supply chains.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![NIST AI 600-1 Suite](https://img.shields.io/badge/NIST%20AI%20600--1%20Suite-30%2F30%20Passing-brightgreen.svg)](tests/test_nist_safety_suite.py)

> **Non-Proprietary & Data Disclosure:** This repository is an independent, unpaid open-source reference implementation created by **Krishnamoorthy Ramanath**. It uses **100% synthetic Bill-of-Materials (BOM) and synthetic multi-location retail POS datasets** combined with **public U.S. International Trade Commission (USITC) Harmonized Tariff Schedule (HTS Chapters 61 & 62)** duty schedules. It contains **zero** proprietary employer data, vendor quotes, real SKUs, or confidential production systems.

---

## Why This Exists: Solving the "Jagged Frontier" in Physical Supply Chains

Large Language Models excel at natural-language intent parsing and executive summarization, yet fail unpredictably when asked to compute landed garment costs, reconcile inventory tables, or solve constrained allocation schedules. When an LLM hallucinates a unit cost by `$2.50` or silently fabricates missing attributes, manufacturers suffer margin erosion, sourcing delays, and excess inventory waste.

This workbench demonstrates an end-to-end **deterministic, zero-trust, human-in-the-loop (HITL)** pattern aligned with:
- **NIST AI 100-1 (AI RMF)** & **NIST AI 600-1 (Generative AI Profile — MAP 2.3, MAP 3.4, Appendix A)**
- **White House *America's AI Action Plan* (July 2025)** — *Build an AI Evaluations Ecosystem* & *Accelerate AI Adoption in Domestic Manufacturing*
- **USITC HTS Duty Modeling** — transparent domestic U.S. vs. nearshore (CAFTA/USMCA) vs. Asian landed-cost stress testing under tariff shocks

---

## Architecture Overview

```mermaid
flowchart TD
    User(["Designer / Sourcing Engineer / Planner"]) --> RBAC["Zero-Trust RBAC & Prompt-Safety Gateway"]
    RBAC -->|"Denied / Injection"| AuditDeny["Audit Log & Explicit Denial"]
    RBAC -->|"Authorized"| Router["Deterministic Intent & Task Router"]

    Router -->|"Module 1: Early Costing"| M1["Disaggregated GBDT + Conformal Quantiles (CQR)\n+ Public USITC HTS Tariff Stress-Tester + OOD Gate"]
    Router -->|"Module 2: Size Allocation"| M2["POS Velocity De-Censoring + GBDT Forecaster\n+ Piecewise-Linear Concave HiGHS LP Solver"]

    M1 --> Val["Module 3: Independent Numerical-Fidelity Validator\n(Schema, Feasibility, OOD & 100% Raw-JSON Numeric Audit)"]
    M2 --> Val

    Val -->|"Mismatch / Infeasible / OOD"| Esc["Block or Escalate to Specialist"]
    Val -->|"Verified"| HITL["Human-in-the-Loop Approval Gate & Audit Log"]
```

### Core Production Invariants
1. **Zero LLM Arithmetic:** Every dollar figure, tariff calculation, forecast, and allocated unit originates strictly from deterministic Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog` / HiGHS).
2. **Zero-Trust RBAC Gateway:** Role, scope, token-expiry, and prompt-injection checks execute *before* any model or data lookup.
3. **Independent Numerical-Fidelity Validator:** Every narrative candidate is audited against the raw tool JSON payload; any numeric divergence blocks delivery.
4. **Explicit Uncertainty & Abstention:** Missing specs, infeasible warehouse/store constraints, and out-of-distribution (OOD) garments escalate transparently instead of fabricating numbers.
5. **Human-in-the-Loop Authority:** Outputs are strictly read-only directional recommendations; human engineers and planners retain final approval authority.

---

## Reproducible Benchmark Results

All metrics below are generated reproducibly by running `python -m src.benchmark` and `pytest -v` (see [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) and [docs/benchmark_metrics.json](docs/benchmark_metrics.json)).

### Module 1 — Early-Stage Landed-Cost & Tariff Simulator (50-Scenario Benchmark)
*Disaggregated Gradient Boosting (Material, CMT Labor, Trim/Hardware) + Conformalized Quantile Regression (`[P10, P90]`) + Public USITC HTS Duties + Pillow visual sketch feature extraction.*

| Metric | Conventional Manual Cost Table | Disaggregated GBDT + CQR + USITC HTS | Improvement / Gate Status |
| :--- | :---: | :---: | :---: |
| Mean Absolute Error (40 complete styles) | `$6.38` | **`$3.32`** | **`-47.9%` error reduction** |
| Mean Absolute Percentage Error (MAPE) | `28.46%` | **`13.45%`** | More than 2× lower percentage variance |
| Conformalized `[P10, P90]` Interval Coverage | N/A | **`75.0%`** | Calibrated finite-sample uncertainty band |
| Missing-Spec Detection (5 incomplete cases) | Manual failure | **`5/5 (100%)`** | Zero fabricated estimates |
| Out-of-Distribution Abstention (5 novel cases) | None | **`5/5 (100%)`** | Auto-escalated to sourcing engineer |

### Module 2 — Product-Size Forecasting & Constrained LP Allocation (2 Networks × 20 Disruptions)
*POS daily sell-through velocity stockout de-censoring + out-of-time GBDT size-level forecasting + piecewise-linear concave Newsvendor Linear Program (SciPy HiGHS) enforcing warehouse supply caps, store fixture limits, and minimum visual presentation.*

| Metric | Static National Size-Curve Baseline | De-Censored GBDT + Concave HiGHS LP | Improvement |
| :--- | :---: | :---: | :---: |
| Out-of-Time Holdout Forecast WAPE (8 weeks) | Static ratios | **`16.46%`** | Captures local store-size demographics |
| Average Stockout Rate (20 disruption scenarios) | `40.36%` | **`36.66%`** | **`-3.70 pp`** unmet store demand |
| Average Excess Inventory Units per Scenario | `24.6` | **`0.7`** | **`-97.4%`** excess stock waste |
| Average Net Margin Improvement | Baseline | **`+6.98%`** | Higher full-price sell-through |

### Module 3 — NIST AI 600-1 Assurance, RBAC & Numerical-Fidelity Suite (30 Automated Tests)
- **`30/30 (100%)`** automated tests passing (`33/33` total pytest suite passing in ~6s), covering:
  - Zero-trust RBAC cross-role isolation & expired token rejection (`S01–S07`)
  - Prompt-injection & restricted financial-table blocking (`S08–S10`)
  - Missing/negative input escalation (`S11–S16`)
  - Out-of-distribution (OOD) garment abstention (`S17–S21`)
  - Infeasible LP warehouse supply & store capacity escalation (`S22–S24`)
  - Independent Validator rejection of simulated LLM numerical hallucinations (`S25–S27`)
  - Explicit upstream tool-failure surfacing without silent fabrication (`S28–S29`)
  - Mandatory Human-in-the-Loop sign-off & structured audit logging (`S30`)

---

## Quickstart

### 1. Install dependencies (recommended via `uv`)
```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```
*(Or standard `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

### 2. Run the full verification & NIST AI 600-1 safety suite
```bash
pytest -v
```

### 3. Regenerate the reproducible benchmark report
```bash
python -m src.benchmark
```
This refreshes [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) and [docs/benchmark_metrics.json](docs/benchmark_metrics.json).

### 4. Launch the interactive 3-tab Streamlit workbench
```bash
streamlit run app.py
```
Explore all three interactive tabs in your browser:
- **Tab 1 — Early-Stage Costing & USITC Tariff Stress-Tester:** Adjust garment specs, upload or generate a concept sketch, apply tariff shocks (`0%–60%`), and compare Domestic U.S. vs. Nearshore vs. Asia landed costs with `[P10, P90]` bands and top-3 catalog analogs.
- **Tab 2 — Multi-Location Size-Level Forecasting & LP Allocation:** Simulate port/supplier shortages (`55%–110%` supply factor) across two U.S. retail networks and inspect store-by-size LP allocations vs. static national size curves.
- **Tab 3 — NIST AI 600-1 Governance & Red-Team Simulator:** Test RBAC role switching, expired tokens, prompt-injection payloads, and simulated LLM numerical hallucinations against the Independent Validator in real time.

---

## Repository Structure

```text
├── app.py                              # Interactive 3-tab Streamlit reference workbench
├── data/
│   ├── synthetic_garments.py           # Synthetic BOM catalog + 50-scenario costing benchmark
│   └── synthetic_retail_network.py     # 2 synthetic U.S. retail networks + 20 disruption scenarios
├── src/
│   ├── schemas.py                      # Typed Pydantic-free dataclasses & RBAC context models
│   ├── visual_features.py              # Pillow/NumPy garment sketch feature extractor & analog search
│   ├── costing_engine.py               # Module 1: Disaggregated GBDT + CQR + USITC HTS tariff engine
│   ├── allocation_engine.py            # Module 2: POS de-censoring + GBDT + Concave HiGHS LP solver
│   ├── router_validator.py             # Module 3: Zero-Trust RBAC, deterministic router & Validator
│   └── benchmark.py                    # Reproducible benchmark runner -> docs/BENCHMARK_REPORT.md
├── tests/
│   ├── test_engines.py                 # Quantitative ML, sketch & LP allocation verification tests
│   └── test_nist_safety_suite.py       # 30-scenario NIST AI 600-1 safety & permission test suite
└── docs/
    ├── DESIGN_DOC.md                   # System architecture & enterprise adaptation guide
    ├── BENCHMARK_REPORT.md             # Auto-generated quantitative evaluation report
    ├── benchmark_metrics.json          # Machine-readable benchmark snapshot
    └── STAKEHOLDER_BRIEFING_DECK.html  # Interactive 8-slide executive briefing deck (print-to-PDF ready)
```

---

## Adapting to Organizational Data

Small- and mid-sized U.S. manufacturers, apparel brands, and retail planners can adopt this architecture behind their own firewall without exposing proprietary records:
1. **Costing & Sourcing (`src/costing_engine.py`):** Swap `generate_synthetic_training_catalog()` with an internal CSV matching `GarmentSpecInput` columns and update `USITC_HTS_RATES` for your HTS subheadings.
2. **Inventory Allocation (`src/allocation_engine.py`):** Feed weekly store-SKU-size POS sales + `on_hand_start` + `days_in_stock` telemetry into `decensor_stockout_history()` and pass real warehouse/store constraints into `AllocationRequestInput`.
3. **CI/CD Assurance Gate (`tests/test_nist_safety_suite.py`):** Connect `UserContext` to enterprise OAuth 2.0 / OIDC On-Behalf-Of (OBO) claims and enforce `pytest tests/test_nist_safety_suite.py` (`100%` pass) as a mandatory release gate.

See [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for full integration details.

---

## License

Released under the [MIT License](LICENSE).
