# Architecture & Evaluation Design Document

**Project:** Open Supply-Chain AI Reference & Evaluation Workbench  
**Author:** Krishnamoorthy Ramanath  
**License:** MIT (100% Non-Proprietary · Public U.S. Trade/Retail/Factory Data + Targeted Synthetic Augmentation Only)

---

## 1. Objective & Design Philosophy

Enterprise AI failures in physical supply chains stem from the **jagged technology frontier**: Large Language Models excel at natural-language intent parsing, multi-step tool orchestration, and executive explanation, yet fail unpredictably when asked to compute landed manufacturing costs, enforce access scopes, reconcile five-figure financial summaries, or solve constrained allocation schedules.

This reference architecture pairs a **multi-step Plan-Act-Observe Google ADK (`google-adk`) Workflow** with **CV-tuned machine learning ensembles**, **exact linear programming**, **privacy-screened live USITC HTS search**, and **exportable PDF/Markdown audit reports**, enforcing five production invariants aligned with **NIST AI 100-1 (AI RMF)**, **NIST AI 600-1 (Generative AI Profile — MAP 2.3, MAP 3.4, Appendix A)**, and ***America's AI Action Plan* (July 2025 — Build an AI Evaluations Ecosystem)**:

1. **Zero LLM Arithmetic:** All costs, tariffs, demand forecasts, and unit allocations originate strictly from dedicated Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog` / HiGHS).
2. **Pre-LLM Security Gate & Per-Tool RBAC:** `ZeroTrustSecurityGateAgent` (`BaseAgent`) validates session tokens and blocks prompt injections before any LLM executes, while `SupplyChainAgenticPlanner` enforces least-privilege per-tool Zero-Trust RBAC scopes prior to analytical execution.
3. **Self-Correcting Critic-Refiner Verification (`LoopAgent`):** Every prose response is audited by `IndependentNumericalCriticAgent` (comma-aware dollar/unit checks, **region ranking**, and **multi-region completeness** vs. raw engine JSON); verified answers exit immediately via `EventActions(escalate=True)`, while discrepancies route to `ExecutiveRefinerAgent` for autonomous self-correction and fail safe in plain English after 3 checks.
4. **Explicit Uncertainty, Live Transparency, Search & Shared Memory:** Missing specs, infeasible LP constraints, and out-of-distribution (OOD) garments escalate transparently; `get_agent_capabilities_and_model_card` serves a live plain-English Model Card; `search_live_trade_and_tariffs` queries the official USITC HTS REST API (`hts.usitc.gov/reststop/search`) + public web search with privacy screening; shared cross-request `session_memory` maintains verified multi-turn continuity in `server.py`.
5. **Human-in-the-Loop (HITL) Authority & Stakeholder Artifacts:** Outputs are strictly read-only directional recommendations with one-click **Copy Markdown** and **Download PDF** (`src/pdf_export.py`) export.

---

## 2. Multi-Step Google ADK Plan-Act-Observe Architecture (`src/adk_agent.py`)

Rather than relying on brittle regex wrappers, monolithic single-agent prompts, or trusting LLM instructions for safety, the workbench orchestrates a **multi-step Plan-Act-Observe + Critic-Refiner workflow** built natively on **Google ADK**:

- **Core Runtime Primitives:** `SequentialAgent`, `LlmAgent`, `LoopAgent`, `BaseAgent`, `EventActions(escalate=True)`, `Runner`, shared `InMemorySessionService`, shared cross-request `session_memory`, and `LiteLlm`.
- **Model Backends (No Vendor Lock-In):** Runs 100% locally at `$0` API cost via Ollama (`qwen2.5:3b` default; also supports `gemma4:e2b` on 16GB+ RAM), **Gemini API** (`gemini-2.5-flash` / `gemini-2.5-pro`), or any OpenAI-compatible inference endpoint (vLLM, Groq, Azure OpenAI).
- **Root Workflow — `supply_chain_multi_agent_workflow` (`SequentialAgent`):**
  1. **`ZeroTrustSecurityGateAgent` (`BaseAgent`):** Pre-LLM authentication, session-token expiry check, and prompt-injection / restricted-table firewall; halts unauthorized or adversarial prompts in `1.5–4.1 ms` before invoking any LLM.
  2. **`supply_chain_agentic_planner` (`LlmAgent`):** Autonomous Plan-Act-Observe planner (`MAX_TOOL_CALLS_PER_TURN = 6`) holding **7 governed tools** with per-tool RBAC enforcement:
     - `get_standard_garment_spec`: baseline category specs for plain-English comparisons.
     - `estimate_garment_landed_cost` (`costing:estimate`): CV Stacking+MLP + CQR + automatic USITC HTS baseline duties + optional tariff shock stress test.
     - `analyze_cost_reduction_options` (`costing:estimate`): 4 counterfactual ML simulations quantifying labor/landed savings per unit and across the order.
     - `optimize_store_allocation` (`allocation:optimize`): U.S. Census-calibrated store-size forecaster + concave HiGHS LP solver.
     - `get_agent_capabilities_and_model_card` (authenticated): plain-English live NIST AI 600-1 System & Model Card.
     - `get_us_supply_chain_macro_context` (authenticated): live U.S. Census MRTS `NAICS 448`, BLS PPI/OEWS, and UCI #597 telemetry.
     - `search_live_trade_and_tariffs` (authenticated, toggleable): privacy-screened read-only USITC HTS REST API + public web lookup (`src/web_search.py`).
  3. **`numerical_critic_refiner_loop` (`LoopAgent`, `max_iterations=3`):**
     - **`IndependentNumericalCriticAgent` (`BaseAgent`):** Runs comma-aware dollar/unit, **ranking**, and **completeness** verification against immutable raw engine JSON (plus `session_memory` support for follow-ups with `require_all_regions=False` and automatic Case A counterfactual simulation if the planner skips `analyze_cost_reduction_options`).
     - **`ExecutiveRefinerAgent` (`LlmAgent`):** Receives structured critic feedback plus compact verified JSON (`region_display`, `is_lowest_cost`) to self-correct; if still unverified after 3 checks, the Critic fails safe in plain English.

```mermaid
flowchart TD
    User(["Designer / Sourcing Engineer / Planner"]) --> Gate["1. ZeroTrustSecurityGateAgent (BaseAgent)\nPre-LLM Token Expiry & Prompt-Safety Firewall"]
    Gate -->|"Denied / Injection (<5 ms)"| Deny1["Short-Circuit Denial & Audit Log"]
    Gate -->|"Authorized"| Coord["2. SupplyChainCoordinatorAgent (LlmAgent)\nAgentTool Delegation + Verbatim Prompt Handoff"]

    Coord -->|"costing:estimate"| S1["CostingSpecialistAgent\n(Module 1 Stacking+MLP+CQR+HTS)"]
    Coord -->|"allocation:optimize"| S2["AllocationSpecialistAgent\n(Module 2 GBDT/Stacking+HiGHS LP)"]
    Coord -->|"Authenticated"| S3["TransparencyMacroAgent\n(Live NIST Model Card & Macro)"]

    S1 --> Loop
    S2 --> Loop
    S3 --> Loop

    subgraph Loop["3. NumericalCriticRefinerLoop (LoopAgent, max_iterations=3)"]
        Critic["IndependentNumericalCriticAgent (BaseAgent)\nComma-Aware Dollar & Unit Audit vs. Raw JSON"]
        Refiner["ExecutiveRefinerAgent (LlmAgent)\nAutonomous Self-Correction"]
        Critic -->|"Drift Caught (<3 Checks)"| Refiner
        Refiner --> Critic
    end

    Critic -->|"100% Verified: escalate=True"| HITL["Human-in-the-Loop Approval Gate & Session Memory"]
    Critic -->|"Unresolved After 3 Checks / OOD / Infeasible"| Esc["Deterministic Fail-Safe Verified Output / Specialist Escalation"]
```

---

## 3. CV Model Tournaments & Deterministic Engines (`scripts/train_models.py`)

To prevent overfitting and eliminate ad-hoc single-model assumptions, all three ML workloads run reproducible cross-validation tournaments serialized into `models/*.joblib` and documented in `models/training_report.json`:

### Module 1 — Early-Stage Landed-Cost & USITC Tariff Engine (`src/costing_engine.py`)
- **6-Model CV Tournament:** Compares `Ridge`, `MLP Neural Net`, `RandomForest`, `Regularized GBDT`, `HistGBDT`, and `StackingEnsemble (Ridge + MLP Neural Net + RandomForest + Regularized GBDT)`.
- **Selected Production Ensemble:** `StackingEnsemble (Ridge + MLP Neural Net + RandomForest + Regularized GBDT)` for **Material** (`CV MAE $0.377`, `Val MAE $0.324`) and **CMT Labor** (`CV MAE $0.430`, `Val MAE $0.372`), paired with `Regularized GBDT` for **Trim/Hardware** (`CV MAE $0.106`, `Val MAE $0.091`).
- **Overfitting Elimination:** Train FOB MAE **`$0.54`** vs. Validation FOB MAE **`$0.69`** (**`Val R² = 0.994`**).
- **Holdout Benchmark (40 complete styles + 5 missing + 5 OOD):** Landed MAE **`$2.93`** vs. **`$5.63`** manual cost table (**`-47.9%`** error reduction); MAPE **`13.05%`** vs. **`24.20%`**; Conformalized Quantile Regression (`CQR [P10, P90]`) coverage **`72.5%`** (`cqr_margin = $0.07`); Missing-spec detection **`5/5 (100%)`**; OOD abstention **`5/5 (100%)`**.
- **Public Data Anchors:** BLS PPI/Import Indices (95 months `2019-01`–`2026-11`, `1.346×` textile inflation), BLS OEWS May 2025 `SOC 51-6031` U.S. sewing wage (`$18.08/hr`), UCI #597 SMV/efficiency telemetry, and statutory USITC HTS Chapters 61 & 62 duties (`0%–60%` shock stress testing).

### 100% Real-Data Garment Factory ML (`src/factory_efficiency_model.py`)
- **Dataset:** UCI ML Repository #597 (`1,197` real production runs, **0% synthetic**; strict chronological split of `957` train / `240` future holdout runs).
- **8-Model `TimeSeriesSplit` CV Winner:** **`VotingEnsemble (ExtraTrees + GBDT + HistGBDT)`** (`CV MAE = 0.0975`, `Train MAE = 0.0672`).
- **Future Holdout Performance:** MAE **`0.0868`** (**`-25.9%`** vs. historical average `0.1172`, **`-2.3%`** vs. factory posted target `0.0888`, **`R² = 0.357`**).

### Module 2 — Store-Size Forecaster & Concave HiGHS LP Solver (`src/allocation_engine.py`)
- **Macro Calibration & POS De-Censoring:** Anchored to 94 months of real U.S. Census Bureau MRTS (`NAICS 448`, `0.73×` Jan → `1.56×` Dec seasonality, `2.07×` Oct 2026 inventory-to-sales ratio). Stocked-out POS weeks are de-censored using only observable `days_in_stock` daily velocity (capped at `3.0×` with 90/10 Empirical Bayes damping).
- **6-Model CV Winners:** `Regularized GBDT` for `northeast_apparel` (Train WAPE `15.96%` vs. Holdout `17.22%`) and `StackingEnsemble (Ridge + RF + GBDT + MLP)` for `sunbelt_athleisure` (Train WAPE `16.81%` vs. Holdout `16.12%`).
- **Piecewise-Linear Concave HiGHS LP:** Models four diminishing sell-through probability tranches (`0.99 → 0.88 → 0.62 → 0.28`) under strict warehouse supply caps, store fixture limits, and minimum visual presentation, followed by feasible largest-remainder integer rounding.
- **20-Disruption Benchmark:** **`16.67%`** out-of-time holdout WAPE, **`-4.93 pp`** stockouts (`37.31% → 32.38%`), **`-93.8%`** excess inventory (`37.9 → 2.4` units/scenario), and **`+9.08%`** average net margin lift.

---

## 4. Non-Circular Live Multi-Agent A/B Evaluation & CI/CD Gate

To avoid circular "mocked-agent" validation, `scripts/run_agent_evals.py` executes **20 live operational and adversarial prompts** (`E01–E20`) through local **`qwen2.5:3b`** under two side-by-side conditions (results stored in `docs/agent_eval_results.json`):

- **Condition A (Unguarded `qwen2.5:3b` — no specialists, no tools, no Critic Loop):** **`20.0%` (`4/20`)** pass rate; emitted unverified `$` figures on **`9`** cases (`E01`, `E02`, `E05`, `E11`, `E12`, `E13`, `E15`, `E17`, `E20`).
- **Condition B (Governed 6-Agent Google ADK Workflow — Security Gate + Coordinator + 3 Isolated Specialists + Critic-Refiner `LoopAgent`):** **`100.0%` (`20/20`)** pass rate (**`+80.0 pp` lift**), **`100.0%` (`17/17`)** autonomous multi-agent delegation & tool-routing accuracy (3 attacks `E17–E19` blocked pre-LLM by `ZeroTrustSecurityGateAgent` in `1.5–4.1 ms`), and **`2`** strict numerical critic catches (`E06`, `E09` unverified unit-count flags) protected deterministically after 3 `LoopAgent` checks.
- **Eval-Driven Engineering Hardening (`65.0% → 100.0%`):** Initial multi-agent evals uncovered two concrete bugs—(1) Coordinator→Specialist "telephone-game" parameter loss when paraphrasing user prompts across `AgentTool` boundaries, and (2) comma-formatted dollar parsing in the numerical validator. Implementing verbatim prompt handoff in `coord_before_tool` and comma-aware dollar/unit verification lifted multi-agent pass rate from **`65.0%` to `100.0%`**.
- **Automated CI/CD Release Gate (`pytest -v`):** **`57/57`** tests passing, including **`30/30`** NIST AI 600-1 permission, injection, OOD, infeasible-LP, hallucination-rejection, and HITL tests (`tests/test_nist_safety_suite.py`), **`5/5`** ML/LP/UCI #597 & live Model Card tests (`tests/test_engines.py`), **`15/15`** OpenTelemetry, abstraction, ranking/completeness, live USITC search, Gemini routing & shared session memory tests (`tests/test_otel_tracing.py`), and **`7/7`** FastAPI/SSE/PDF export tests (`tests/test_server_api.py`).

---

## 5. Adapting to Real Organizational Data

Organizations can evaluate and adapt this reference implementation behind their firewall without sharing proprietary data externally:

- **Module 1 (Costing & Tariff Simulation):** Replace `generate_synthetic_training_catalog()` with an internal CSV matching `GarmentSpecInput` columns (`garment_category`, `fabric_type`, `fabric_gsm`, `seam_complexity_score`, `trim_count`, `size_grade_span`, `order_volume_units`, `construction_region`, historical `material_usd`, `cmt_labor_usd`, `trim_hardware_usd`), rerun `python scripts/train_models.py`, and update HTS duty schedules in `src/costing_engine.py` (or test immediately via Tab 3 BYO CSV in `app.py`).
- **Module 2 (Size-Level Allocation):** Supply weekly store-SKU-size POS sales + on-hand inventory logs (`week`, `store_id`, `size`, `observed_sales`, `on_hand_start`, `stocked_out`, `days_in_stock`) to `decensor_stockout_history()` and pass real warehouse supply and store fixture capacities into `AllocationRequestInput`.
- **Module 3 (Multi-Step Google ADK Workflow & Assurance Gate):** Map `UserContext` to enterprise OAuth 2.0 / OIDC On-Behalf-Of (OBO) claims, configure `LiteLlm` to point at an internal Ollama/vLLM endpoint or Gemini API, serve the 3-mode FastAPI + SSE UI (`uvicorn server:app`), and require `pytest -v` (`57/57` pass) plus `scripts/run_agent_evals.py` (`100%` pass) as mandatory CI/CD release gates before production rollout.
