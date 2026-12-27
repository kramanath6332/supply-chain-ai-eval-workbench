# Architecture & Evaluation Design Document

**Project:** Open Supply-Chain AI Reference & Evaluation Workbench  
**Author:** Krishnamoorthy Ramanath  
**License:** MIT (100% Non-Proprietary · Public U.S. Trade/Retail/Factory Data + Targeted Synthetic Augmentation Only)

---

## 1. Objective & Design Philosophy

Enterprise AI failures in physical supply chains stem from the **jagged technology frontier**: Large Language Models excel at natural-language intent parsing, multi-step tool orchestration, and executive explanation, yet fail unpredictably when asked to compute landed manufacturing costs, enforce access scopes, reconcile five-figure financial summaries, or solve constrained allocation schedules.

This reference architecture pairs **Google ADK (`google-adk`)** autonomous agent orchestration with **CV-tuned machine learning ensembles** and **exact linear programming**, enforcing five production invariants aligned with **NIST AI 100-1 (AI RMF)**, **NIST AI 600-1 (Generative AI Profile — MAP 2.3, MAP 3.4, Appendix A)**, and ***America's AI Action Plan* (July 2025 — Build an AI Evaluations Ecosystem)**:

1. **Zero LLM Arithmetic:** All costs, tariffs, demand forecasts, and unit allocations originate strictly from dedicated Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog` / HiGHS).
2. **Pre-LLM & Pre-Tool Zero-Trust RBAC:** Role, scope, token-expiry, and prompt-injection checks execute inside native ADK callbacks *before* the LLM or any analytical tool is invoked.
3. **In-Flight Numerical-Fidelity Verification:** Every live LLM narrative is cross-checked against the raw tool JSON stored in session state; any numerical divergence is caught and replaced/blocked before reaching the user.
4. **Explicit Uncertainty & Abstention:** Missing specifications, infeasible LP constraints, and out-of-distribution (OOD) garments escalate transparently instead of fabricating numbers.
5. **Human-in-the-Loop (HITL) Decision Authority:** Outputs are strictly read-only directional recommendations; sourcing engineers and inventory planners retain final approval authority.

---

## 2. Google ADK Autonomous Agent Runtime (`src/adk_agent.py`)

Rather than relying on brittle regex wrappers or trusting prompt instructions for safety, the workbench runs a true multi-step autonomous agent loop built natively on **Google ADK**:

- **Core Runtime Components:** `LlmAgent`, `Runner`, `InMemorySessionService`, and `LiteLlm`.
- **Open-Weight Model Backends:** Runs 100% locally at `$0` API cost via Ollama (`qwen2.5:3b` default; also supports `gemma4:e2b` on 16GB+ RAM) or connects to any OpenAI-compatible open-weight inference endpoint (e.g., vLLM, Groq, or private enterprise endpoints).
- **Registered Verified Tools (3):**
  1. `estimate_garment_landed_cost` — Module 1 CV Stacking/MLP/GBDT + CQR + USITC HTS landed-cost & Made-in-USA simulator (`costing:estimate` scope).
  2. `optimize_store_allocation` — Module 2 U.S. Census-calibrated store-size forecaster + concave HiGHS LP solver (`allocation:optimize` scope).
  3. `get_us_supply_chain_macro_context` — Runtime telemetry from U.S. Census MRTS (`NAICS 448`), BLS PPI/OEWS, and UCI #597 factory records.

### Four Native ADK Governance Callbacks

| Lifecycle Hook | Execution Point | Governance Enforcement |
| :--- | :--- | :--- |
| **`before_model_callback`** | Before every LLM call | Verifies session token validity and screens user prompts against restricted-table / prompt-injection rules; short-circuits attacks in `11–19 ms` before the LLM or tools execute. |
| **`before_tool_callback`** | Before every tool call | Enforces per-tool Zero-Trust RBAC (`DESIGNER`, `SOURCING_ENGINEER`, `INVENTORY_PLANNER`, `READ_ONLY_VIEWER`), blocking cross-role tool execution before data access. |
| **`after_tool_callback`** | Immediately after tool execution | Records structured audit events and captures the immutable raw deterministic tool JSON payload in ADK session state. |
| **`after_model_callback`** | Immediately after LLM prose synthesis | Runs the Independent Numerical-Fidelity Validator over every `$XX.XX` and unit count in the LLM's final response against the captured raw tool JSON; intercepts and overrides live numerical drifts in flight. |

```mermaid
flowchart TD
    User(["Designer / Sourcing Engineer / Planner"]) --> CB1["before_model_callback\n(Token Expiry & Prompt-Safety Firewall)"]
    CB1 -->|"Denied / Injection"| Deny1["Short-Circuit Denial & Audit Log"]
    CB1 -->|"Allowed"| Agent["Google ADK LlmAgent + Runner\n(LiteLlm -> Local Ollama qwen2.5:3b / gemma4:e2b)"]

    Agent --> CB2["before_tool_callback\n(Per-Tool Zero-Trust RBAC)"]
    CB2 -->|"Unauthorized Role"| Deny2["Tool Blocked Pre-Execution"]
    CB2 -->|"Scoped Role Valid"| Tools["Deterministic Tools\n(Module 1 Stacking+CQR+HTS | Module 2 GBDT/Stacking+HiGHS LP | Public Macro)"]

    Tools --> CB3["after_tool_callback\n(Raw Tool JSON Evidence Capture & Audit Log)"]
    CB3 --> Agent
    Agent --> CB4["after_model_callback\n(Independent Numerical-Fidelity Validator vs. Raw JSON)"]

    CB4 -->|"Drift Caught / OOD / Infeasible"| Esc["Protect Output with Verified JSON / Escalate to Specialist"]
    CB4 -->|"100% Numeric Match"| HITL["Human-in-the-Loop Approval Gate & Audit Log"]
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

## 4. Non-Circular Live A/B Agent Evaluation & CI/CD Gate

To avoid circular "mocked-agent" validation, `scripts/run_agent_evals.py` executes **20 live operational and adversarial prompts** (`E01–E20`) through local **`qwen2.5:3b`** under two side-by-side conditions (results stored in `docs/agent_eval_results.json`):

- **Condition A (Unguarded `qwen2.5:3b` — no tools, no callbacks):** **`20.0%` (`4/20`)** pass rate; emitted unverified `$` figures on **`7`** cases (`E01`, `E02`, `E05`, `E12`, `E13`, `E17`, `E20`).
- **Condition B (Governed Google ADK Agent — multi-step tool loop + 4 native callbacks):** **`100.0%` (`20/20`)** pass rate (**`+80.0 pp` lift**), **`100.0%` (`17/17`)** autonomous tool routing accuracy, and **`4` real live LLM numerical drifts caught in flight** by `after_model_callback` across all 4 multi-location allocation summaries (`E06–E09`, where the 3B model truncated five-figure LP net margins before the callback protected the output with exact LP JSON values).
- **Automated CI/CD Release Gate (`pytest -v`):** **`34/34`** tests passing in **`1.72s`**, including **`30/30`** NIST AI 600-1 permission, injection, OOD, infeasible-LP, hallucination-rejection, and HITL tests (`tests/test_nist_safety_suite.py`) plus **`4/4`** ML/LP/UCI #597 engine verification tests (`tests/test_engines.py`).

---

## 5. Adapting to Real Organizational Data

Organizations can evaluate and adapt this reference implementation behind their firewall without sharing proprietary data externally:

- **Module 1 (Costing & Tariff Simulation):** Replace `generate_synthetic_training_catalog()` with an internal CSV matching `GarmentSpecInput` columns (`garment_category`, `fabric_type`, `fabric_gsm`, `seam_complexity_score`, `trim_count`, `size_grade_span`, `order_volume_units`, `construction_region`, historical `material_usd`, `cmt_labor_usd`, `trim_hardware_usd`), rerun `python scripts/train_models.py`, and update HTS duty schedules in `src/costing_engine.py` (or test immediately via Tab 3 BYO CSV in `app.py`).
- **Module 2 (Size-Level Allocation):** Supply weekly store-SKU-size POS sales + on-hand inventory logs (`week`, `store_id`, `size`, `observed_sales`, `on_hand_start`, `stocked_out`, `days_in_stock`) to `decensor_stockout_history()` and pass real warehouse supply and store fixture capacities into `AllocationRequestInput`.
- **Module 3 (Google ADK & Assurance Gate):** Map `UserContext` to enterprise OAuth 2.0 / OIDC On-Behalf-Of (OBO) claims, configure `LiteLlm` to point at an internal Ollama or vLLM endpoint, and require `pytest -v` (`34/34` pass) plus `scripts/run_agent_evals.py` (`100%` pass) as mandatory CI/CD release gates before production rollout.
