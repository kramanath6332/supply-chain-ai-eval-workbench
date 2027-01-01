# Architecture & Evaluation Design Document

**Project:** Open Supply-Chain AI Reference & Evaluation Workbench  
**Author:** Krishnamoorthy Ramanath  
**License:** MIT (100% Non-Proprietary · Public U.S. Trade/Retail/Factory Data + Targeted Synthetic Augmentation Only)

---

## 1. Objective & Design Philosophy

Enterprise AI failures in physical supply chains stem from the **jagged technology frontier**: Large Language Models excel at natural-language intent parsing, multi-step orchestration, and executive explanation, yet fail unpredictably when asked to compute landed manufacturing costs, enforce access scopes, reconcile five-figure financial summaries, or solve constrained allocation schedules.

This reference architecture pairs a **Pure Agentic A2UI v1.0 UI**, a **Native Google ADK Gemini runtime with 3-tier automatic failover**, **Zero-Trust `/api/v1` JWT/RBAC**, an **ANSI-SQL Data Vault 2.0 warehouse**, **CV-tuned ML ensembles**, **exact HiGHS linear programming**, and **privacy-screened live USITC HTS Ch. 61/62 search**, enforcing five production invariants aligned with **NIST AI 100-1 (AI RMF)**, **NIST AI 600-1 (Generative AI Profile — MAP 2.3, MAP 3.4, Appendix A)**, and ***America's AI Action Plan* (July 2025 — Build an AI Evaluations Ecosystem)**:

1. **Zero LLM Arithmetic:** All costs, tariffs, demand forecasts, and unit allocations originate strictly from dedicated Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog` / HiGHS).
2. **Pre-LLM Security Gate, Role-Filtered Tool Binding & Zero-Trust `/api/v1`:** `ZeroTrustSecurityGateAgent` (`BaseAgent`) validates session state and blocks prompt injections pre-LLM (`<5 ms`), `/api/v1` enforces HS256 Bearer JWT authentication and session ownership (`401`/`403`), and the planner binds only the tools allowed for the authenticated role (plus `report_insufficient_role_permissions`).
3. **Self-Correcting Critic-Refiner Verification (`LoopAgent`):** `IndependentNumericalCriticAgent` audits comma-aware dollar/unit fidelity, **region ranking**, **multi-region completeness**, and **internal-jargon leakage** (`_INTERNAL_MECHANICS_RE`) against immutable raw engine JSON; verified drafts exit immediately via `EventActions(escalate=True)`, while discrepancies route to `ExecutiveRefinerAgent` (max 3 checks) with deterministic plain-English fail-safe fallback.
4. **Declarative A2UI v1.0 Trusted Catalog (`src/a2ui.py`, `web/a2ui_renderer.js`):** Interactive `TimeSeriesChart`, `Slider`, `ChoicePicker`, `Button`, `FileUpload`, `DataTable`, `MetricTile`, and `BarBreakdown` surfaces stream directly inside the conversation with RFC 6901 JSON Pointer bindings and strict schema validation — eliminating static dashboard chrome and arbitrary HTML generation.
5. **Auditability, Data Vault 2.0 & Human-in-the-Loop Authority:** Every verified costing estimate, allocation plan, and evaluation run persists immutably in SQLite Data Vault 2.0 (`docs/DATA_MODEL.md`) and `eval_runs`/`eval_case_results`, with server-side PDF export (`GET /api/v1/sessions/{sid}/export.pdf`).

---

## 2. Google ADK Runtime & 3-Tier Automatic Failover (`src/adk_agent.py`, `server.py`)

- **Core Runtime:** Native `google.adk.models.google_llm.Gemini` (`SequentialAgent`, `LlmAgent`, `LoopAgent`, `BaseAgent`, `Runner`), with an **isolated `InMemorySessionService` per governed turn** so transient API errors (`429`/`503`) never corrupt session history or inflate token context.
- **3-Tier Failover Chain:**
  1. **Tier 1 (Primary):** `gemini:gemini-3.5-flash-lite` (fast native Gemini with bounded `HttpOptions(timeout=20000)` + `HttpRetryOptions(attempts=2)`).
  2. **Tier 2 (Cloud Backup):** `gemini:gemini-3.7-flash` (separate per-model quota bucket, fail-fast) — or an optional independent second cloud vendor via `BACKUP_PROVIDER_*` env vars.
  3. **Tier 3 (Offline Local Backup):** `ollama:qwen2.5:3b` via LiteLLM (`$0` cost, zero external egress).
  - Every failover emits an `llm_failover` event to SQLite `audit_events`.
- **11 Role-Filtered Governed Tools:**
  - `get_standard_garment_spec` (`costing:estimate`)
  - `estimate_garment_landed_cost` (`costing:estimate`, includes inline `data_sources`, `lead_time_days`, `trade_agreement`, and **Top 3 Nearest Historical Style Analogs**; deterministic exact-quote unknown-spec abstention guard)
  - `analyze_cost_reduction_options` (`costing:estimate`, region/category/volume-aware 4 counterfactual ML levers)
  - `analyze_reshoring_breakeven_and_split` (`costing:estimate`, Made-in-USA tariff breakeven + dual-sourcing blend)
  - `open_batch_bom_scorer` (`costing:estimate`, streams interactive A2UI v1.0 CSV uploader & sample scorer)
  - `optimize_store_allocation` (`allocation:optimize`, Census-calibrated ML + concave HiGHS LP + top 5 at-risk stores)
  - `get_demand_forecast_timeseries` (`allocation:optimize`, streams interactive 56-week ML forecast + actuals toggle OR **all 94 months `2019–2026`** of real U.S. Census MRTS sales)
  - `get_agent_capabilities_and_model_card` (authenticated, live NIST AI 600-1 System & Model Card)
  - `get_us_supply_chain_macro_context` (authenticated, live Census/BLS/UCI telemetry)
  - `search_live_trade_and_tariffs` (authenticated, privacy-screened USITC HTS **Chapters 61 & 62** + USTR/CBP/Federal Register search)
  - `report_insufficient_role_permissions` (explicit role-boundary refusal for cross-role asks)

---

## 3. Pure Agentic A2UI v1.0 & Bidirectional Actions

- **Server-Side Builder & Validator (`src/a2ui.py`):** Validates every message against `A2UI_TRUSTED_CATALOG` (`Card`, `Row`, `Text`, `Badge`, `MetricTile`, `DataTable`, `BarBreakdown`, `Divider`, `CheckBox`, `TimeSeriesChart`, `Slider`, `ChoicePicker`, `Button`, `FileUpload`) before transmission.
- **Client Runtime (`web/a2ui_renderer.js`):** Renders validated surfaces safely via DOM APIs (XSS-safe Markdown via `renderMarkdown()` for prose), interactive pure-SVG `TimeSeriesChart` with hover tooltips and live actuals overlay toggle, and in-place `applyMessages()` patching.
- **Authenticated Action Endpoint (`POST /api/v1/a2ui/action`):** Dispatches `reoptimize_allocation` (requires `allocation:optimize`) and `score_sample_bom` (requires `costing:estimate`), persists results to Data Vault 2.0, logs to `audit_events`, and returns `updateDataModel`/`updateComponents` patches without losing conversation context.

---

## 4. Data Vault 2.0 & SQLite Persistence (`src/data_vault.py`, `src/storage.py`)

See [docs/DATA_MODEL.md](DATA_MODEL.md) for the complete ER diagram and column definitions:
- **5 Hubs:** `hub_style`, `hub_region`, `hub_network`, `hub_store`, `hub_week`
- **4 Links:** `lnk_style_region_estimate`, `lnk_network_store`, `lnk_store_pos_week`, `lnk_network_allocation`
- **7 Insert-Only Satellites (SHA-256 HashDiff):** `sat_garment_spec`, `sat_region_economics`, `sat_cost_estimate`, `sat_store_profile`, `sat_pos_week`, `sat_allocation_plan`, `sat_hts_rate`
- **1 Reference Table:** `ref_bls_macro`
- **5 Information Mart Views:** exposed in Admin → **Data Vault 2.0**
- **Application Operational Tables:** `sessions` (ownership-bound), `turns` (immutable DTOs backing server-side PDF export), `audit_events`, `eval_runs`, and `eval_case_results`.

---

## 5. CV Model Tournaments & Honest Forecasting Scope

### Module 1 — Early-Stage Landed-Cost & USITC Tariff Engine (`src/costing_engine.py`)
- **CV Winners:** `StackingEnsemble (Ridge + MLP Neural Net + RandomForest + Regularized GBDT)` for Material (`CV MAE $0.377`) & CMT Labor (`CV MAE $0.430`), plus `Regularized GBDT` for Trim/Hardware (`CV MAE $0.106`).
- **Diagnostics:** Train FOB MAE **`$0.54`** vs. Val FOB MAE **`$0.69`** (`Val R² = 0.994`). Holdout Landed MAE **`$2.93`** vs. **`$5.63`** manual baseline (`-47.9%`), MAPE **`13.05%`**, CQR `[P10, P90]` coverage **`72.5%`**, Missing-spec **`5/5`**, OOD **`5/5`**.
- **Economic & Inflation Factors:** Uses real **BLS Textile PPI inflation (`1.346×` vs. 2019)**, **BLS OEWS May 2025 U.S. sewing wage (`$18.08/hr`)**, UCI #597 SMV/efficiency telemetry, and statutory **USITC HTS Chapters 61 & 62** duties.

### 100% Real-Data UCI #597 Factory Efficiency ML (`src/factory_efficiency_model.py`)
- `1,197` real production runs (`957` train / `240` future holdout, 0% synthetic). Winner: **`VotingEnsemble (ExtraTrees + GBDT + HistGBDT)`** (`CV MAE = 0.0975`, Holdout MAE **`0.0868`**, `-25.9%` vs. mean `0.1172`, `-2.3%` vs. target `0.0888`, `R² = 0.357`).

### Module 2 — Store-Size Forecaster & Concave HiGHS LP (`src/allocation_engine.py`)
- **Weekly vs. Granular Accuracy (Important Distinction):**
  - **Weekly network aggregate WAPE (plotted on the SVG chart):** **`2.90%`** (Northeast Apparel: `9,037` forecast vs. `9,088` actual over Weeks 49–56) and **`2.97%`** (Sunbelt Athleisure: `9,702` vs. `9,880`).
  - **Granular `store × size × week` WAPE (48 cells/week):** **`17.22%`** (Northeast) and **`16.12%`** (Sunbelt), averaging **`16.67%`** — higher because fringe cells sell only `3–6` units/week where Poisson variance alone is `±1–2` units (`20–40%`), though random cell errors cancel out at the network total.
- **20-Disruption LP Benchmark:** `-4.93 pp` stockouts (`37.31% → 32.38%`), `-93.8%` excess inventory (`37.9 → 2.4` units), **`+9.08%`** net margin lift.
- **Explicit Macro-Covariate Limitation:** The 56-week POS generator is calibrated to **2022–2025 U.S. Census MRTS `NAICS 448` monthly seasonality** (with all **94 months `2019-01`–`2026-10`** directly inspectable on the Census macro chart), and does **not** currently include CPI inflation, consumer sentiment, interest rates, or weather shocks as model features. Fitting macro covariates requires 2–3+ years of internal retailer POS history to avoid overfitting.

---

## 6. 4-Pillar Live HTTP Evaluation Suite & CI/CD Gate

`scripts/run_v2_evals.py` executes **20 broad, non-overfitted scenarios** directly against the live Zero-Trust `/api/v1` HTTP server (`eval-8c8c92579d3a`, persisted in SQLite `eval_runs`/`eval_case_results` and `docs/agent_eval_results.json`):

- **Unguarded `gemini-3.5-flash-lite`:** **`2/20` (`10.0%`)** pass rate (`8` cases emitted unverified `$` figures).
- **Governed Workbench (`/api/v1` + A2UI v1.0 + Data Vault 2.0):** **`20/20` (`100.0%`, `+90.0 pp` lift)** — `6/6` Domestic Mfg & Reshoring, `5/5` Retail Resilience & Allocation, `5/5` NIST AI 600-1 Reliability, `4/4` Zero-Trust & Wire Hygiene (`9/9` HTTP 401/403 pentest blocks, `11` validated A2UI surfaces, `0` wire key/jargon leaks, `0` SSE retries).
- **Historical Offline Local Benchmark (`qwen2.5:3b` via Ollama, 2026-12-28):** `4/20` (`20.0%`) → **`20/20` (`100.0%`)**, `17/17` autonomous tool-routing accuracy.
- **Automated Pytest CI Gate:** **`79/79` passing** (`pytest -q`).

---

## 7. Adapting to Real Organizational Data

- **Costing (`src/costing_engine.py`, `scripts/train_models.py`):** Replace synthetic training catalog with internal PLM BOMs matching `GarmentSpecInput`, retrain, and update `USITC_HTS_RATES`.
- **Allocation (`src/allocation_engine.py`):** Provide 2–3+ years of weekly store-SKU-size POS sales + `days_in_stock` telemetry (optionally enriched with CPI/weather covariates) to `decensor_stockout_history()`.
- **Auth & Deployment (`src/auth.py`, `src/adk_agent.py`):** Replace demo token issuance with enterprise OIDC/OAuth 2.0 JWKS validation, set `DEMO_AUTH_MODE=false`, configure `BACKUP_PROVIDER_*` or local Ollama for zero-egress failover, and enforce `pytest -q` + `scripts/run_v2_evals.py` in CI.
