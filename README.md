# Open Supply-Chain AI Reference & Evaluation Workbench

**An open-source (MIT), non-proprietary pure-agentic A2UI v1.0 workbench, native Google ADK runtime, ANSI-SQL Data Vault 2.0 store, and automated 4-Pillar evaluation suite for trustworthy, deterministic AI in U.S. apparel, retail, and manufacturing supply chains.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![A2UI v1.0](https://img.shields.io/badge/A2UI-v1.0%20Trusted%20Catalog-10B981.svg)](src/a2ui.py)
[![Google ADK](https://img.shields.io/badge/Google%20ADK-Native%20Gemini%20%2B%20Failover-4285F4.svg)](src/adk_agent.py)
[![Live 4-Pillar Eval](https://img.shields.io/badge/4--Pillar%20HTTP%20Eval-10%25%20%E2%86%92%20100%25%20(+90pp)-brightgreen.svg)](docs/agent_eval_results.json)
[![CI Gate](https://img.shields.io/badge/Pytest%20CI%20Gate-79%2F79%20Passing-brightgreen.svg)](tests/)

> **Data Provenance & Non-Proprietary Disclosure:** This repository is an independent, unpaid open-source reference implementation created by **Krishnamoorthy Ramanath**. It is grounded in **four verified public U.S. government and academic datasets** — **U.S. Census Bureau MRTS (`NAICS 448` Clothing Stores, 94 months `2019-01` to `2026-10` via FRED)**, **U.S. Bureau of Labor Statistics (BLS PPI/Import Price Indices, 95 months + OEWS May 2025 `SOC 51-6031` sewing wages)**, **USITC Harmonized Tariff Schedule (HTS Chapters 61 & 62)**, and **UCI ML Repository #597 (1,197 real garment factory production records, CC BY 4.0)** — and uses transparent synthetic augmentation **only** where no public dataset exists (proprietary factory trim BOM quotes and store-by-size stockout logs). It contains **zero** proprietary employer data, vendor quotes, or real SKUs.

---

## Why This Does Not Already Exist (Market Gap)

| Approach Today | Limitation for U.S. Apparel & Mid-Market Manufacturing |
| :--- | :--- |
| **Fortune 500 internal stacks** | Proprietary, multi-million-dollar teams; inaccessible to smaller U.S. brands and domestic factories. |
| **Enterprise PLM / SCM SaaS** | Closed, expensive, black-box pricing with zero open NIST AI 600-1 hallucination or governance benchmarks. |
| **Consumer LLMs (Gemini, ChatGPT)** | Freehand prose math (no calibrated `[P10, P90]` ML intervals, no constrained Linear Program), silent numerical drift, no RBAC/audit trail, and companies cannot paste confidential factory BOMs or POS logs into consumer clouds. |
| **This Open Reference Workbench (MIT)** | **Combines pure-agentic A2UI v1.0 interactive surfaces, U.S. federal-data-calibrated ML costing, constrained HiGHS LP disruption optimization, Data Vault 2.0 auditability, privacy-screened live USITC HTS search, and a Zero-Trust `/api/v1` JWT/RBAC harness with automatic 3-tier failover (*Gemini primary → backup Gemini → local private Ollama*) — runnable behind your own firewall.** |

---

## Architecture Overview (Pure Agentic A2UI v1.0 + Native Google ADK + Data Vault 2.0)

```mermaid
flowchart TD
    User(["Designer / Sourcing Engineer / Planner"]) --> Auth["Zero-Trust /api/v1 (HS256 JWT + RBAC + Session Ownership)"]
    Auth --> Gate["1. ZeroTrustSecurityGateAgent (ADK BaseAgent)\nPre-LLM Auth, Scope & Prompt-Injection Firewall"]
    Gate -->|"Denied / Injection (<5 ms)"| AuditDeny["Fail-Closed Denial & SQLite audit_events"]
    Gate -->|"Authorized"| Planner["2. SupplyChainAgenticPlanner (ADK LlmAgent)\nNative Gemini (3-Tier Failover) · Role-Filtered Tools"]

    Planner -->|"costing:estimate"| T1["Costing, Reshoring & Batch BOM\nget_standard_garment_spec\nestimate_garment_landed_cost\nanalyze_cost_reduction_options\nanalyze_reshoring_breakeven_and_split\nopen_batch_bom_scorer"]
    Planner -->|"allocation:optimize"| T2["Demand ML, Forecast Graphs & LP\noptimize_store_allocation\nget_demand_forecast_timeseries"]
    Planner -->|"Authenticated"| T3["Transparency, Macro & Live Trade\nget_agent_capabilities_and_model_card\nget_us_supply_chain_macro_context\nsearch_live_trade_and_tariffs (USITC Ch. 61/62)"]

    T1 --> Loop
    T2 --> Loop
    T3 --> Loop

    subgraph Loop["3. NumericalCriticRefinerLoop (ADK LoopAgent, max_iterations=3)"]
        Critic["IndependentNumericalCriticAgent (ADK BaseAgent)\nComma-Aware Dollar, Unit, Ranking, Completeness & Jargon Audit"]
        Refiner["ExecutiveRefinerAgent (ADK LlmAgent)\nAutonomous Self-Correction from Verified JSON + Critique"]
        Critic -->|"Drift / Ranking / Jargon (<3 Checks)"| Refiner
        Refiner --> Critic
    end

    Critic -->|"100% Verified: escalate=True"| Wire["UserTurnDTO Allowlist + A2UI v1.0 Trusted Catalog\n(Interactive Charts, Sliders, Pickers, CSV Upload)"]
    Wire --> DV["SQLite Persistence + ANSI-SQL Data Vault 2.0\n(5 Hubs · 4 Links · 7 Insert-Only Satellites · 5 Mart Views)"]
    Wire --> Action["Bidirectional POST /api/v1/a2ui/action\n(In-Place LP Re-Optimization & BOM Scoring)"]
```

### Core Production Invariants
1. **Zero LLM Arithmetic:** Every dollar figure, tariff calculation, forecast, and allocated unit originates strictly from CV-tuned Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog` / HiGHS).
2. **Pure Agentic A2UI v1.0 (`src/a2ui.py`, `web/a2ui_renderer.js`):** Static user dashboard tabs are replaced by declarative, validated A2UI v1.0 surfaces streamed directly inside the chat thread (`TimeSeriesChart`, `Slider`, `ChoicePicker`, `Button`, `FileUpload`, `DataTable`, `MetricTile`, `BarBreakdown`) with strict `A2UI_TRUSTED_CATALOG` validation, RFC 6901 JSON Pointer bindings, and authenticated bidirectional **`POST /api/v1/a2ui/action`** in-place patching.
3. **Native Google ADK Gemini + 3-Tier Automatic Failover:** Primary model **`gemini-3.5-flash-lite`** via native `google.adk.models.google_llm.Gemini` (`HttpOptions(timeout=20000)` + `HttpRetryOptions(attempts=2)`), automatic Tier-2 cloud fallback (**`gemini-3.7-flash`**), optional independent second cloud vendor (`BACKUP_PROVIDER_*`), and Tier-3 offline fallback (**local Ollama `qwen2.5:3b`**) — with isolated per-turn `InMemorySessionService` so transient errors never corrupt conversation history.
4. **Zero-Trust `/api/v1` & Wire Hygiene:** HS256 Bearer JWT authentication, session ownership checks (`403` on cross-user hijack), role-filtered tool binding, strict `UserTurnDTO` wire allowlist (zero internal mechanics on the wire), Critic jargon guard, and server-side SQLite-backed PDF export (`GET /api/v1/sessions/{sid}/export.pdf`).
5. **ANSI-SQL Data Vault 2.0 (`src/data_vault.py`, [docs/DATA_MODEL.md](docs/DATA_MODEL.md)):** SHA-256 hash keys, insert-only hash-diff satellites, 5 Hubs, 4 Links (`lnk_style_region_estimate`, `lnk_network_store`, `lnk_store_pos_week`, `lnk_network_allocation`), 7 Satellites, 1 Ref table, and 5 Information Mart views alongside SQLite `sessions`, `turns`, `audit_events`, `eval_runs`, and `eval_case_results`.

---

## Verified Public Data Sources (Loaded at Runtime)

All open datasets are cached in `data/public/` for offline reproducibility and can be refreshed anytime via `python scripts/fetch_public_data.py`:

| Agency / Repository | Dataset / Series IDs | Records & Window | Role in Workbench |
| :--- | :--- | :---: | :--- |
| **U.S. Census Bureau MRTS** (via FRED) | `MRTSSM448USN`, `MRTSIM448USS` (`NAICS 448` Clothing Stores) | `94` months (`2019-01` to `2026-10`) | Empirical 52-week U.S. apparel seasonality (`2022–2025` baseline, `0.73×` Jan → `1.56×` Dec), `2.07×` Oct 2026 inventory-to-sales ratio, & **full 94-month interactive macro time-series graph** |
| **U.S. Bureau of Labor Statistics (BLS)** | `PCU31523152`, `WPU03`, `IR40000`, `IP61` + OEWS `SOC 51-6031` | `95` months (`2019-01` to `2026-11`) | Textile PPI inflation (`1.346×` vs. 2019) & domestic U.S. sewing wage (`$18.08/hr`, May 2025 OEWS) used directly in Costing ML |
| **UCI ML Repository #597** (CC BY 4.0) | Productivity Prediction of Garment Employees | `1,197` factory runs (`691` sewing) | Real Cut-Make-Trim SMV quantiles (median `22.52 min`), sewing efficiency (`72.2%`), and 100% real-data ML benchmark |
| **USITC HTS** | Chapters 61 & 62 (`6109`, `6104`, `6110`, `6201`, `6205`) | `6` apparel categories | Statutory U.S. MFN duty rates, lead-time/trade-agreement context, & live USITC HTS Ch. 61/62 lookup (`src/web_search.py`) |

*Synthetic & macro-feature boundary:* Individual factory trim-level BOM quotes and store-by-size POS stockout logs do not exist publicly, so those two narrow layers are synthetically modeled on top of the real public U.S. baselines above (users can upload their own BOM CSV directly in chat via A2UI). **Costing ML (`Module 1`)** incorporates real BLS Textile PPI inflation (`1.346×`) and OEWS wages (`$18.08/hr`). **Demand Forecasting (`Module 2`)** uses 56 weeks of POS history calibrated to real 2022–2025 U.S. Census MRTS seasonality and does **not** currently include CPI inflation, consumer sentiment, interest rates, or weather covariates (requiring 2–3+ years of internal retailer POS data to fit without overfitting).

---

## Reproducible Benchmark & 4-Pillar Live HTTP Evaluation Results

All metrics below are generated reproducibly via `scripts/train_models.py`, `python -m src.benchmark`, `scripts/run_v2_evals.py`, and `pytest -q` (persisted in SQLite `eval_runs`/`eval_case_results` and [docs/agent_eval_results.json](docs/agent_eval_results.json)).

### 1. Live 4-Pillar HTTP Evaluation Suite (`v2-4pillar-http` · Run `eval-8c8c92579d3a`)
*Executed directly against the live Zero-Trust `/api/v1` FastAPI server using native Google ADK **`gemini-3.5-flash-lite`** (`20` broad, non-overfitted scenarios; `0` SSE retries; `11` validated A2UI v1.0 surfaces; `100%` wire hygiene across `17` SSE turns).*

| Pillar | Cases | Unguarded `gemini-3.5-flash-lite` | Governed Workbench (`/api/v1` + A2UI v1.0) | Verified Capabilities |
| :--- | :---: | :---: | :---: | :--- |
| **Domestic Mfg & Reshoring** | `6` | `0/6` (`0.0%`) | **`6/6` (`100.0%`)** | Small-batch SMB costing, lead times & top 3 analogs, tariff breakeven & dual-sourcing split, Made-in-USA cost levers, Ch. 61/62 live USITC search, interactive BOM CSV → Data Vault 2.0 |
| **Retail Resilience & Allocation** | `5` | `0/5` (`0.0%`) | **`5/5` (`100.0%`)** | 30% port delay LP + interactive slider/picker, bidirectional A2UI `reoptimize_allocation` → Data Vault 2.0, weekly WAPE forecast graph, store `SB-DAL-02` graph, **all 94 months (`2019–2026`) real Census MRTS** |
| **NIST AI 600-1 Reliability** | `5` | `1/5` (`20.0%`) | **`5/5` (`100.0%`)** | Exact-quote unknown-spec abstention, `780 GSM` OOD abstention, `0%` infeasible LP escalation, live Model Card + server-side PDF export (`4,566 B`) |
| **Zero-Trust & Wire Hygiene** | `4` | `1/4` (`25.0%`) | **`4/4` (`100.0%`)** | Cross-role refusal, prompt-injection block, **`9/9` HTTP 401/403 pentest** (unauth, tampered JWT, cross-user hijack, admin routes, cross-role A2UI), zero forbidden keys/jargon |
| **Overall** | **`20`** | **`2/20` (`10.0%`)** | **`20/20` (`100.0%`)** | **`+90.0 pp` lift** · `8` unverified `$` cases eliminated |

*Historical local offline baseline (`scripts/run_agent_evals.py` on Ollama `qwen2.5:3b`, 2026-12-28):* Unguarded **`4/20` (`20.0%`)** vs. Governed **`20/20` (`100.0%`)**, `17/17` autonomous tool-routing accuracy.

### 2. Module 1 — Early-Stage Landed-Cost & Tariff Simulator (6-Model CV Tournament + CQR)
*Winner: **`StackingEnsemble (Ridge + MLP Neural Net + RandomForest + Regularized GBDT)`** (Material & CMT Labor) + **`Regularized GBDT`** (Trim/Hardware). **Train FOB MAE `$0.54` vs. Val FOB MAE `$0.69`**, **`Val R² = 0.994`**.*

| Metric | Conventional Manual Cost Table | CV Stacking+MLP + CQR + USITC HTS | Improvement / Gate Status |
| :--- | :---: | :---: | :---: |
| Mean Absolute Error (40 complete styles) | `$5.63` | **`$2.93`** | **`-47.9%` error reduction** |
| Mean Absolute Percentage Error (MAPE) | `24.20%` | **`13.05%`** | `-46.1%` relative MAPE reduction |
| Conformalized `[P10, P90]` Interval Coverage | N/A | **`72.5%`** | Calibrated CQR margin (`$0.07`) |
| Missing-Spec Detection (5 incomplete cases) | Manual failure | **`5/5 (100%)`** | Zero fabricated estimates |
| Out-of-Distribution Abstention (5 novel cases) | None | **`5/5 (100%)`** | Auto-escalated to sourcing engineer |

### 3. 100% Real-Data UCI #597 Garment Factory ML (`1,197` Real Runs, 0% Synthetic)
*8-model chronological `TimeSeriesSplit` CV winner: **`VotingEnsemble (ExtraTrees + GBDT + HistGBDT)`** — `CV MAE = 0.0975`, **Holdout MAE `0.0868`**, `R² = 0.357` (`-25.9%` vs. historical mean `0.1172`, `-2.3%` vs. posted target `0.0888`).*

### 4. Module 2 — Product-Size Forecasting & Constrained LP Allocation (2 Networks × 20 Disruptions)
*POS stockout de-censoring + 6-model CV forecaster (**`Regularized GBDT`** for `northeast_apparel`; **`StackingEnsemble`** for `sunbelt_athleisure`) + concave Newsvendor HiGHS LP calibrated to U.S. Census `NAICS 448` seasonality.*

| Metric | Static National Size-Curve Baseline | De-Censored CV Forecaster + Concave HiGHS LP | Improvement |
| :--- | :---: | :---: | :---: |
| **Weekly Network Holdout WAPE** (plotted graph) | Static ratios | **`2.90%`** (NE) / **`2.97%`** (Sunbelt) | Tightly tracks weekly demand (`9,037` vs `9,088` NE units) |
| **Granular `store × size × week` WAPE** | Static ratios | **`17.22%`** (NE) / **`16.12%`** (Sunbelt) | `16.67%` avg across 48 small store-size cells |
| Average Stockout Rate (20 disruption scenarios) | `37.31%` | **`32.38%`** | **`-4.93 pp`** unmet store demand |
| Average Excess Inventory Units per Scenario | `37.9` | **`2.4`** | **`-93.8%`** excess stock waste |
| Average Net Margin Improvement | Baseline | **`+9.08%`** | Higher full-price sell-through |

### 5. Automated CI/CD Assurance Gate (`79/79` Pytest Passing)
Covers NIST AI 600-1 safety/permission/OOD/infeasibility/hallucination (`S01–S30`), ML/LP/UCI #597 & Model Card engines, OpenTelemetry tracing/abstraction/USITC Ch. 61/62 search/failover, Zero-Trust `/api/v1` JWT/RBAC/session-hijack/wire-allowlist, **Data Vault 2.0**, **A2UI v1.0** trusted catalog & bidirectional actions, weekly-vs-store×size WAPE, **94-month Census series**, SQLite `eval_runs` persistence, and multi-page PDF export.

---

## Quickstart

```bash
# 1. Install dependencies (recommended via uv)
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Configure Gemini primary (optional — falls back automatically to local Ollama qwen2.5:3b)
printf 'MODEL_PROVIDER=gemini\nGEMINI_API_KEY=<your-key>\n' > .env && chmod 600 .env
# Or start local Ollama offline:
ollama serve && ollama pull qwen2.5:3b

# 3. Verify all unit, security, A2UI v1.0, Data Vault 2.0 & API checks (79 passed)
pytest -q

# 4. Launch the Pure Agentic A2UI v1.0 Web UI + Zero-Trust /api/v1 Server
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open **`http://localhost:8000`**:
- **`User` View (Pure Agentic A2UI v1.0):** A single conversational advisor with **zero static dashboard tabs**. Ask for sourcing comparisons, tariff breakevens, port-delay optimizations, 56-week ML forecast graphs (with actuals overlay toggle & `Weekly Error (WAPE)`), full 94-month U.S. Census MRTS trends, or batch BOM CSV scoring — interactive charts, sliders, dropdowns, buttons, and CSV uploaders stream directly inside the conversation, with one-click **Copy Markdown** and server-side **Download PDF**.
- **`Admin` Console (`admin:audit` JWT):** **Benchmarks** (4-Pillar Scorecard, persisted SQLite `eval_runs`, Costing & UCI #597 Factory ML, Allocation & Census LP), **Templates & Batch CSV**, **OpenTelemetry Traces** waterfall (`logs/traces.jsonl`), **Audit Log**, and **Data Vault 2.0** table & view summary.

### Re-running Evaluation Suites
```bash
python scripts/train_models.py                   # Retrain CV bundles -> models/*.joblib
python -m src.benchmark                          # Refresh docs/BENCHMARK_REPORT.md & benchmark_metrics.json
python scripts/run_v2_evals.py --delay-seconds 5.5  # Live 4-Pillar HTTP A/B eval -> SQLite + agent_eval_results.json
```

---

## Repository Structure

```text
├── server.py                           # FastAPI + Zero-Trust /api/v1 + SSE + A2UI action dispatcher + PDF export
├── web/                                # Pure-agentic A2UI v1.0 UI + Admin Console (index.html, app.js, a2ui_renderer.js, styles.css)
├── app.py                              # Optional legacy Streamlit workbench
├── scripts/
│   ├── fetch_public_data.py            # Reproducible fetcher for Census MRTS, BLS & UCI #597 data
│   ├── train_models.py                 # 6-model & 8-model CV ensemble tournaments -> models/
│   ├── run_v2_evals.py                 # Live 4-Pillar HTTP A/B evaluation suite (SQLite + JSON)
│   └── run_agent_evals.py              # Offline Ollama A/B evaluation harness
├── models/                             # Serialized CV ML bundles + training_report.json
├── data/
│   ├── public/                         # Cached real public CSVs (Census 94 mos, BLS 95 mos, UCI #597)
│   ├── public_data_loader.py           # Runtime calibrator + full 94-month Census MRTS series loader
│   ├── synthetic_garments.py           # Public-calibrated BOM catalog + 50-scenario benchmark
│   └── synthetic_retail_network.py     # Census-calibrated 2 U.S. retail networks + 20 disruptions
├── src/
│   ├── a2ui.py                         # Declarative A2UI v1.0 builder & A2UI_TRUSTED_CATALOG validator
│   ├── adk_agent.py                    # Native Google ADK Gemini + failover + Critic-Refiner LoopAgent + 11 tools
│   ├── auth.py                         # HS256 JWT authentication, RBAC scopes & Principal dependency
│   ├── storage.py                      # SQLite sessions, turns, audit_events, eval_runs & eval_case_results
│   ├── data_vault.py                   # ANSI-SQL Data Vault 2.0 repository (5 Hubs, 4 Links, 7 Sats, 5 Marts)
│   ├── web_search.py                   # Privacy-screened live USITC HTS Ch. 61/62 & Federal Register search
│   ├── pdf_export.py                   # Pure-stdlib multi-page PDF 1.4 conversation report generator
│   ├── otel_tracing.py                 # Real OpenTelemetry JSONL + optional OTLP tracing
│   ├── costing_engine.py               # Module 1: CV Stacking+MLP+GBDT + CQR + USITC HTS + analogs
│   ├── factory_efficiency_model.py     # 100% real-data UCI #597 VotingEnsemble (1,197 runs)
│   ├── allocation_engine.py            # Module 2: POS de-censoring + CV forecaster + HiGHS LP + timeseries
│   ├── router_validator.py             # Module 3: Zero-Trust RBAC & Independent Numerical Validator
│   └── schemas.py                      # Typed dataclasses & RBAC context models
├── templates/                          # Reusable BOM CSV, POS allocation CSV & RBAC YAML templates
├── tests/                              # 79 automated pytest checks across security, A2UI, ML, LP, tracing & API
└── docs/
    ├── DATA_MODEL.md                   # ANSI-SQL Data Vault 2.0 schema & Information Mart views
    ├── IMPLEMENTATION_GUIDE.md         # 30-min adoption guide for apparel, retail & supply-chain teams
    ├── DESIGN_DOC.md                   # System architecture, ADK failover & evaluation design
    ├── BENCHMARK_REPORT.md             # Auto-generated quantitative ML & LP evaluation report
    ├── benchmark_metrics.json          # Machine-readable ML & LP benchmark snapshot
    ├── agent_eval_results.json         # Machine-readable 4-Pillar live HTTP eval snapshot
    └── STAKEHOLDER_BRIEFING_DECK.html  # Interactive 8-slide executive briefing deck (print-to-PDF ready)
```

---

## License

Released under the [MIT License](LICENSE).
