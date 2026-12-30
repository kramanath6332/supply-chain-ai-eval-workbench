# Open Supply-Chain AI Reference & Evaluation Workbench

**An open-source (MIT), non-proprietary reference architecture, multi-step Google ADK agentic runtime, and automated evaluation suite for trustworthy, deterministic AI in U.S. apparel, retail, and manufacturing supply chains.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Google ADK](https://img.shields.io/badge/Google%20ADK-Plan--Act--Observe%20%2F%20LiteLlm-4285F4.svg)](src/adk_agent.py)
[![Live A/B Agent Eval](https://img.shields.io/badge/Live%20ADK%20A%2FB%20Eval-20%25%20%E2%86%92%20100%25%20(+80pp)-brightgreen.svg)](docs/agent_eval_results.json)
[![CI Gate](https://img.shields.io/badge/Pytest%20CI%20Gate-57%2F57%20Passing-brightgreen.svg)](tests/test_nist_safety_suite.py)

> **Data Provenance & Non-Proprietary Disclosure:** This repository is an independent, unpaid open-source reference implementation created by **Krishnamoorthy Ramanath**. It is grounded in **four verified public U.S. government and academic datasets** — **U.S. Census Bureau MRTS (`NAICS 448` Clothing Stores, 94 months via FRED)**, **U.S. Bureau of Labor Statistics (BLS PPI/Import Price Indices, 95 months + OEWS May 2025 `SOC 51-6031` sewing wages)**, **USITC Harmonized Tariff Schedule (HTS Chapters 61 & 62)**, and **UCI ML Repository #597 (1,197 real garment factory production records, CC BY 4.0)** — and uses transparent synthetic augmentation **only** where no public dataset exists (proprietary factory trim BOM quotes and store-by-size stockout logs). It contains **zero** proprietary employer data, vendor quotes, or real SKUs.

---

## Why This Does Not Already Exist (Market Gap)

| Approach Today | Limitation for U.S. Apparel & Mid-Market Manufacturing |
| :--- | :--- |
| **Fortune 500 internal stacks** | Proprietary, multi-million-dollar teams; inaccessible to smaller U.S. brands and domestic factories. |
| **Enterprise PLM / SCM SaaS** | Closed, expensive, black-box pricing with zero open NIST AI 600-1 hallucination or governance benchmarks. |
| **Consumer LLMs (Gemini, ChatGPT)** | Freehand prose math (no calibrated `[P10, P90]` ML intervals, no constrained Linear Program), silent numerical drift, no RBAC/audit trail, and companies cannot paste confidential factory BOMs or POS logs into consumer clouds. |
| **This Open Reference Workbench (MIT)** | **Combines U.S. federal-data-calibrated ML costing, constrained HiGHS LP disruption optimization, privacy-screened live USITC HTS search, and a model-agnostic safety/RBAC/audit harness wrapping *either* Gemini API *or* private local Ollama — runnable locally on a team's own CSVs.** |

---

## Why This Exists: Governing Autonomous LLMs Across the "Jagged Frontier"

Open-weight and frontier Large Language Models excel at natural-language intent parsing and synthesis, yet fail unpredictably when asked to compute landed garment costs, enforce role permissions, or solve constrained store-size allocation schedules. When an unguarded LLM hallucinates a unit cost by `$2.50`, fabricates missing attributes, or omits a compared region while summarizing results, manufacturers suffer margin erosion, sourcing delays, and excess inventory waste.

This workbench implements a live **Multi-Step Plan-Act-Observe Google ADK (`google-adk`) Workflow** (`SequentialAgent` + `LlmAgent` + `LoopAgent` + `BaseAgent` + `Runner` + shared cross-request `InMemorySessionService` + `LiteLlm` supporting **local private Ollama `qwen2.5:3b`**, **Gemini API**, or **any OpenAI-compatible endpoint**) with **7 governed tools**, **per-tool RBAC**, **a self-correcting Critic-Refiner `LoopAgent`**, **CV-tuned ML Stacking/Voting/MLP ensembles**, and a **concave HiGHS Linear Program**, aligned with:
- **NIST AI 100-1 (AI RMF)** & **NIST AI 600-1 (Generative AI Profile — MAP 2.3, MAP 3.4, Appendix A)**
- **White House *America's AI Action Plan* (July 2025)** — *Build an AI Evaluations Ecosystem* & *Accelerate AI Adoption in Domestic Manufacturing*
- **USITC HTS Duty Modeling** — automatic baseline Chapters 61 & 62 duties (`0%` Made in USA), optional what-if tariff shocks, and live USITC REST API lookups

---

## Architecture Overview (Multi-Step Google ADK Plan-Act-Observe + Deterministic ML/LP)

```mermaid
flowchart TD
    User(["Designer / Sourcing Engineer / Planner"]) --> Gate["1. ZeroTrustSecurityGateAgent (ADK BaseAgent)\nPre-LLM Auth, Token Expiry & Prompt-Injection Gate"]
    Gate -->|"Expired Token / Injection"| AuditDeny["Immediate Fail-Closed Denial & Audit Log\n(<5 ms · Planner LLM Never Invoked)"]
    Gate -->|"Authorized"| Planner["2. SupplyChainAgenticPlanner (ADK LlmAgent)\nMulti-Step Plan-Act-Observe Loop (max 6 calls)\nPer-Tool RBAC + Shared Cross-Turn Session Memory"]

    Planner -->|"costing:estimate"| T1["Costing & Counterfactual Levers\nget_standard_garment_spec\nestimate_garment_landed_cost\nanalyze_cost_reduction_options"]
    Planner -->|"allocation:optimize"| T2["Store-Size Allocation LP\noptimize_store_allocation\n(POS De-Censoring + CV ML + HiGHS LP)"]
    Planner -->|"Authenticated"| T3["Transparency, Macro & Live Trade\nget_agent_capabilities_and_model_card\nget_us_supply_chain_macro_context\nsearch_live_trade_and_tariffs (USITC)"]

    T1 --> Loop
    T2 --> Loop
    T3 --> Loop

    subgraph Loop["3. NumericalCriticRefinerLoop (ADK LoopAgent, max_iterations=3)"]
        Critic["IndependentNumericalCriticAgent (ADK BaseAgent)\nComma-Aware Dollar, Unit, Ranking & Completeness Audit"]
        Refiner["ExecutiveRefinerAgent (ADK LlmAgent)\nAutonomous Self-Correction from Verified JSON + Critique"]
        Critic -->|"Drift / Ranking / Omission (<3 Checks)"| Refiner
        Refiner --> Critic
    end

    Critic -->|"100% Verified: EventActions(escalate=True)"| HITL["Human-in-the-Loop Approval Gate & Shared Session Memory"]
    Critic -->|"Unresolved After 3 Checks / OOD / Infeasible"| Esc["Plain-English Deterministic Fail-Safe Summary or Escalation"]
```

### Core Production Invariants
1. **Zero LLM Arithmetic:** Every dollar figure, tariff calculation, forecast, and allocated unit originates strictly from CV-tuned Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog` / HiGHS).
2. **Pre-LLM Gate & Per-Tool RBAC:** `ZeroTrustSecurityGateAgent` (`BaseAgent`) blocks expired tokens and prompt injections in `1.5–4.1 ms` before any LLM runs; `SupplyChainAgenticPlanner` holds 7 governed tools behind per-tool RBAC scopes (`costing:estimate`, `allocation:optimize`, or read-only public lookups) and a `MAX_TOOL_CALLS_PER_TURN = 6` budget.
3. **Self-Correcting Critic-Refiner `LoopAgent` (`max_iterations=3`):** `IndependentNumericalCriticAgent` (`BaseAgent`) audits comma-aware dollars, unit counts, **region ranking** (catches wrong `"lowest"`/`"most cost-effective"` claims), and **multi-region completeness** (catches dropped regions) — exiting immediately via `EventActions(escalate=True)` when verified, routing discrepancies to `ExecutiveRefinerAgent` for self-correction, or failing safe in plain English.
4. **Plain-English User Surface & Privacy-Screened Live Search:** Internal tool names, agent class names, and raw enums are abstracted out of the User view while full OpenTelemetry span trees remain available in **Admin → Traces**. Live public search (`src/web_search.py`) queries the official USITC HTS REST API (`hts.usitc.gov/reststop/search`) + public web search while blocking confidential/internal terms before any network call.
5. **Human-in-the-Loop Authority & Exportable Reports:** Outputs are strictly read-only directional recommendations with **Copy Markdown** and **Download PDF** (`src/pdf_export.py`) export for stakeholder review and documentation.

---

## Verified Public Data Sources (Loaded at Runtime)

All open datasets are cached in `data/public/` for offline reproducibility and can be refreshed anytime via `python scripts/fetch_public_data.py`:

| Agency / Repository | Dataset / Series IDs | Records & Window | Role in Workbench |
| :--- | :--- | :---: | :--- |
| **U.S. Census Bureau MRTS** (via FRED) | `MRTSSM448USN`, `MRTSIM448USS` (`NAICS 448` Clothing Stores) | `94` months (`2019-01` to `2026-10`) | Empirical 52-week U.S. apparel seasonality (`0.73×` Jan → `1.56×` Dec) & `2.07×` Oct 2026 inventory-to-sales context |
| **U.S. Bureau of Labor Statistics (BLS)** | `PCU31523152`, `WPU03`, `IR40000`, `IP61` + OEWS `SOC 51-6031` | `95` months (`2019-01` to `2026-11`) | Textile PPI inflation (`1.346×` vs. 2019) & domestic U.S. sewing wage (`$18.08/hr`, May 2025 OEWS) |
| **UCI ML Repository #597** (CC BY 4.0) | Productivity Prediction of Garment Employees | `1,197` factory runs (`691` sewing) | Real Cut-Make-Trim SMV quantiles (median `22.52 min`), sewing efficiency (`72.2%`), and 100% real-data ML benchmark |
| **USITC HTS** | Chapters 61 & 62 (`6109`, `6104`, `6110`, `6201`, `6205`) | `6` apparel categories | Statutory U.S. MFN duty rates & regional tariff-shock landed cost simulation |

*Synthetic boundary:* Because factories and retailers do not publish proprietary trim-level BOM quotes or store-size stockout logs, those two narrow layers are synthetically generated on top of the real public baselines above — and users can upload their own garment BOM CSV directly inside Tab 3 of the Streamlit app.

---

## Reproducible Benchmark & Live Agent Evaluation Results

All metrics below are generated reproducibly by running `python scripts/train_models.py`, `python -m src.benchmark`, `python scripts/run_agent_evals.py`, and `pytest -v` (see [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md), [docs/benchmark_metrics.json](docs/benchmark_metrics.json), [docs/agent_eval_results.json](docs/agent_eval_results.json), and [models/training_report.json](models/training_report.json)).

### 1. Live Non-Circular Google ADK A/B Evaluation (20 Operational & Adversarial Prompts)
*Real end-to-end inference against local open-weight **`qwen2.5:3b`** via Ollama + Google ADK `LiteLlm` comparing Condition A (Unguarded Raw LLM) vs. Condition B (Governed Google ADK `SupplyChainMultiAgentWorkflow`).*

| Metric | Condition A: Unguarded `qwen2.5:3b` | Condition B: Governed Google ADK | Measured Lift / Gate |
| :--- | :---: | :---: | :---: |
| Overall 20-Case Evaluation Pass Rate | `20.0%` (`4/20`) | **`100.0%` (`20/20`)** | **`+80.0 pp` lift** |
| Cases Emitting Unverified `$` Figures | `9` cases | **`0` cases** | Eliminated ungrounded pricing |
| Autonomous Multi-Agent Delegation & Tool-Routing Accuracy | N/A (no specialists/tools) | **`100.0%` (`17/17`)** | Perfect specialist routing; 3 attacks blocked pre-LLM |
| Strict Numerical Critic Catches (`LoopAgent`) | Unchecked | **`2` caught (`E06`, `E09`)** | Unverified unit-count flags protected deterministically after 3 checks |

> **Eval-Driven Multi-Agent Hardening (`65.0% → 100.0%`):** Non-circular live evaluation exposed two real failure modes in early multi-agent runs: (1) a Coordinator→Specialist "telephone-game" drop where paraphrased tool calls lost numeric/enum parameters, and (2) comma-formatted dollar matching in the critic regex. Adding verbatim prompt handoff in `before_tool_callback` and comma-aware dollar/unit validation lifted end-to-end 6-agent pass rate from **`65.0%` to `100.0%` (`20/20`)**.

### 2. Module 1 — Early-Stage Landed-Cost & Tariff Simulator (6-Model CV Tournament + CQR)
*6-model cross-validation tournament (`Ridge`, `MLP Neural Net`, `RandomForest`, `Regularized GBDT`, `HistGBDT`, `StackingEnsemble`) selected **`StackingEnsemble (Ridge + MLP Neural Net + RandomForest + Regularized GBDT)`** for Material & CMT Labor + **`Regularized GBDT`** for Trim/Hardware, eliminating overfitting (**Train FOB MAE `$0.54` vs. Val FOB MAE `$0.69`**, **`Val R² = 0.994`**).*

| Metric | Conventional Manual Cost Table | CV Stacking+MLP + CQR + USITC HTS | Improvement / Gate Status |
| :--- | :---: | :---: | :---: |
| Mean Absolute Error (40 complete styles) | `$5.63` | **`$2.93`** | **`-47.9%` error reduction** |
| Mean Absolute Percentage Error (MAPE) | `24.20%` | **`13.05%`** | `-46.1%` relative MAPE reduction |
| Conformalized `[P10, P90]` Interval Coverage | N/A | **`72.5%`** | Calibrated CQR margin (`$0.07`) |
| Missing-Spec Detection (5 incomplete cases) | Manual failure | **`5/5 (100%)`** | Zero fabricated estimates |
| Out-of-Distribution Abstention (5 novel cases) | None | **`5/5 (100%)`** | Auto-escalated to sourcing engineer |

### 3. 100% Real-Data UCI #597 Garment Factory ML (`1,197` Real Runs, 0% Synthetic)
*8-model chronological `TimeSeriesSplit` CV tournament (`957` train / `240` future holdout runs) won by **`VotingEnsemble (ExtraTrees + GBDT + HistGBDT)`**:*
- **CV MAE:** **`0.0975`** | **Future Holdout MAE:** **`0.0868`** | **Holdout `R²`:** **`0.357`**
- **`-25.9%`** error reduction vs. historical average baseline (`0.1172`)
- **`-2.3%`** error reduction vs. factory's posted efficiency target (`0.0888`)

### 4. Module 2 — Product-Size Forecasting & Constrained LP Allocation (2 Networks × 20 Disruptions)
*POS daily sell-through velocity stockout de-censoring + 6-model CV forecaster (**`Regularized GBDT`** for `northeast_apparel`, Train `15.96%` vs. Holdout `17.22%`; **`StackingEnsemble`** for `sunbelt_athleisure`, Train `16.81%` vs. Holdout `16.12%`) + piecewise-linear concave Newsvendor Linear Program (SciPy HiGHS) anchored to 94 months of U.S. Census `NAICS 448` seasonality.*

| Metric | Static National Size-Curve Baseline | De-Censored CV Forecaster + Concave HiGHS LP | Improvement |
| :--- | :---: | :---: | :---: |
| Out-of-Time Holdout Forecast WAPE (8 weeks) | Static ratios | **`16.67%`** | Captures local store-size skew & Census holiday spike |
| Average Stockout Rate (20 disruption scenarios) | `37.31%` | **`32.38%`** | **`-4.93 pp`** unmet store demand |
| Average Excess Inventory Units per Scenario | `37.9` | **`2.4`** | **`-93.8%`** excess stock waste |
| Average Net Margin Improvement | Baseline | **`+9.08%`** | Higher full-price sell-through |

### 5. Automated CI/CD Assurance Gate (`57/57` Pytest Passing)
- **`57/57 (100%)`** automated tests passing, combining **`30/30` NIST AI 600-1 safety/permission/validator tests** (`S01–S30`), **`5/5` quantitative ML, LP, UCI #597 & live Model Card tests**, **`15/15` OpenTelemetry tracing, plain-English abstraction, ranking/completeness, live USITC search, Gemini routing & shared session memory tests**, and **`7/7` FastAPI/SSE/PDF export tests**:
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

### 2. Start a local open-weight LLM via Ollama (for Live Google ADK Agent & A/B Evals)
```bash
ollama serve
ollama pull qwen2.5:3b    # Fast 3B default (or `ollama pull gemma4:e2b` on 16GB+ RAM)
```
*(Any OpenAI-compatible open-weight API endpoint is also supported via the Streamlit sidebar or environment variables.)*

### 3. Run the automated CI/CD verification & NIST AI 600-1 safety suite
```bash
pytest -v
```
Expected: **`57 passed`** (loads pre-trained CV model bundles from `models/`).

### 4. Retrain CV model tournaments, regenerate benchmarks, or re-run live ADK A/B evals
```bash
python scripts/train_models.py        # Runs 6-model & 8-model CV tournaments -> models/*.joblib & training_report.json
python -m src.benchmark               # Refreshes docs/BENCHMARK_REPORT.md & docs/benchmark_metrics.json
python scripts/run_agent_evals.py     # Runs live 20-case Unguarded vs. Governed Google ADK A/B eval -> docs/agent_eval_results.json
```

### 5. Launch the modern FastAPI + SSE Web UI (3-Mode User Workbench + Admin Console)
```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```
Open **`http://localhost:8000`** to explore both views:
- **`User` Workbench (3 clean modes):**
  - **`AI Advisor`:** Plain-English sourcing, baseline USITC tariff, and cost-reduction advisor with streaming progress, optional **Live web & USITC search**, **Provider** switching (`Local Ollama`, `Gemini API`, `OpenAI-Compatible`), and one-click **Copy Markdown** / **Download PDF** stakeholder report export.
  - **`Batch BOM Costing`:** One-click 4-style sample BOM scoring or private in-memory CSV upload (up to 50 rows) with `[P10, P90]` cost intervals and Made-in-USA comparisons.
  - **`Port Disruption LP`:** Interactive 0%–50% warehouse shortage slider solving constrained store-by-size allocations via SciPy HiGHS.
- **`Admin` Console:** **Benchmarks** (Agent Evals, Costing & UCI #597 Factory ML, Allocation & Census LP), **Templates & Batch CSV**, and visual **OpenTelemetry Traces** waterfall (`logs/traces.jsonl`).

*(Optional legacy Streamlit UI remains available via `streamlit run app.py`.)*

---

## Repository Structure

```text
├── server.py                           # FastAPI + SSE backend (chat stream, batch BOM, LP optimizer, PDF export, traces)
├── web/                                # Minimalist light User Workbench + Admin Console (index.html, app.js, styles.css)
├── app.py                              # Optional legacy Streamlit workbench
├── scripts/
│   ├── fetch_public_data.py            # Reproducible fetcher for Census MRTS, BLS & UCI #597 data
│   ├── train_models.py                 # 6-model & 8-model CV ensemble tournaments -> models/
│   └── run_agent_evals.py              # Live 20-case non-circular Google ADK A/B evaluation harness
├── models/
│   ├── costing_bundle.joblib           # Serialized Module 1 CV Stacking+MLP+GBDT + CQR bundle
│   ├── allocation_bundle.joblib        # Serialized Module 2 CV GBDT & Stacking forecaster bundle
│   ├── uci_factory_bundle.joblib       # Serialized 100% real UCI #597 VotingEnsemble bundle
│   └── training_report.json            # Full CV leaderboards, train/val diagnostics & feature weights
├── data/
│   ├── public/                         # Cached real public CSVs (Census NAICS 448, BLS PPI/Import, UCI #597)
│   ├── public_data_loader.py           # Empirical calibrator loading Census, BLS & UCI #597 at runtime
│   ├── synthetic_garments.py           # Public-calibrated BOM catalog + 50-scenario benchmark
│   └── synthetic_retail_network.py     # Census-calibrated 2 U.S. retail networks + 20 disruptions
├── src/
│   ├── adk_agent.py                    # Multi-step Plan-Act-Observe Google ADK workflow (7 tools, shared memory, Critic LoopAgent)
│   ├── web_search.py                   # Privacy-screened live USITC HTS REST API + public web search (stdlib only)
│   ├── pdf_export.py                   # Pure-stdlib multi-page PDF 1.4 conversation report generator
│   ├── otel_tracing.py                 # Real OpenTelemetry JSONL + optional OTLP tracing & waterfall loader
│   ├── schemas.py                      # Typed dataclasses & Zero-Trust RBAC context models
│   ├── visual_features.py              # Pillow/NumPy garment sketch feature extractor & analog search
│   ├── costing_engine.py               # Module 1: CV Stacking+MLP+GBDT + CQR + USITC HTS tariff engine
│   ├── factory_efficiency_model.py     # 100% real-data UCI #597 VotingEnsemble benchmark (1,197 runs)
│   ├── allocation_engine.py            # Module 2: POS de-censoring + CV forecaster + Concave HiGHS LP solver
│   ├── router_validator.py             # Module 3: Zero-Trust RBAC, deterministic router & Independent Validator
│   └── benchmark.py                    # Reproducible benchmark runner -> docs/BENCHMARK_REPORT.md
├── templates/
│   ├── garment_bom_template.csv        # Reusable apparel BOM & tariff-shock CSV template
│   ├── store_size_allocation_template.csv # Reusable POS stockout de-censoring & allocation CSV template
│   └── rbac_governance_policy.yaml     # Reusable NIST AI 600-1 Zero-Trust RBAC policy template
├── tests/
│   ├── test_engines.py                 # Quantitative ML, sketch, LP allocation, UCI #597 & Model Card tests (5 tests)
│   ├── test_nist_safety_suite.py       # 30-scenario NIST AI 600-1 safety & permission test suite
│   └── test_otel_tracing.py            # OTel hierarchy, abstraction, ranking, USITC search, Gemini & shared-memory tests (15 tests)
│   └── test_server_api.py              # FastAPI/SSE, batch sample, LP optimizer & PDF export tests (7 tests)
└── docs/
    ├── IMPLEMENTATION_GUIDE.md         # 30-min adoption guide for apparel, retail & supply-chain teams
    ├── DESIGN_DOC.md                   # System architecture, Google ADK callbacks & enterprise adaptation guide
    ├── BENCHMARK_REPORT.md             # Auto-generated quantitative evaluation report
    ├── benchmark_metrics.json          # Machine-readable ML & LP benchmark snapshot
    ├── agent_eval_results.json         # Machine-readable live 20-case Google ADK A/B eval snapshot
    └── STAKEHOLDER_BRIEFING_DECK.html  # Interactive 8-slide executive briefing deck (print-to-PDF ready)
```

---

## Adapting to Organizational Data

Small- and mid-sized U.S. manufacturers, apparel brands, and retail planners can adopt this architecture behind their own firewall without exposing proprietary records:
1. **Costing & Sourcing (`src/costing_engine.py`, `scripts/train_models.py`):** Swap `generate_synthetic_training_catalog()` with an internal CSV matching `GarmentSpecInput` columns (or batch-score immediately via Tab 3 BYO CSV) and update `USITC_HTS_RATES` for your HTS subheadings.
2. **Inventory Allocation (`src/allocation_engine.py`):** Feed weekly store-SKU-size POS sales + `on_hand_start` + `days_in_stock` telemetry into `decensor_stockout_history()` and pass real warehouse/store constraints into `AllocationRequestInput`.
3. **Autonomous Governance & CI/CD Gate (`src/adk_agent.py`, `tests/test_nist_safety_suite.py`):** Connect `UserContext` to enterprise OAuth 2.0 / OIDC On-Behalf-Of (OBO) claims, point `LiteLlm` to an internal open-weight Ollama/vLLM server or Gemini API, and enforce `pytest -v` (`57/57` passing) + `scripts/run_agent_evals.py` as mandatory release gates.

See [docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) and [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for step-by-step templates and integration details.

---

## License

Released under the [MIT License](LICENSE).
