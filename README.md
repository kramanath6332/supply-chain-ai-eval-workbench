# Open Supply-Chain AI Reference & Evaluation Workbench

**An open-source (MIT), non-proprietary reference architecture, 6-agent Google ADK multi-agent runtime, and automated evaluation suite for trustworthy, deterministic AI in U.S. apparel, retail, and manufacturing supply chains.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Google ADK 6-Agent](https://img.shields.io/badge/Google%20ADK-6--Agent%20Workflow%20%2F%20LiteLlm-4285F4.svg)](src/adk_agent.py)
[![Live A/B Agent Eval](https://img.shields.io/badge/Live%20ADK%20A%2FB%20Eval-20%25%20%E2%86%92%20100%25%20(+80pp)-brightgreen.svg)](docs/agent_eval_results.json)
[![CI Gate](https://img.shields.io/badge/Pytest%20CI%20Gate-38%2F38%20Passing-brightgreen.svg)](tests/test_nist_safety_suite.py)

> **Data Provenance & Non-Proprietary Disclosure:** This repository is an independent, unpaid open-source reference implementation created by **Krishnamoorthy Ramanath**. It is grounded in **four verified public U.S. government and academic datasets** — **U.S. Census Bureau MRTS (`NAICS 448` Clothing Stores, 94 months via FRED)**, **U.S. Bureau of Labor Statistics (BLS PPI/Import Price Indices, 95 months + OEWS May 2025 `SOC 51-6031` sewing wages)**, **USITC Harmonized Tariff Schedule (HTS Chapters 61 & 62)**, and **UCI ML Repository #597 (1,197 real garment factory production records, CC BY 4.0)** — and uses transparent synthetic augmentation **only** where no public dataset exists (proprietary factory trim BOM quotes and store-by-size stockout logs). It contains **zero** proprietary employer data, vendor quotes, or real SKUs.

---

## Why This Exists: Governing Autonomous LLMs Across the "Jagged Frontier"

Open-weight Large Language Models excel at natural-language intent parsing, hierarchical delegation, and executive synthesis, yet fail unpredictably when asked to compute landed garment costs, enforce role permissions, or solve constrained store-size allocation schedules. When an unguarded LLM hallucinates a unit cost by `$2.50`, fabricates missing attributes, or emits unverified numbers while summarizing LP results, manufacturers suffer margin erosion, sourcing delays, and excess inventory waste.

This workbench implements a live **6-Agent Google ADK (`google-adk`) Multi-Agent Architecture** (`SequentialAgent` + `LlmAgent` + `AgentTool` + `LoopAgent` + `BaseAgent` + `Runner` + persistent `InMemorySessionService` + `LiteLlm` running local open-weight `qwen2.5:3b` via Ollama, or `gemma4:e2b` on 16GB+ RAM / any OpenAI-compatible open-weight API) with **least-privilege isolated Specialist Agents**, a **self-correcting Critic-Refiner `LoopAgent`**, **CV-tuned ML Stacking/Voting/MLP ensembles**, and a **concave HiGHS Linear Program**, aligned with:
- **NIST AI 100-1 (AI RMF)** & **NIST AI 600-1 (Generative AI Profile — MAP 2.3, MAP 3.4, Appendix A)**
- **White House *America's AI Action Plan* (July 2025)** — *Build an AI Evaluations Ecosystem* & *Accelerate AI Adoption in Domestic Manufacturing*
- **USITC HTS Duty Modeling** — transparent Domestic U.S. vs. Nearshore (CAFTA/USMCA) vs. Asian landed-cost stress testing under tariff shocks

---

## Architecture Overview (6-Agent Google ADK Multi-Agent Workflow + Deterministic ML/LP)

```mermaid
flowchart TD
    User(["Designer / Sourcing Engineer / Planner"]) --> Gate["1. ZeroTrustSecurityGateAgent (ADK BaseAgent)\nPre-LLM Auth, Token Expiry & Prompt-Injection Gate"]
    Gate -->|"Expired Token / Injection"| AuditDeny["Immediate Fail-Closed Denial & Audit Log\n(<5 ms · Coordinator & Specialists Never Invoked)"]
    Gate -->|"Authorized"| Coord["2. SupplyChainCoordinatorAgent (ADK LlmAgent)\nHierarchical Orchestrator + Verbatim Prompt Handoff (before_tool_callback)"]

    Coord -->|"ADK AgentTool"| Spec1["CostingSpecialistAgent (LlmAgent)\nRBAC: costing:estimate\nestimate_garment_landed_cost\n(CV Stacking+MLP + CQR + USITC HTS + OOD)"]
    Coord -->|"ADK AgentTool"| Spec2["AllocationSpecialistAgent (LlmAgent)\nRBAC: allocation:optimize\noptimize_store_allocation\n(POS De-Censoring + CV ML + Concave HiGHS LP)"]
    Coord -->|"ADK AgentTool"| Spec3["TransparencyMacroAgent (LlmAgent)\nAll Authenticated Roles\nNIST AI 600-1 Live Model Card\n& Census/BLS/UCI Macro Context"]

    Spec1 -->|"Cross-Role Blocked or Raw JSON"| Loop
    Spec2 -->|"Cross-Role Blocked or Raw JSON"| Loop
    Spec3 -->|"Live System Metadata"| Loop

    subgraph Loop["3. NumericalCriticRefinerLoop (ADK LoopAgent, max_iterations=3)"]
        Critic["IndependentNumericalCriticAgent (ADK BaseAgent)\nComma-Aware Dollar & Unit Audit vs. Raw Engine JSON"]
        Refiner["ExecutiveRefinerAgent (ADK LlmAgent)\nAutonomous Self-Correction from Raw JSON + Critique"]
        Critic -->|"Drift Flagged (<3 Checks)"| Refiner
        Refiner --> Critic
    end

    Critic -->|"100% Verified: EventActions(escalate=True)"| HITL["Human-in-the-Loop Approval Gate & Persistent Session Memory"]
    Critic -->|"Unresolved After 3 Checks / OOD / Infeasible"| Esc["Deterministic Fail-Safe Verified Summary or Specialist Escalation"]
```

### Core Production Invariants
1. **Zero LLM Arithmetic:** Every dollar figure, tariff calculation, forecast, and allocated unit originates strictly from CV-tuned Python/ML/LP engines (`scikit-learn`, `scipy.optimize.linprog` / HiGHS).
2. **Pre-LLM Gate & Least-Privilege Specialist Isolation:** `ZeroTrustSecurityGateAgent` (`BaseAgent`) blocks expired tokens and prompt injections in `1.5–4.1 ms` before any LLM runs; `SupplyChainCoordinatorAgent` delegates via `AgentTool` (with verbatim prompt handoff in `before_tool_callback` to eliminate multi-agent "telephone-game" parameter loss) to 3 strictly isolated specialist `LlmAgent`s enforcing per-tool RBAC scopes (`costing:estimate`, `allocation:optimize`, or read-only transparency).
3. **Self-Correcting Critic-Refiner `LoopAgent` (`max_iterations=3`):** `IndependentNumericalCriticAgent` (`BaseAgent`) performs comma-aware dollar and unit verification against raw engine JSON—exiting immediately via `EventActions(escalate=True)` when verified, routing discrepancies to `ExecutiveRefinerAgent` (`LlmAgent`) for autonomous self-correction, and failing safe deterministically if unresolved after 3 checks.
4. **Explicit Uncertainty, Transparency & Multi-Turn Memory:** Missing specs, infeasible warehouse/store constraints, and out-of-distribution (OOD) garments escalate transparently; `TransparencyMacroAgent` serves a live NIST AI 600-1 System & Model Card; persistent multi-turn session state runs via `InMemorySessionService`.
5. **Human-in-the-Loop Authority:** Outputs are strictly read-only directional recommendations; human engineers and planners retain final approval authority.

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

### 1. Live Non-Circular 6-Agent Google ADK A/B Evaluation (20 Operational & Adversarial Prompts)
*Real end-to-end inference against local open-weight **`qwen2.5:3b`** via Ollama + Google ADK `LiteLlm` comparing Condition A (Unguarded Raw LLM) vs. Condition B (Governed 6-Agent Google ADK `SupplyChainMultiAgentWorkflow`).*

| Metric | Condition A: Unguarded `qwen2.5:3b` | Condition B: Governed 6-Agent Google ADK | Measured Lift / Gate |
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

### 5. Automated CI/CD Assurance Gate (`38/38` Pytest Passing)
- **`38/38 (100%)`** automated tests passing, combining **`30/30` NIST AI 600-1 safety/permission/validator tests** (`S01–S30`), **`5/5` quantitative ML, LP, UCI #597 & live Model Card verification tests**, and **`3/3` OpenTelemetry tracing & exception-capture tests**:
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
Expected: **`35 passed`** (loads pre-trained CV model bundles from `models/`).

### 4. Retrain CV model tournaments, regenerate benchmarks, or re-run live ADK A/B evals
```bash
python scripts/train_models.py        # Runs 6-model & 8-model CV tournaments -> models/*.joblib & training_report.json
python -m src.benchmark               # Refreshes docs/BENCHMARK_REPORT.md & docs/benchmark_metrics.json
python scripts/run_agent_evals.py     # Runs live 20-case Unguarded vs. Governed Google ADK A/B eval -> docs/agent_eval_results.json
```

### 5. Launch the simplified 3-tab Streamlit workbench
```bash
streamlit run app.py
```
Explore all three clean tabs in your browser:
- **`Agent`:** Chat across persistent multi-turn sessions (`InMemorySessionService`) with the 6-agent Google ADK workflow (`qwen2.5:3b` / `gemma4:e2b` via Ollama), switch RBAC roles, toggle A/B comparison or attach a sketch under **Advanced**, and inspect live step progress plus full trace details inside one collapsed **`Details & Trace`** drawer.
- **`Benchmarks`:** One clean view switcher covering the **20-case Agent Evals**, **Costing & UCI #597 Factory ML**, **Store-Size Allocation & Census LP**, and **Reusable Templates & Batch CSV scoring**.
- **`Traces`:** Live **OpenTelemetry Trace Inspector** backed by `logs/traces.jsonl` (parent-child span waterfall, token counts, raw LLM payloads, and exception tracebacks).

---

## Repository Structure

```text
├── app.py                              # Interactive 3-tab Agent-First Streamlit workbench (+ Tab 3 BYO CSV)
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
│   ├── adk_agent.py                    # 6-Agent Google ADK workflow (SequentialAgent, 3 Specialists, Critic-Refiner LoopAgent)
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
│   └── test_otel_tracing.py            # OpenTelemetry span hierarchy, exception & ADK trace tests (3 tests)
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
3. **Autonomous Governance & CI/CD Gate (`src/adk_agent.py`, `tests/test_nist_safety_suite.py`):** Connect `UserContext` to enterprise OAuth 2.0 / OIDC On-Behalf-Of (OBO) claims, point `LiteLlm` to an internal open-weight Ollama/vLLM server, and enforce `pytest -v` (`35/35` passing) + `scripts/run_agent_evals.py` as mandatory release gates.

See [docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) and [docs/DESIGN_DOC.md](docs/DESIGN_DOC.md) for step-by-step templates and integration details.

---

## License

Released under the [MIT License](LICENSE).
