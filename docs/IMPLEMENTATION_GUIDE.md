# Organization Implementation Guide

A practical, 30-minute guide for **high-end retail, apparel manufacturing, and U.S. supply-chain teams** adapting this open-source (MIT) reference framework to their own operations — with **zero cloud lock-in** and **no proprietary data leaving your network**.

---

## 1. Quickstart (30 Minutes, Local-First)

```bash
# 1. Clone and install
git clone https://github.com/kramanath6332/supply-chain-ai-eval-workbench.git
cd supply-chain-ai-eval-workbench
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) Start a local open-weight LLM via Ollama ($0 inference)
ollama serve
ollama pull qwen2.5:3b          # 8 GB RAM laptops
# ollama pull gemma4:e2b        # 16 GB+ RAM workstations

# 3. Verify all ML, NIST AI 600-1, OpenTelemetry, Search, PDF & API checks
pytest -q

# 4. Launch the modern FastAPI + SSE Web UI (3-mode User Workbench + Admin Console)
uvicorn server:app --host 127.0.0.1 --port 8000
# (Optional legacy UI: streamlit run app.py)
```

### User Workbench Modes (`http://localhost:8000`)
- **AI Advisor:** Plain-English sourcing, tariff, and cost-reduction advisor with automatic USITC HTS baseline duties, optional **Live web & USITC search**, and one-click **Copy Markdown** / **Download PDF** stakeholder report export.
- **Batch BOM Costing:** Score the built-in 4-style sample BOM in one click or upload your own PLM CSV (up to 50 rows, processed strictly in-memory) for `[P10, P90]` cost intervals and Made-in-USA comparisons.
- **Port Disruption LP:** Simulate 0%–50% warehouse shortages across two U.S. retail networks using the constrained HiGHS Linear Program calibrated to U.S. Census seasonality.

---

## 2. Adapting the 3 Reusable Templates (`templates/`)

Replace the sample rows with exports from your own PLM, ERP, or POS systems — keeping the column headers unchanged:

| Template File | Your Source System | How to Use It |
| :--- | :--- | :--- |
| [`templates/garment_bom_template.csv`](../templates/garment_bom_template.csv) | PLM / tech-pack export | Upload directly in **Benchmarks → Templates & Batch CSV** to score up to 50 styles in-memory with `[P10, P90]` Conformal ranges, HTS duties, and Made-in-USA comparisons. |
| [`templates/store_size_allocation_template.csv`](../templates/store_size_allocation_template.csv) | POS / WMS export | Map store tiers (`urban_flagship`, `suburban_mall`, `regional_outlet`), `observed_units_sold`, and **`days_in_stock`** (used to de-censor stockout days before fitting forecasts and solving the HiGHS LP). |
| [`templates/rbac_governance_policy.yaml`](../templates/rbac_governance_policy.yaml) | Security / IAM spec | Mirror your SSO roles, least-privilege tool scopes, OOD abstention bounds, restricted-table regex patterns, and Critic retry budget (`src/router_validator.py`). |

### Field Checklist for High-End Retail & Apparel Teams
- **Fabric & Trim Fidelity:** Separate base shell fabric GSM from linings (`has_lining=true`) and count functional hardware (zippers, snaps, drawcords) consistently in `trim_count`.
- **Stockout De-Censoring:** Always track `days_in_stock` per store-size pair so stockouts are not misread as low demand.
- **Tariff Stress Testing:** Run baseline `tariff_shock_pct=0.0` alongside `+10%`, `+25%`, and `+30%` scenarios before locking seasonal purchase orders.
- **Domestic vs. Nearshore Comparison:** Compare `domestic_us`, `near_shore_latam`, `tier1_asia`, and `tier2_asia` side by side to identify styles where freight/duty shifts narrow the domestic gap.

---

## 3. Swapping LLM Providers (No Vendor Lock-In)

The multi-step Google ADK workflow communicates via LiteLLM, so switching models requires only environment variables or the **Settings → Provider** selector in the Web UI:

- **Local Ollama (default, zero data egress):**
  ```bash
  export OLLAMA_BASE_URL=http://127.0.0.1:11434
  export AGENT_LLM_MODEL=qwen2.5:3b
  ```
- **Gemini API (via Settings → Provider: `Gemini API`):**
  Enter your Gemini API key and choose `gemini-2.5-flash` (or `gemini-2.5-pro`). All calls remain governed by the same Zero-Trust RBAC, USITC lookup, and Critic verification layers.
- **Any OpenAI-Compatible Endpoint (Groq, vLLM, Azure OpenAI, OpenRouter):**
  Select `OpenAI-Compatible` in Settings, enter the Base URL, Model Name, and API Key (or configure `LiteLlm` in `src/adk_agent.py`).

### Live Public Web & USITC HTS Search
When **Live web & USITC search** is enabled in Settings, the read-only `search_live_trade_and_tariffs` tool queries the official USITC HTS REST API (`hts.usitc.gov/reststop/search`) and public web search for current tariff schedules and trade advisories. Queries containing confidential/internal terms are blocked before any network call, and air-gapped environments degrade cleanly to the built-in HTS Chapters 61 & 62 baseline tables.

Because all numerical math runs inside deterministic Python/ML/LP tools (`src/costing_engine.py`, `src/allocation_engine.py`) and is audited by `IndependentNumericalCriticAgent`, swapping LLMs never compromises arithmetic fidelity.

---

## 4. Real OpenTelemetry Observability & CI/CD Gates

1. **Local Trace Store (Zero Infrastructure):** Every turn emits native Google ADK GenAI Semantic Convention spans (`invoke_workflow`, `invoke_agent`, `generate_content`, `execute_tool`) plus custom `zero_trust_security_gate` and `independent_numerical_critic` spans to `logs/traces.jsonl`. Inspect waterfalls, token counts, and exception tracebacks in the **`Traces`** tab.
2. **Enterprise OTLP Export (Optional):** Set a standard OTel endpoint to stream spans directly into Arize Phoenix, Grafana Tempo, Jaeger, or Datadog:
   ```bash
   export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
   ```
3. **CI/CD Regression Gates:** Run both suites before promoting prompt, model, or policy changes:
   ```bash
   pytest -q                        # 57/57 unit, NIST AI 600-1, OTel, Search, PDF & API tests
   python scripts/run_agent_evals.py # 20-case live A/B eval (unguarded vs governed)
   ```

---

## 5. Production Readiness Checklist

- [ ] Replace synthetic BOM/POS layers with internal de-identified exports (`templates/`).
- [ ] Map `rbac_governance_policy.yaml` roles to your SSO/OIDC claims (never rely on client-sent role dropdowns in production).
- [ ] Enable OTLP export and alert on `security.decision=BLOCKED`, `critic.decision=FAIL_SAFE`, or any `ERROR` span.
- [ ] Keep all ERP/WMS write actions disabled behind **human sourcing & planning sign-off**.
- [ ] Re-run `scripts/train_models.py` quarterly as new BLS PPI, Census MRTS, and USITC HTS updates are published.
