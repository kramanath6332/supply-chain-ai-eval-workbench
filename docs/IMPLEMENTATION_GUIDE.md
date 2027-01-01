# Organization Implementation Guide

A practical, 30-minute guide for **high-end retail, apparel manufacturing, and U.S. supply-chain teams** adapting this open-source (MIT) pure-agentic **A2UI v1.0** + **Data Vault 2.0** reference workbench — with **zero cloud lock-in** and **no proprietary data leaving your network**.

---

## 1. Quickstart (30 Minutes, Local-First or Gemini Primary)

```bash
# 1. Clone and install
git clone https://github.com/kramanath6332/supply-chain-ai-eval-workbench.git
cd supply-chain-ai-eval-workbench
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2A. Optional: Configure native Gemini primary (3-tier failover to Ollama automatically)
printf 'MODEL_PROVIDER=gemini\nGEMINI_API_KEY=<your-key>\n' > .env && chmod 600 .env

# 2B. Or run 100% offline with local open-weight Ollama ($0 inference, zero egress)
ollama serve
ollama pull qwen2.5:3b

# 3. Verify all 79 automated tests (ML, LP, NIST AI 600-1, A2UI v1.0, Data Vault 2.0, JWT/RBAC, PDF)
pytest -q

# 4. Launch the Pure Agentic A2UI v1.0 + Zero-Trust /api/v1 Web UI
uvicorn server:app --host 127.0.0.1 --port 8000
```

### Pure Agentic User View (`http://localhost:8000`)
There are **no static user dashboard tabs**. Everything streams dynamically as validated **A2UI v1.0** surfaces inside the conversation:
- **Sourcing & Tariff Comparisons:** Regional tables, lead times, trade agreements, **Top 3 Nearest Historical Style Analogs**, and live **USITC HTS Chapters 61 & 62** citations.
- **Reshoring & Cost-Reduction Levers:** Made-in-USA tariff breakeven KPIs, combined multi-split tables, and 4 counterfactual ML labor/material simulations.
- **Interactive Port-Delay LP:** Network `ChoicePicker`, 0%–50% warehouse shortage `Slider`, and `Re-Optimize LP` button (`POST /api/v1/a2ui/action`) updating KPIs, at-risk stores, and Data Vault 2.0 in place.
- **Interactive Time-Series Graphs:** 56-week store/network ML forecast with **`Weekly Error (WAPE)` + `Store×Size` subtext**, hover tooltips, and live actuals overlay toggle — OR **all 94 months (`2019-01` to `2026-10`)** of real U.S. Census MRTS apparel retail sales.
- **Private Batch BOM Scorer:** Ask to open the BOM scorer to stream a `FileUpload` + `Score Sample BOM` surface directly into chat (up to 50 rows, 1 MB max, persisted to Data Vault 2.0).
- **Stakeholder Export:** One-click **Copy Markdown** or server-verified **Download PDF** (`GET /api/v1/sessions/{sid}/export.pdf`).

### Admin Console (`admin:audit` Bearer JWT)
- **Benchmarks:** **4-Pillar Live HTTP Eval Scorecard** + persisted SQLite `eval_runs` banner + 20-case table, Costing & UCI #597 Factory ML leaderboards, and Allocation & Census LP tables.
- **Templates & Batch CSV:** Reusable CSV/YAML downloads + admin CSV batch scoring.
- **Traces:** OpenTelemetry span waterfalls (`logs/traces.jsonl`).
- **Audit Log:** Immutable SQLite `audit_events` (auth, tool actions, `llm_failover`, A2UI actions).
- **Data Vault 2.0:** Live row counts across all 5 Hubs, 4 Links, 7 Satellites, 1 Ref table, and 5 Information Mart views ([docs/DATA_MODEL.md](DATA_MODEL.md)).

---

## 2. Adapting the 3 Reusable Templates (`templates/`)

| Template File | Your Source System | How to Use It |
| :--- | :--- | :--- |
| [`templates/garment_bom_template.csv`](../templates/garment_bom_template.csv) | PLM / tech-pack export | Upload directly in chat via the A2UI **Batch BOM Scorer** (or **Admin → Templates & Batch CSV**) to score up to 50 styles with `[P10, P90]` Conformal ranges, HTS duties, and Made-in-USA comparisons. |
| [`templates/store_size_allocation_template.csv`](../templates/store_size_allocation_template.csv) | POS / WMS export | Map store tiers, `observed_units_sold`, and **`days_in_stock`** to de-censor stockout days before fitting forecasts and solving the HiGHS LP. |
| [`templates/rbac_governance_policy.yaml`](../templates/rbac_governance_policy.yaml) | Security / IAM spec | Mirror your SSO roles, least-privilege tool scopes, OOD abstention bounds, and restricted-table patterns. |

### Forecasting Note When Plugging In Internal POS Data
The included benchmark POS history spans 56 weeks calibrated to 2022–2025 U.S. Census MRTS seasonality (`2.90%` weekly network WAPE / `17.22%` granular store×size WAPE on Northeast Apparel). When adapting to **2–3+ years of internal POS data**, you can add CPI inflation, consumer sentiment, interest rates, and local weather covariates without overfitting.

---

## 3. Configuring Models & 3-Tier Automatic Failover

Configure via `.env` (never commit `.env` or expose keys to client browsers):

- **Primary (Native Google ADK Gemini):**
  ```bash
  MODEL_PROVIDER=gemini
  GEMINI_API_KEY=<your-key>
  GEMINI_MODEL=gemini-3.5-flash-lite
  ```
- **Tier-2 Cloud Failover (Automatic):** Falls back fast (`timeout=20s`, `attempts=2`) to `gemini-3.7-flash`, or an independent second vendor when `BACKUP_PROVIDER_*` env vars are set.
- **Tier-3 Offline Local Failover (Zero Egress):**
  ```bash
  OLLAMA_BASE_URL=http://127.0.0.1:11434
  AGENT_LLM_MODEL=qwen2.5:3b
  ```

### Live Public Web & USITC HTS Search
`src/web_search.py` queries the official USITC HTS REST API (`hts.usitc.gov/reststop/search`, prioritizing Chapters 61 & 62), Federal Register, and public news while blocking confidential/internal terms prior to any network call.

---

## 4. Zero-Trust Security, Observability & CI/CD Gates

1. **Auth & Wire Hygiene:** All `/api/v1` endpoints require HS256 Bearer JWTs (`src/auth.py`). Session ownership is enforced in SQLite (`403` on cross-user hijack), and user chat responses pass through the strict `UserTurnDTO` allowlist.
2. **OpenTelemetry Export:** Spans write locally to `logs/traces.jsonl`; set `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces` to stream into Phoenix, Grafana Tempo, Jaeger, or Datadog.
3. **CI/CD Gates:**
   ```bash
   pytest -q                                           # 79/79 automated unit, security, A2UI & DV2.0 tests
   python scripts/run_v2_evals.py --delay-seconds 5.5  # 20-case 4-Pillar live HTTP A/B eval (SQLite + JSON)
   ```

---

## 5. Production Readiness Checklist

- [ ] Replace demo JWT issuance (`/api/v1/auth/demo-token`) with enterprise OIDC/OAuth 2.0 JWKS verification.
- [ ] Replace synthetic BOM/POS layers with de-identified internal exports (`templates/`).
- [ ] Migrate SQLite Data Vault 2.0 DDL (`src/data_vault.py`, `docs/DATA_MODEL.md`) to Postgres/Snowflake/BigQuery if scaling multi-user workloads.
- [ ] Enable OTLP export and alert on `security.decision=BLOCKED`, `llm_failover`, or `ERROR` spans.
- [ ] Keep all ERP/WMS write actions disabled behind **human sourcing & planning sign-off**.
- [ ] Re-run `scripts/train_models.py` quarterly as BLS PPI, Census MRTS, and USITC HTS updates publish.
