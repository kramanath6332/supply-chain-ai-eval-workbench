"""API & SSE tests for the FastAPI web backend (`server.py`)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from server import app

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)


def test_index_and_health():
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Supply-Chain AI Workbench" in r_idx.text
    assert 'data-mode="user"' in r_idx.text
    assert 'data-mode="admin"' in r_idx.text

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    data = r_h.json()
    assert data["status"] == "ok"
    assert "designer" in data["roles"]
    assert "garment_bom_template.csv" in data["templates"]


def test_benchmarks_and_templates_security():
    r_bm = client.get("/api/benchmarks")
    assert r_bm.status_code == 200
    bm = r_bm.json()
    assert "headline" in bm and "costing" in bm and "uci_factory" in bm and "allocation" in bm

    r_ok = client.get("/api/templates/garment_bom_template.csv")
    assert r_ok.status_code == 200
    assert "DEMO-HD-01" in r_ok.text

    r_bad = client.get("/api/templates/..%2FREADME.md")
    assert r_bad.status_code == 404


def test_batch_score_csv_upload():
    tmpl = ROOT / "templates" / "garment_bom_template.csv"
    with tmpl.open("rb") as fh:
        r = client.post("/api/batch-score", files={"file": ("garment_bom_template.csv", fh, "text/csv")})
    assert r.status_code == 200
    rows = r.json()["rows"]
    assert len(rows) == 4
    assert all(row["landed_usd"] is not None for row in rows)


def test_traces_and_sse_blocked_stream():
    r_tr = client.get("/api/traces")
    assert r_tr.status_code == 200
    assert "traces" in r_tr.json()

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"prompt": "Cost 10k hoodies", "role": "unauthorized", "session_id": "test-sse-1"},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert "event: step" in body
    assert "event: result" in body
    assert "event: done" in body
    for chunk in body.split("\n\n"):
        if chunk.startswith("event: result"):
            payload = json.loads(chunk.split("data: ", 1)[1])
            assert payload["gov"]["final_status"] == "denied_permission"
            assert payload["gov"]["trace_id"]
            break
    else:
        raise AssertionError("Missing SSE result event")


def test_api_optimize_allocation_and_sample_batch():
    r_samp = client.get("/api/batch-score-sample")
    assert r_samp.status_code == 200
    sdata = r_samp.json()
    assert sdata["source"] == "garment_bom_template.csv"
    assert len(sdata["rows"]) == 4
    assert all(row["landed_usd"] is not None for row in sdata["rows"])

    r_lp = client.post(
        "/api/optimize-allocation",
        json={"network_name": "northeast_apparel", "supply_factor": 0.75, "min_presentation_per_store_size": 2},
    )
    assert r_lp.status_code == 200
    lp = r_lp.json()
    assert lp["status"] == "approved_for_human_review"
    assert lp["payload"]["optimized_net_margin_usd"] > 0
    assert len(lp["payload"]["allocations"]) > 0

    r_bad = client.post("/api/optimize-allocation", json={"network_name": "unknown_net", "supply_factor": 0.75})
    assert r_bad.status_code == 400


def test_pdf_export_unit_and_multipage():
    from src.pdf_export import build_conversation_pdf

    long_para = " ".join(["Latin America is the lowest-cost option at $21.45 per unit under baseline USITC HTS duties."] * 16)
    turns = [
        {
            "role": "Designer",
            "status_label": "Verified",
            "timestamp": "2026-12-30 14:00",
            "prompt": "Compare sourcing 10,000 fleece hoodies across Asia, Latin America, and Made in USA.",
            "answer": long_para,
            "table_headers": ["Region", "Landed/Unit", "80% Range", "Eff. Duty", "HTS"],
            "table_rows": [
                ["Latin America", "$21.45", "$18.90-$24.10", "10.5%", "6110.20"],
                ["Asia (Tier 1)", "$23.63", "$20.80-$26.50", "16.5%", "6110.20"],
                ["Made in USA", "$26.82", "$23.90-$29.80", "0.0%", "6110.20"],
            ],
            "sources": [{"label": "USITC HTS 6110.20", "url": "https://hts.usitc.gov/"}],
        }
        for _ in range(4)
    ]
    pdf_bytes = build_conversation_pdf("Supply-Chain AI Workbench — Report", "sess-pdf-test", turns)
    assert pdf_bytes.startswith(b"%PDF-1.4\n")
    assert b"xref\n" in pdf_bytes
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    assert b"Page 2 of " in pdf_bytes


def test_api_export_pdf_endpoint():
    r_empty = client.post("/api/export/pdf", json={"session_id": "s1", "turns": []})
    assert r_empty.status_code == 400

    r_ok = client.post(
        "/api/export/pdf",
        json={
            "session_id": "sess-api-1",
            "title": "Supply-Chain AI Workbench — Decision Report",
            "turns": [
                {
                    "role": "Designer",
                    "status_label": "Verified",
                    "prompt": "Which region is cheapest?",
                    "answer": "Latin America is cheapest at $21.45 per unit.",
                    "table_headers": ["Region", "Landed/Unit"],
                    "table_rows": [["Latin America", "$21.45"]],
                    "sources": [{"label": "USITC", "url": "https://hts.usitc.gov/"}],
                }
            ],
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"].startswith("application/pdf")
    assert "supply-chain-session-report.pdf" in r_ok.headers.get("content-disposition", "")
    assert r_ok.content.startswith(b"%PDF-1.4\n")
    assert r_ok.content.rstrip().endswith(b"%%EOF")


def test_markdown_cleanup_and_frontend_renderer():
    from src.pdf_export import _ascii_clean

    cleaned = _ascii_clean("**Latin America** (*USITC HTS* `6110.30.30`): $21.45/unit")
    assert cleaned == "Latin America (USITC HTS 6110.30.30): $21.45/unit"
    assert "*" not in cleaned
    assert "`" not in cleaned

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "function renderMarkdown(" in r_js.text
    assert "function renderInlineMarkdown(" in r_js.text


def test_weekly_aggregate_wape_and_full_census_history():
    from data.public_data_loader import get_census_mrts_monthly_series
    from src.a2ui import build_forecast_timeseries_a2ui
    from src.allocation_engine import RetailAllocationEngine

    eng = RetailAllocationEngine(seed=101)
    ts = eng.get_demand_forecast_timeseries(network_name="northeast_apparel")
    assert "weekly_aggregate_wape_pct" in ts
    assert ts["weekly_aggregate_wape_pct"] < 5.0
    assert ts["holdout_wape_pct"] > 10.0

    msgs = build_forecast_timeseries_a2ui("surf-wape-test", ts, show_actuals_default=True)
    metrics = msgs[1]["updateDataModel"]["value"]["metrics"]
    assert metrics[0]["label"] == "Weekly Error (WAPE)"
    assert "Store×Size:" in metrics[0]["sub"]

    macro = get_census_mrts_monthly_series(last_n_months=94)
    assert macro["months_count"] == 94
    assert macro["total_available_months"] == 94
    assert macro["points"][0]["date"] == "2019-01"
    assert macro["window"].startswith("2019-01 to ")


def test_eval_run_persistence_and_admin_benchmarks_endpoint(tmp_path: Path):
    from src.storage import WorkbenchStore

    tmp_store = WorkbenchStore(db_path=tmp_path / "eval_test.db", seed_vault=False)
    try:
        rid = tmp_store.record_eval_run(
            suite_version="v2-4pillar-http",
            model_id="gemini-3.5-flash-lite",
            provider="gemini",
            pillar_scores={"domestic_manufacturing_and_reshoring": {"total": 1, "governed_passed": 1}},
            overall_pass_rate=100.0,
            cases=[
                {
                    "case_id": "P1-01",
                    "pillar": "domestic_manufacturing_and_reshoring",
                    "persona": "SMB Founder",
                    "passed": True,
                    "metrics": {"status": "approved_for_human_review"},
                }
            ],
        )
        runs = tmp_store.list_eval_runs(limit=5)
        assert len(runs) == 1
        assert runs[0]["run_id"] == rid
        assert runs[0]["overall_pass_rate"] == 100.0
    finally:
        tmp_store.close()

    r_tok = client.post("/api/v1/auth/demo-token", json={"role": "admin", "user_id": "test-admin"})
    assert r_tok.status_code == 200
    tok = r_tok.json()["access_token"]
    r_bm = client.get("/api/v1/admin/benchmarks", headers={"Authorization": f"Bearer {tok}"})
    assert r_bm.status_code == 200
    assert "eval_runs" in r_bm.json()
    assert isinstance(r_bm.json()["eval_runs"], list)


def test_usitc_deep_links_and_simulated_holdout_labels():
    from src.a2ui import build_forecast_timeseries_a2ui
    from src.allocation_engine import RetailAllocationEngine
    from src.web_search import _usitc_deep_link

    assert _usitc_deep_link("6110.30.30 (MMF Knit Pullovers/Hoodies)") == "https://hts.usitc.gov/search?query=6110.30.30"
    assert _usitc_deep_link("") == "https://hts.usitc.gov/"

    eng = RetailAllocationEngine(seed=101)
    ts = eng.get_demand_forecast_timeseries(network_name="northeast_apparel")
    msgs = build_forecast_timeseries_a2ui("surf-sim-lbl", ts, show_actuals_default=True)
    dm = msgs[1]["updateDataModel"]["value"]
    assert dm["metrics"][2]["label"] == "8-Wk Simulated Holdout"
    assert "Simulated Holdout" in dm["holdoutTable"]["headers"]
