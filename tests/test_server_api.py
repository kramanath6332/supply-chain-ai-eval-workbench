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
