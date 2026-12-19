from __future__ import annotations

import json

import pytest
from conftest import ROOT
from fastapi.testclient import TestClient

from covenant_monitor import db
from covenant_monitor.api.main import app

SAMPLES = ROOT / "data" / "samples"


@pytest.fixture
def client(tmp_path):
    db.init_db(f"sqlite:///{tmp_path / 'test.db'}")
    return TestClient(app)


def test_end_to_end(client):
    assert client.get("/health").json()["llm_available"] is False

    with open(SAMPLES / "sample_agreement.pdf", "rb") as f:
        r = client.post("/agreements", files={"file": ("sample_agreement.pdf", f, "application/pdf")},
                        data={"extraction": "rule"})
    assert r.status_code == 200, r.text
    agreement = r.json()
    types = {c["type"] for c in agreement["covenants"]}
    assert "concentration_obligor" in types

    # Analyst review: replace with the labelled covenants (adds the advance rate the regex missed).
    labels = json.loads((SAMPLES / "sample_agreement.labels.json").read_text())["covenants"]
    reviewed = [{"type": c["type"], "threshold": c["threshold"], "clause_ref": c["clause_ref"],
                 "direction": "min" if c["type"].startswith(("eligibility_min", "min_")) else "max",
                 "unit": {"facility_limit": "usd", "eligibility_max_dpd": "days", "eligibility_min_fico": "score",
                          "eligibility_max_remaining_term": "months"}.get(c["type"], "pct")}
                for c in labels]
    r = client.put(f"/agreements/{agreement['id']}/covenants", json=reviewed)
    assert r.status_code == 200
    assert all(c["extracted_by"] == "human" for c in r.json()["covenants"])

    manifest = json.loads((SAMPLES / "manifest.json").read_text())
    tape = manifest["tapes"]["stressed"]
    with open(SAMPLES / tape["file"], "rb") as f:
        r = client.post(f"/agreements/{agreement['id']}/runs", files={"tape": ("tape.csv", f, "text/csv")},
                        data={"facility_outstanding": tape["facility_outstanding"], "as_of": manifest["as_of"]})
    assert r.status_code == 200, r.text
    run = r.json()
    assert run["borrowing_base"]["availability"] < 0  # stressed month is in deficiency
    assert any(c["status"] == "breach" for c in run["checks"])

    md = client.get(f"/runs/{run['run_id']}/summary").text
    assert "Borrowing base" in md and "Section 2.2" in md


def test_rejects_non_pdf(client):
    r = client.post("/agreements", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400
