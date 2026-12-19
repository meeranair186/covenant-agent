"""FastAPI service.

    POST /agreements                 upload a credit agreement PDF -> extracted covenants
    GET  /agreements/{id}            agreement + covenants
    PUT  /agreements/{id}/covenants  analyst review: replace covenants with edited ones
    POST /agreements/{id}/runs       upload a loan tape -> borrowing base, checks, summary
    GET  /runs/{id}                  stored run
    GET  /runs/{id}/summary          one-page markdown summary
"""

from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session

from covenant_monitor import __version__, db
from covenant_monitor.config import get_settings
from covenant_monitor.extraction import extract_covenants
from covenant_monitor.extraction.pdf_reader import load_agreement
from covenant_monitor.models import Covenant
from covenant_monitor.service import monitor

app = FastAPI(title="Covenant Monitoring Agent", version=__version__)


def session_dep():
    s = db.get_session()
    try:
        yield s
    finally:
        s.close()


def _agreement_out(row: db.AgreementRow) -> dict:
    return {
        "id": row.id,
        "name": row.name,
        "filename": row.filename,
        "extraction_method": row.extraction_method,
        "covenants": [c.to_model().model_dump(mode="json") for c in row.covenants],
    }


@app.get("/health")
def health() -> dict:
    s = get_settings()
    return {"status": "ok", "version": __version__, "llm_available": s.llm_available,
            "llm_provider": s.llm_provider}


@app.post("/agreements")
async def upload_agreement(
    file: UploadFile = File(...),
    extraction: str = Form("auto"),
    s: Session = Depends(session_dep),
) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Upload a PDF credit agreement.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        path.write_bytes(await file.read())
        agreement = load_agreement(path)
    if extraction == "auto":
        extraction = "llm" if get_settings().llm_available else "rule"
    try:
        covs = extract_covenants(agreement, method=extraction)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
    row = db.save_agreement(s, agreement.name, file.filename or "", extraction, covs)
    return _agreement_out(row)


@app.get("/agreements")
def list_agreements(s: Session = Depends(session_dep)) -> list[dict]:
    return [{"id": r.id, "name": r.name, "covenants": len(r.covenants)}
            for r in s.query(db.AgreementRow).order_by(db.AgreementRow.id.desc())]


@app.get("/agreements/{agreement_id}")
def get_agreement(agreement_id: int, s: Session = Depends(session_dep)) -> dict:
    row = s.get(db.AgreementRow, agreement_id)
    if not row:
        raise HTTPException(404, "Agreement not found")
    return _agreement_out(row)


@app.put("/agreements/{agreement_id}/covenants")
def review_covenants(agreement_id: int, covenants: list[Covenant],
                     s: Session = Depends(session_dep)) -> dict:
    row = s.get(db.AgreementRow, agreement_id)
    if not row:
        raise HTTPException(404, "Agreement not found")
    for c in covenants:
        c.extracted_by = "human"  # analyst-reviewed rules take precedence
    return _agreement_out(db.replace_covenants(s, row, covenants))


@app.post("/agreements/{agreement_id}/runs")
async def create_run(
    agreement_id: int,
    tape: UploadFile = File(...),
    facility_outstanding: float = Form(...),
    as_of: date | None = Form(None),
    s: Session = Depends(session_dep),
) -> dict:
    row = s.get(db.AgreementRow, agreement_id)
    if not row:
        raise HTTPException(404, "Agreement not found")
    covs = [c.to_model() for c in row.covenants]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tape.csv"
        path.write_bytes(await tape.read())
        try:
            run, _ = monitor(covs, path, facility_outstanding, as_of, row.name)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    saved = db.save_run(s, row.id, run)
    return {"run_id": saved.id, **run.model_dump(mode="json")}


@app.get("/runs/{run_id}")
def get_run(run_id: int, s: Session = Depends(session_dep)) -> dict:
    row = s.get(db.RunRow, run_id)
    if not row:
        raise HTTPException(404, "Run not found")
    return {"run_id": row.id, **row.result}


@app.get("/runs/{run_id}/summary", response_class=PlainTextResponse)
def get_summary(run_id: int, s: Session = Depends(session_dep)) -> str:
    row = s.get(db.RunRow, run_id)
    if not row:
        raise HTTPException(404, "Run not found")
    return row.result.get("summary_markdown", "")
