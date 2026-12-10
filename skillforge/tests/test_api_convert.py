import base64
import io
from pathlib import Path
import json
import sqlite3
import zipfile

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("docx")

from api.config import Settings  # noqa: E402
from api.main import create_app  # noqa: E402
from src.latex.compiler import find_engine  # noqa: E402
from test_api import finished, setup  # noqa: E402,F401  (fixtures)
from test_latex_conversion import CHUNK0, CHUNK1, PNG, ScriptedClient, sample_docx  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
needs_engine = pytest.mark.skipif(find_engine()[1] is None, reason="no LaTeX engine installed")


@pytest.fixture
def convert_app(setup, tmp_path):
    settings, _, _ = setup
    settings = Settings(history_db=settings.history_db, registry=settings.registry, jobs_db=settings.jobs_db,
                        cache_dir=settings.cache_dir, catalogs=settings.catalogs,
                        conversions_dir=tmp_path / "conversions")
    clients = []

    def factory(model=None, judge_model=None, llm_judge=False, **kwargs):
        client = ScriptedClient([CHUNK1])            # hybrid: only the table/figure part needs the model
        clients.append((model, client))
        return client, None

    return settings, factory, clients


def body(path, **extra):
    return {"filename": "paper.docx", "document_base64": base64.b64encode(path.read_bytes()).decode(), **extra}


@needs_engine
def test_conversion_job_streams_progress_and_serves_outputs(convert_app, sample_docx):
    settings, factory, clients = convert_app
    with TestClient(create_app(settings, client_factory=factory)) as client:
        response = client.post("/conversions", json=body(sample_docx, format="ieee", authors=["Mehbur Rahman"],
                                                         model="qwen2.5-coder:14b", seed=42))
        assert response.status_code == 202, response.text
        job = finished(client, response.json()["job_id"])

        assert job["status"] == "completed", job
        result = job["result"]
        assert result["verdict"] == "PASS" and result["compiled"] and result["content_coverage"] == 1.0
        assert result["format"] == "ieee" and result["has_pdf"]
        assert r"\documentclass[conference]{IEEEtran}" in result["tex"]
        assert clients[0][0] == "qwen2.5-coder:14b"
        # The job keeps the settings needed to reopen it, not the uploaded file.
        assert job["request"] == {"filename": "paper.docx", "format": "ieee", "mode": "hybrid",
                                  "authors": ["Mehbur Rahman"], "model": "qwen2.5-coder:14b", "seed": 42,
                                  "max_attempts": None}
        assert result["budget_plan"] == [{"part": 2, "attempts": 2,
                                          "reason": "contains only 1 table, 1 figure: 2 attempts"}]
        assert result["mode"] == "hybrid" and result["rule_parts"] == [1] and result["model_calls"] == 1
        with sqlite3.connect(settings.jobs_db) as db:
            stored = db.execute("SELECT request_json FROM jobs").fetchone()[0]
        assert "document_base64" not in stored

        events = client.get(f"/jobs/{job['job_id']}/events").text
        assert "event: progress" in events and "compiling" in events

        cid = result["conversion_id"]
        pdf = client.get(f"/conversions/{cid}/main.pdf")
        assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
        assert pdf.content.startswith(b"%PDF")
        assert client.get(f"/conversions/{cid}/main.tex").text == result["tex"]
        archive = zipfile.ZipFile(io.BytesIO(client.get(f"/conversions/{cid}/download").content))
        assert sorted(archive.namelist()) == ["images/image1.png", "main.pdf", "main.tex", "report.json"]
        assert archive.read("images/image1.png") == PNG
        assert json.loads(archive.read("report.json"))["verdict"] == "PASS"


@pytest.mark.parametrize("payload, message", [
    ({"filename": "paper.docx", "document_base64": "not base64!"}, "not valid base64"),
    ({"filename": "paper.docx", "document_base64": base64.b64encode(b"%PDF-1.7 hello").decode()}, "not a Word"),
    ({"filename": "paper.docx", "document_base64": base64.b64encode(b"PK\x03\x04broken").decode()},
     "could not read"),
    ({"filename": "../paper.docx", "document_base64": "UEsDBA=="}, "filename"),
    ({"filename": "paper.pdf", "document_base64": "UEsDBA=="}, "not a PDF"),
    ({"filename": "paper.txt", "document_base64": "UEsDBA=="}, "filename"),
    ({"filename": "scan.pdf", "document_base64": "SCANNED"}, "no text layer"),
])
def test_invalid_uploads_are_rejected_before_queueing(convert_app, payload, message):
    settings, factory, clients = convert_app
    if payload["document_base64"] == "SCANNED":
        payload = {**payload, "document_base64": base64.b64encode(scanned_pdf()).decode()}
    with TestClient(create_app(settings, client_factory=factory)) as client:
        response = client.post("/conversions", json=payload)
        assert response.status_code == 422
        assert message in response.text
        assert client.get("/health").json()["jobs"] == {}
    assert clients == []
    assert not any(settings.conversions_dir.glob("*/source.*"))


def scanned_pdf():
    """A PDF page that is only a picture: no text layer to read."""
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), False)
    pixmap.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pixmap)
    return document.tobytes()


class BrokenWriter:
    """A model whose LaTeX never compiles: every part falls back to exact rules."""
    model = "fake-coder"

    def generate(self, prompt, system=None, temperature=0.2, **kwargs):
        return "\\badcmd"


@needs_engine
def test_a_pdf_conversion_rebuilds_and_verifies_equations_and_tables(convert_app):
    settings, _, _ = convert_app
    paper = ROOT / "examples" / "test_paper_math_tables_latex" / "main.pdf"

    def factory(model=None, judge_model=None, llm_judge=False, **kwargs):
        return BrokenWriter(), None

    with TestClient(create_app(settings, client_factory=factory)) as client:
        payload = {"filename": "paper.pdf", "document_base64": base64.b64encode(paper.read_bytes()).decode(),
                   "format": "ieee", "max_attempts": 1}
        response = client.post("/conversions", json=payload)
        assert response.status_code == 202, response.text
        job = finished(client, response.json()["job_id"])
        assert job["status"] == "completed", job
        result = job["result"]
        assert result["source_type"] == "pdf" and result["compiled"]
        assert result["equation_checks"] == {"equations": 4, "verified": 4, "repaired": 0, "unverified": []}
        tex = result["tex"]
        assert r"\lim_{n\to \infty}\left(1+\frac{1}{n}\right)" in tex
        assert r"\sum_{i=1}^{n}" in tex and r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}" in tex
        assert r"\multicolumn{2}" in tex and "Qwen 14B" in tex
        assert any(settings.conversions_dir.glob("*/source.pdf"))


def test_conversion_files_reject_unknown_and_unsafe_ids(convert_app):
    settings, factory, _ = convert_app
    with TestClient(create_app(settings, client_factory=factory)) as client:
        for cid in ("00000000-0000-0000-0000-000000000000", "..", "not-a-uuid", "..%2F..%2Fetc"):
            assert client.get(f"/conversions/{cid}/main.tex").status_code == 404
            assert client.get(f"/conversions/{cid}/download").status_code == 404
