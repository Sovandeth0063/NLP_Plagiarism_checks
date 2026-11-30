"""Tests for multi-format document ingestion (.txt, .pdf, .docx) and FastAPI endpoints."""

from fastapi.testclient import TestClient
from docx import Document as DocxDocument

from app.api import app
from src.ingestion.parser import extract_text_from_file, parse_document_to_chunks
from src.ingestion.preprocessor import TextPreprocessor


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid single-page PDF containing text without external PDF-writer packages."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def test_extract_txt_docx_and_pdf(tmp_path):
    prep = TextPreprocessor()

    # .txt
    txt_file = tmp_path / "sample.txt"
    txt_file.write_text("First sentence here. Second sentence follows.", encoding="utf-8")
    _, txt_chunks = parse_document_to_chunks("sample.txt", extract_text_from_file(txt_file), prep)
    assert len(txt_chunks) == 2

    # .docx
    docx_file = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_paragraph("Hybrid search combines keyword matching with dense embeddings.")
    doc.add_paragraph("Reciprocal Rank Fusion merges ranked candidate lists.")
    doc.save(docx_file)
    _, docx_chunks = parse_document_to_chunks("sample.docx", extract_text_from_file(docx_file), prep)
    assert len(docx_chunks) == 2
    assert "Hybrid search" in docx_chunks[0].raw_text

    # .pdf
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(_build_minimal_pdf("Sentence-BERT encodes text into dense semantic vectors."))
    _, pdf_chunks = parse_document_to_chunks("sample.pdf", extract_text_from_file(pdf_file), prep)
    assert len(pdf_chunks) == 1
    assert "Sentence-BERT" in pdf_chunks[0].raw_text


def test_fastapi_health_corpus_and_check():
    with TestClient(app) as client:
        health_resp = client.get("/api/v1/health")
        assert health_resp.status_code == 200
        hdata = health_resp.json()
        assert hdata["status"] == "ok"
        assert hdata["corpus_docs"] >= 1
        assert hdata["total_chunks"] >= 1

        list_resp = client.get("/api/v1/corpus/list")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == hdata["corpus_docs"]

        check_resp = client.post(
            "/api/v1/check",
            json={
                "text": "Cosine similarity treats each document as a vector of word weights and measures the angle between two vectors.",
                "top_k": 10,
            },
        )
        assert check_resp.status_code == 200
        rdata = check_resp.json()
        assert rdata["total_sentences"] == 1
        assert rdata["sentence_results"][0]["category"] == "exact_copy"

        file_resp = client.post(
            "/api/v1/check",
            files={"file": ("suspect.txt", b"xyzzyqwerty123 unknown nonsense token.", "text/plain")},
            data={"top_k": "5"},
        )
        assert file_resp.status_code == 200
        assert file_resp.json()["sentence_results"][0]["category"] == "original"
