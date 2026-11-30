"""FastAPI REST backend for VeriText Hybrid Plagiarism & Paraphrase Detection."""

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from config import CORPUS_DIR, EMBEDDING_MODEL, INDEX_DIR, SUPPORTED_EXTENSIONS, TOP_K_CANDIDATES
from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.engines.semantic_engine import SemanticEngine
from src.ingestion.parser import extract_text_from_bytes, ingest_corpus_directory
from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import CheckRequest, PlagiarismReport


class AppState:
    detector: Optional[HybridPlagiarismDetector] = None
    semantic_engine: Optional[SemanticEngine] = None


state = AppState()


def _get_or_init_detector() -> HybridPlagiarismDetector:
    if state.detector is not None:
        return state.detector

    if state.semantic_engine is None:
        state.semantic_engine = SemanticEngine(model_name=EMBEDDING_MODEL)

    if (INDEX_DIR / "metadata.json").exists():
        state.detector = HybridPlagiarismDetector.load_indexes(
            INDEX_DIR,
            semantic_engine=state.semantic_engine,
        )
    else:
        prep = TextPreprocessor()
        docs, chunks = ingest_corpus_directory(CORPUS_DIR, prep)
        state.detector = HybridPlagiarismDetector.build_from_chunks(
            chunks=chunks,
            documents=docs,
            preprocessor=prep,
            semantic_engine=state.semantic_engine,
        )
        if chunks:
            state.detector.save_indexes(INDEX_DIR)
    return state.detector


def _rebuild_corpus_indexes() -> HybridPlagiarismDetector:
    if state.semantic_engine is None:
        state.semantic_engine = SemanticEngine(model_name=EMBEDDING_MODEL)
    prep = TextPreprocessor()
    docs, chunks = ingest_corpus_directory(CORPUS_DIR, prep)
    detector = HybridPlagiarismDetector.build_from_chunks(
        chunks=chunks,
        documents=docs,
        preprocessor=prep,
        semantic_engine=state.semantic_engine,
    )
    detector.save_indexes(INDEX_DIR)
    state.detector = detector
    return detector


@asynccontextmanager
async def lifespan(_: FastAPI):
    _get_or_init_detector()
    yield


app = FastAPI(
    title="VeriText Hybrid Plagiarism & Paraphrase Detector API",
    description="Three-stage Hybrid IR plagiarism detection (Shingling/MinHash LSH + TF-IDF/BM25 + Sentence-BERT/FAISS).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health() -> Dict:
    detector = _get_or_init_detector()
    return {
        "status": "ok",
        "corpus_docs": len(detector.documents),
        "total_chunks": len(detector.chunks),
        "embedding_model": detector.semantic.model_name,
    }


@app.get("/api/v1/corpus/list")
def list_corpus():
    detector = _get_or_init_detector()
    return [d.model_dump() for d in detector.documents]


@app.post("/api/v1/corpus/upload")
async def upload_corpus_document(file: UploadFile = File(...)) -> Dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    safe_name = Path(file.filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Validate extraction before saving into corpus
    try:
        extracted = extract_text_from_bytes(safe_name, content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {exc}") from exc

    if not extracted.strip():
        raise HTTPException(status_code=400, detail="No readable text found in document.")

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = CORPUS_DIR / safe_name
    target_path.write_bytes(content)

    detector = _rebuild_corpus_indexes()
    doc_meta = next((d for d in detector.documents if d.filename == safe_name), None)
    return {
        "doc_id": doc_meta.doc_id if doc_meta else safe_name,
        "filename": safe_name,
        "chunk_count": doc_meta.num_sentences if doc_meta else 0,
        "index_status": "rebuilt",
        "total_corpus_docs": len(detector.documents),
        "total_chunks": len(detector.chunks),
    }


@app.delete("/api/v1/corpus/{doc_id}")
def delete_corpus_document(doc_id: str) -> Dict:
    detector = _get_or_init_detector()
    target = next((d for d in detector.documents if d.doc_id == doc_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    file_path = CORPUS_DIR / target.filename
    if file_path.exists():
        file_path.unlink()

    rebuilt = _rebuild_corpus_indexes()
    return {
        "deleted_doc_id": doc_id,
        "filename": target.filename,
        "index_status": "rebuilt",
        "total_corpus_docs": len(rebuilt.documents),
        "total_chunks": len(rebuilt.chunks),
    }


@app.post("/api/v1/check", response_model=PlagiarismReport)
async def check_plagiarism(request: Request) -> PlagiarismReport:
    """Run hybrid plagiarism detection from JSON payload or multipart file upload."""
    detector = _get_or_init_detector()
    content_type = request.headers.get("content-type", "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        raw_text = form.get("text")
        top_k = int(form.get("top_k", TOP_K_CANDIDATES))
        use_scratch = str(form.get("use_scratch_tfidf", "false")).lower() == "true"
        thresholds_raw = form.get("thresholds")
        thresholds = json.loads(thresholds_raw) if thresholds_raw else None

        if upload is not None and hasattr(upload, "read"):
            file_bytes = await upload.read()
            filename = getattr(upload, "filename", "suspect.txt") or "suspect.txt"
            try:
                text = extract_text_from_bytes(filename, file_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        elif isinstance(raw_text, str) and raw_text.strip():
            text = raw_text
        else:
            raise HTTPException(status_code=400, detail="Provide 'file' or 'text' in form data.")
    else:
        try:
            body = await request.json()
            req = CheckRequest.model_validate(body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid request payload: {exc}") from exc
        text = req.text
        top_k = req.top_k
        thresholds = req.thresholds
        use_scratch = req.use_scratch_tfidf

    if not text.strip():
        raise HTTPException(status_code=400, detail="Input text contains no readable content.")

    return detector.check_document(
        suspect_text=text,
        top_k=top_k,
        thresholds=thresholds,
        use_scratch_tfidf=use_scratch,
    )


@app.post("/api/v1/check/file", response_model=PlagiarismReport)
async def check_plagiarism_file(
    file: UploadFile = File(...),
    top_k: int = TOP_K_CANDIDATES,
    use_scratch_tfidf: bool = False,
) -> PlagiarismReport:
    """Typed file-upload endpoint for OpenAPI/Swagger UI."""
    detector = _get_or_init_detector()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    content = await file.read()
    try:
        text = extract_text_from_bytes(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not text.strip():
        raise HTTPException(status_code=400, detail="No readable text extracted from uploaded file.")

    return detector.check_document(
        suspect_text=text,
        top_k=top_k,
        use_scratch_tfidf=use_scratch_tfidf,
    )
