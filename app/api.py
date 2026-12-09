"""Dynamic FastAPI REST backend for VeriText Hybrid Plagiarism & Paraphrase Detection."""

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from config import EMBEDDING_MODEL, TOP_K_CANDIDATES
from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.engines.semantic_engine import SemanticEngine
from src.evaluation.benchmark import benchmark_custom_texts
from src.ingestion.parser import extract_text_from_bytes
from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import CompareRequest, PlagiarismReport


class AppState:
    semantic_engine: Optional[SemanticEngine] = None
    preprocessor: Optional[TextPreprocessor] = None


state = AppState()


def _get_engines() -> tuple[SemanticEngine, TextPreprocessor]:
    if state.semantic_engine is None:
        state.semantic_engine = SemanticEngine(model_name=EMBEDDING_MODEL)
    if state.preprocessor is None:
        state.preprocessor = TextPreprocessor()
    return state.semantic_engine, state.preprocessor


@asynccontextmanager
async def lifespan(_: FastAPI):
    _get_engines()
    yield


app = FastAPI(
    title="VeriText Dynamic Plagiarism & Paraphrase Detector API",
    description="Dynamic two-text Hybrid IR plagiarism detection (MinHash LSH + BM25/TF-IDF + Sentence-BERT).",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v2/health")
def health() -> Dict:
    semantic, _ = _get_engines()
    return {
        "status": "ok",
        "mode": "dynamic",
        "embedding_model": semantic.model_name,
    }


async def _parse_pair_request(request: Request) -> tuple[str, str, str, int, Optional[Dict[str, float]], bool]:
    content_type = request.headers.get("content-type", "").lower()
    if "multipart/form-data" in content_type:
        form = await request.form()
        src_file = form.get("source_file")
        sus_file = form.get("suspect_file")
        src_text = form.get("source_text")
        sus_text = form.get("suspect_text")
        top_k = int(form.get("top_k", TOP_K_CANDIDATES))
        use_scratch = str(form.get("use_scratch_tfidf", "false")).lower() == "true"
        thresholds_raw = form.get("thresholds")
        thresholds = json.loads(thresholds_raw) if thresholds_raw else None

        source_label = "Original Source Text"
        if src_file is not None and hasattr(src_file, "read"):
            source_label = getattr(src_file, "filename", source_label) or source_label
            try:
                source_str = extract_text_from_bytes(source_label, await src_file.read())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        elif isinstance(src_text, str) and src_text.strip():
            source_str = src_text
        else:
            raise HTTPException(status_code=400, detail="Provide 'source_file' or 'source_text'.")

        if sus_file is not None and hasattr(sus_file, "read"):
            sus_name = getattr(sus_file, "filename", "suspect.txt") or "suspect.txt"
            try:
                suspect_str = extract_text_from_bytes(sus_name, await sus_file.read())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        elif isinstance(sus_text, str) and sus_text.strip():
            suspect_str = sus_text
        else:
            raise HTTPException(status_code=400, detail="Provide 'suspect_file' or 'suspect_text'.")

        return source_str, suspect_str, source_label, top_k, thresholds, use_scratch

    try:
        body = await request.json()
        req = CompareRequest.model_validate(body)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid request payload: {exc}") from exc
    return req.source_text, req.suspect_text, req.source_label, req.top_k, req.thresholds, req.use_scratch_tfidf


@app.post("/api/v2/compare", response_model=PlagiarismReport)
async def compare_texts(request: Request) -> PlagiarismReport:
    """Dynamically compare suspect_text against source_text (JSON or multipart file upload)."""
    semantic, prep = _get_engines()
    source_str, suspect_str, source_label, top_k, thresholds, use_scratch = await _parse_pair_request(request)

    if not source_str.strip() or not suspect_str.strip():
        raise HTTPException(status_code=400, detail="Both source and suspect texts must contain readable content.")

    detector = HybridPlagiarismDetector.build_from_source_text(
        source_text=source_str,
        source_label=source_label,
        preprocessor=prep,
        shared_semantic=semantic,
        thresholds=thresholds,
    )
    return detector.check_document(
        suspect_text=suspect_str,
        top_k=top_k,
        thresholds=thresholds,
        use_scratch_tfidf=use_scratch,
    )


@app.post("/api/v2/benchmark")
async def run_dynamic_benchmark(request: Request) -> Dict:
    """Benchmark Jaccard, TF-IDF, SBERT, and Hybrid on user-supplied source and suspect inputs."""
    semantic, prep = _get_engines()
    source_str, suspect_str, source_label, _, thresholds, _ = await _parse_pair_request(request)

    if not source_str.strip() or not suspect_str.strip():
        raise HTTPException(status_code=400, detail="Both source and suspect texts must contain readable content.")

    detector = HybridPlagiarismDetector.build_from_source_text(
        source_text=source_str,
        source_label=source_label,
        preprocessor=prep,
        shared_semantic=semantic,
        thresholds=thresholds,
    )
    return benchmark_custom_texts(detector=detector, suspect_text=suspect_str)
