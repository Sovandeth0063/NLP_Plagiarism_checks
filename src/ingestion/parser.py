"""Document parser supporting .txt, .pdf, and .docx ingestion into sentence chunks."""

import hashlib
import io
from pathlib import Path
from typing import List, Optional, Tuple

from docx import Document as DocxDocument
from pypdf import PdfReader

from config import SUPPORTED_EXTENSIONS
from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import ChunkRecord, DocumentMetadata


def _make_doc_id(filename: str) -> str:
    stem = Path(filename).stem.lower().replace(" ", "_")
    digest = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:6]
    return f"{stem}_{digest}"


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract raw UTF-8 text from .txt, .pdf, or .docx file bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}' for '{filename}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if ext == ".txt":
        return content.decode("utf-8", errors="replace")

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())

    # .docx
    doc = DocxDocument(io.BytesIO(content))
    parts: List[str] = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n\n".join(parts)


def extract_text_from_file(file_path: Path) -> str:
    """Extract raw text from a local .txt, .pdf, or .docx file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    return extract_text_from_bytes(path.name, path.read_bytes())


def parse_document_to_chunks(
    source_name: str,
    raw_text: str,
    preprocessor: TextPreprocessor,
    doc_id: Optional[str] = None,
    file_type: Optional[str] = None,
) -> Tuple[DocumentMetadata, List[ChunkRecord]]:
    """Split extracted text into sentence-level ChunkRecord objects with metadata."""
    resolved_doc_id = doc_id or _make_doc_id(source_name)
    resolved_ext = file_type or (Path(source_name).suffix.lower() or ".txt")
    sentences = preprocessor.split_sentences(raw_text)

    chunks: List[ChunkRecord] = []
    total_words = 0
    for idx, sent in enumerate(sentences):
        tokens = preprocessor.tokenize(sent)
        total_words += len(sent.split())
        chunks.append(
            ChunkRecord(
                chunk_id=f"{resolved_doc_id}_s{idx:04d}",
                doc_id=resolved_doc_id,
                source_name=source_name,
                sentence_index=idx,
                raw_text=sent,
                cleaned_tokens=tokens,
            )
        )

    metadata = DocumentMetadata(
        doc_id=resolved_doc_id,
        filename=source_name,
        file_type=resolved_ext,
        num_sentences=len(chunks),
        word_count=total_words,
    )
    return metadata, chunks


def ingest_corpus_directory(
    corpus_dir: Path,
    preprocessor: TextPreprocessor,
) -> Tuple[List[DocumentMetadata], List[ChunkRecord]]:
    """Ingest all supported reference documents inside corpus_dir."""
    corpus_path = Path(corpus_dir)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_path}")

    files = sorted(
        p for p in corpus_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    all_docs: List[DocumentMetadata] = []
    all_chunks: List[ChunkRecord] = []
    for file_path in files:
        raw_text = extract_text_from_file(file_path)
        doc_meta, chunks = parse_document_to_chunks(
            source_name=file_path.name,
            raw_text=raw_text,
            preprocessor=preprocessor,
            file_type=file_path.suffix.lower(),
        )
        all_docs.append(doc_meta)
        all_chunks.extend(chunks)

    return all_docs, all_chunks
