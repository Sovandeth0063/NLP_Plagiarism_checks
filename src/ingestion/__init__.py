"""Ingestion package for document parsing and text preprocessing."""

from src.ingestion.parser import (
    extract_text_from_bytes,
    extract_text_from_file,
    ingest_corpus_directory,
    parse_document_to_chunks,
)
from src.ingestion.preprocessor import STOPWORDS, TextPreprocessor

__all__ = [
    "STOPWORDS",
    "TextPreprocessor",
    "extract_text_from_bytes",
    "extract_text_from_file",
    "ingest_corpus_directory",
    "parse_document_to_chunks",
]
