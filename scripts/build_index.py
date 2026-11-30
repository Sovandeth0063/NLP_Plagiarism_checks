"""CLI script to ingest data/corpus/ documents and persist all hybrid indexes."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CORPUS_DIR, INDEX_DIR
from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.ingestion.parser import ingest_corpus_directory
from src.ingestion.preprocessor import TextPreprocessor


def main() -> None:
    print(f"Ingesting reference corpus from: {CORPUS_DIR}")
    preprocessor = TextPreprocessor(use_stemming=True, remove_stopwords=True)
    documents, chunks = ingest_corpus_directory(CORPUS_DIR, preprocessor)
    if not documents or not chunks:
        raise RuntimeError(f"No valid reference documents found in {CORPUS_DIR}")

    print(f"Loaded {len(documents)} documents ({len(chunks)} sentence chunks). Building indexes...")
    detector = HybridPlagiarismDetector.build_from_chunks(
        chunks=chunks,
        documents=documents,
        preprocessor=preprocessor,
    )
    detector.save_indexes(INDEX_DIR)
    print(f"Successfully built and saved all indexes to: {INDEX_DIR}")
    for doc in documents:
        print(f"  - {doc.filename} ({doc.file_type}, {doc.num_sentences} sentences, {doc.word_count} words)")


if __name__ == "__main__":
    main()
