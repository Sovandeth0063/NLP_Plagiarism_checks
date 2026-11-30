"""Central configuration for VeriText Hybrid Plagiarism & Paraphrase Detection System."""

from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
SAMPLES_DIR = DATA_DIR / "samples"
INDEX_DIR = DATA_DIR / "index_store"
BENCHMARK_FILE = DATA_DIR / "benchmark" / "labeled_dataset.json"
HF_CACHE_DIR = BASE_DIR / ".hf_cache"

# Retrieval & NLP settings
SHINGLE_K = 3
DOC_SHINGLE_K = 5
MINHASH_NUM_PERM = 128
MINHASH_SEED = 42
LSH_THRESHOLD = 0.35
TOP_K_CANDIDATES = 10
MIN_SENTENCE_WORDS = 4
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Classification thresholds (calibrated on labeled benchmark)
THRESHOLDS: Dict[str, float] = {
    "exact_jaccard": 0.75,
    "exact_lexical": 0.85,
    "edited_lexical_min": 0.42,
    "edited_semantic_min": 0.72,
    "paraphrase_semantic_min": 0.67,
}

# Supported document extensions
SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}
