"""Detection engines for VeriText."""

from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.engines.lexical_engine import LexicalEngine, TfidfFromScratch, cosine_from_scratch
from src.engines.semantic_engine import SemanticEngine
from src.engines.shingling_lsh import ShinglingLSHEngine

__all__ = [
    "HybridPlagiarismDetector",
    "LexicalEngine",
    "SemanticEngine",
    "ShinglingLSHEngine",
    "TfidfFromScratch",
    "cosine_from_scratch",
]
