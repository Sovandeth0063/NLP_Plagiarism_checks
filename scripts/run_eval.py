"""CLI script to dynamically benchmark the 3 demo pairs in data/samples/."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import EMBEDDING_MODEL, SAMPLES_DIR
from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.engines.semantic_engine import SemanticEngine
from src.evaluation.benchmark import benchmark_custom_texts
from src.ingestion.preprocessor import TextPreprocessor

DEMO_FILES = [
    ("1. Short Pair", "1_short_original.txt", "1_short_paraphrased.txt"),
    ("2. Long Pair", "2_long_original.txt", "2_long_paraphrased.txt"),
    ("3. Long & Complex Pair", "3_long_complex_original.txt", "3_long_complex_paraphrased.txt"),
]


def main() -> None:
    semantic = SemanticEngine(model_name=EMBEDDING_MODEL)
    prep = TextPreprocessor()

    for label, src_name, sus_name in DEMO_FILES:
        src_text = (SAMPLES_DIR / src_name).read_text(encoding="utf-8")
        sus_text = (SAMPLES_DIR / sus_name).read_text(encoding="utf-8")

        detector = HybridPlagiarismDetector.build_from_source_text(
            source_text=src_text,
            source_label=src_name,
            preprocessor=prep,
            shared_semantic=semantic,
        )
        res = benchmark_custom_texts(detector, sus_text)

        print(f"\n=== {label}: {src_name} vs {sus_name} ({res['total_sentences']} sentences, {res['total_words']} words) ===")
        for m in res["methods"]:
            print(
                f"  {m['method']:<23} | Flagged: {m['flagged_sentences']:>2}/{m['total_sentences']:<2} "
                f"| Similarity: {m['similarity_percent']:5.1f}% | Avg: {m['avg_score']:.3f} | {m['latency_ms']} ms"
            )


if __name__ == "__main__":
    main()
