"""CLI script to evaluate Jaccard, TF-IDF, SBERT, and Hybrid VeriText on the labeled benchmark."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import BENCHMARK_FILE, INDEX_DIR
from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.evaluation.benchmark import evaluate_benchmark, format_comparison_table


def main() -> None:
    print(f"Loading persisted indexes from: {INDEX_DIR}")
    detector = HybridPlagiarismDetector.load_indexes(INDEX_DIR)
    print(f"Running benchmark on: {BENCHMARK_FILE}")
    results = evaluate_benchmark(detector, BENCHMARK_FILE)
    print()
    print(format_comparison_table(results))

    out_json = INDEX_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved detailed metrics to: {out_json}")


if __name__ == "__main__":
    main()
