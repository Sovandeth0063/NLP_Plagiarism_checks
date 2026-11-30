"""Benchmark evaluation package comparing Jaccard, TF-IDF, SBERT, and Hybrid detection."""

from src.evaluation.benchmark import MethodMetrics, evaluate_benchmark, format_comparison_table

__all__ = ["MethodMetrics", "evaluate_benchmark", "format_comparison_table"]
