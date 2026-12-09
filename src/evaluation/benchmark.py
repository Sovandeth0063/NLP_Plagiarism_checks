"""Empirical benchmark evaluation comparing Jaccard, TF-IDF, SBERT, and Hybrid VeriText."""

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.schemas import MatchCategory


@dataclass
class MethodMetrics:
    method: str
    exact_recall: float
    edited_recall: float
    paraphrase_recall: float
    overall_recall: float
    false_positive_rate: float
    precision: float
    macro_f1: float
    precision_at_3: float
    hit_at_3: float


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _compute_binary_macro_f1(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    f1s: List[float] = []
    for target in (True, False):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt is target and yp is target)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt is not target and yp is target)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt is target and yp is not target)
        p = _safe_div(tp, tp + fp)
        r = _safe_div(tp, tp + fn)
        f1s.append(_safe_div(2 * p * r, p + r))
    return sum(f1s) / len(f1s)


def _compute_metrics_from_predictions(
    method_name: str,
    cases: List[dict],
    predictions: List[bool],
    top3_sources_per_case: List[List[str]],
) -> MethodMetrics:
    y_true = [c["ground_truth_category"] != MatchCategory.ORIGINAL.value for c in cases]

    def category_recall(cat_val: str) -> float:
        idxs = [i for i, c in enumerate(cases) if c["ground_truth_category"] == cat_val]
        if not idxs:
            return 0.0
        hits = sum(1 for i in idxs if predictions[i])
        return hits / len(idxs)

    orig_idxs = [i for i, c in enumerate(cases) if c["ground_truth_category"] == MatchCategory.ORIGINAL.value]
    fp_orig = sum(1 for i in orig_idxs if predictions[i])
    fpr = _safe_div(fp_orig, len(orig_idxs))

    tp = sum(1 for yt, yp in zip(y_true, predictions) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, predictions) if (not yt) and yp)
    fn = sum(1 for yt, yp in zip(y_true, predictions) if yt and (not yp))

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    macro_f1 = _compute_binary_macro_f1(y_true, predictions)

    # Retrieval quality: Precision@3 & Hit@3 on plagiarized cases with expected_source
    p3_scores: List[float] = []
    h3_scores: List[float] = []
    for case, top3_srcs in zip(cases, top3_sources_per_case):
        expected = case.get("expected_source")
        if case["ground_truth_category"] != MatchCategory.ORIGINAL.value and expected:
            hits_in_3 = sum(1 for src in top3_srcs[:3] if src == expected)
            p3_scores.append(hits_in_3 / 3.0)
            h3_scores.append(1.0 if hits_in_3 > 0 else 0.0)

    return MethodMetrics(
        method=method_name,
        exact_recall=round(category_recall(MatchCategory.EXACT.value), 4),
        edited_recall=round(category_recall(MatchCategory.EDITED.value), 4),
        paraphrase_recall=round(category_recall(MatchCategory.PARAPHRASED.value), 4),
        overall_recall=round(recall, 4),
        false_positive_rate=round(fpr, 4),
        precision=round(precision, 4),
        macro_f1=round(macro_f1, 4),
        precision_at_3=round(_safe_div(sum(p3_scores), len(p3_scores)), 4),
        hit_at_3=round(_safe_div(sum(h3_scores), len(h3_scores)), 4),
    )


def evaluate_benchmark(
    detector: HybridPlagiarismDetector,
    benchmark_path: Path,
    jaccard_cutoff: float = 0.35,
    tfidf_cutoff: float = 0.42,
    sbert_cutoff: float = 0.67,
) -> Dict:
    """Run comparative benchmark across Jaccard, TF-IDF, SBERT, and Hybrid VeriText."""
    cases: List[dict] = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    chunks = detector.chunks

    jac_preds, jac_top3 = [], []
    tfidf_preds, tfidf_top3 = [], []
    sbert_preds, sbert_top3 = [], []
    hybrid_preds, hybrid_top3 = [], []
    hybrid_4class_preds: List[str] = []

    chunk_shingles = [detector.lsh.make_shingles(c.cleaned_tokens) for c in chunks]

    for case in cases:
        text = case["text"]
        tokens = detector.preprocessor.tokenize(text)
        q_shingles = detector.lsh.make_shingles(tokens)

        # 1. Standalone Shingling + Jaccard
        j_scored = sorted(
            [
                (i, detector.lsh.jaccard(q_shingles, c_sh))
                for i, c_sh in enumerate(chunk_shingles)
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        max_j = j_scored[0][1] if j_scored else 0.0
        jac_preds.append(max_j >= jaccard_cutoff)
        jac_top3.append([chunks[i].source_name for i, sc in j_scored[:3] if sc > 0])

        # 2. Standalone TF-IDF + Cosine
        t_scored = detector.lexical.top_k_tfidf(text, k=3)
        max_t = t_scored[0][1] if t_scored else 0.0
        tfidf_preds.append(max_t >= tfidf_cutoff)
        tfidf_top3.append([chunks[i].source_name for i, _ in t_scored[:3]])

        # 3. Standalone SBERT + Cosine
        s_scored = detector.semantic.query_top_k(text, k=3)
        max_s = s_scored[0][1] if s_scored else 0.0
        sbert_preds.append(max_s >= sbert_cutoff)
        sbert_top3.append([chunks[i].source_name for i, _ in s_scored[:3]])

        # 4. Hybrid VeriText
        report = detector.check_document(text, top_k=10)
        res = report.sentence_results[0] if report.sentence_results else None
        pred_cat = res.category.value if res else MatchCategory.ORIGINAL.value
        hybrid_4class_preds.append(pred_cat)
        hybrid_preds.append(pred_cat != MatchCategory.ORIGINAL.value)

        # For Hybrid top-3 retrieval, combine candidate ranks via max(s_jac, s_lex, s_sem)
        lsh_ids = detector.lsh.query_candidates(tokens)
        lsh_idx = {detector.id_to_idx[cid] for cid in lsh_ids if cid in detector.id_to_idx}
        bm25_idx = set(detector.lexical.top_k_bm25(tokens, k=10))
        sem_hits = dict(detector.semantic.query_top_k(text, k=10))
        cand_idx = sorted(lsh_idx | bm25_idx | set(sem_hits.keys()))
        lex_scores = detector.lexical.score_tfidf(text, cand_idx)
        missing_sem = [i for i in cand_idx if i not in sem_hits]
        if missing_sem:
            sem_hits.update(detector.semantic.score_candidates(text, missing_sem))
        hyb_ranked = sorted(
            [
                (
                    i,
                    max(
                        detector.lsh.jaccard(q_shingles, chunk_shingles[i]),
                        lex_scores.get(i, 0.0),
                        sem_hits.get(i, 0.0),
                    ),
                )
                for i in cand_idx
            ],
            key=lambda x: x[1],
            reverse=True,
        )
        hybrid_top3.append([chunks[i].source_name for i, _ in hyb_ranked[:3]])

    methods = [
        _compute_metrics_from_predictions("Shingling + Jaccard", cases, jac_preds, jac_top3),
        _compute_metrics_from_predictions("TF-IDF + Cosine", cases, tfidf_preds, tfidf_top3),
        _compute_metrics_from_predictions("SBERT Embeddings Only", cases, sbert_preds, sbert_top3),
        _compute_metrics_from_predictions("Hybrid (VeriText)", cases, hybrid_preds, hybrid_top3),
    ]

    # 4-class accuracy & macro F1 for Hybrid
    cats = [c.value for c in MatchCategory]
    y_true_4 = [c["ground_truth_category"] for c in cases]
    four_class_f1s = []
    for cat in cats:
        tp = sum(1 for yt, yp in zip(y_true_4, hybrid_4class_preds) if yt == cat and yp == cat)
        fp = sum(1 for yt, yp in zip(y_true_4, hybrid_4class_preds) if yt != cat and yp == cat)
        fn = sum(1 for yt, yp in zip(y_true_4, hybrid_4class_preds) if yt == cat and yp != cat)
        p = _safe_div(tp, tp + fp)
        r = _safe_div(tp, tp + fn)
        four_class_f1s.append(_safe_div(2 * p * r, p + r))

    four_class_accuracy = _safe_div(
        sum(1 for yt, yp in zip(y_true_4, hybrid_4class_preds) if yt == yp),
        len(cases),
    )

    return {
        "total_cases": len(cases),
        "methods": [asdict(m) for m in methods],
        "hybrid_4class_accuracy": round(four_class_accuracy, 4),
        "hybrid_4class_macro_f1": round(sum(four_class_f1s) / len(four_class_f1s), 4),
    }


def format_comparison_table(results: Dict) -> str:
    """Format benchmark comparison dict as an aligned Markdown/ASCII table."""
    lines = [
        f"Benchmark Evaluation ({results['total_cases']} labeled sentences)",
        "=" * 108,
        f"{'Method':<23} | {'Exact':>6} | {'Edited':>6} | {'Paraph':>6} | {'FPR':>6} | {'Prec':>6} | {'Recall':>6} | {'MacroF1':>7} | {'P@3':>6} | {'Hit@3':>6}",
        "-" * 108,
    ]
    for m in results["methods"]:
        lines.append(
            f"{m['method']:<23} | "
            f"{m['exact_recall']*100:5.1f}% | "
            f"{m['edited_recall']*100:5.1f}% | "
            f"{m['paraphrase_recall']*100:5.1f}% | "
            f"{m['false_positive_rate']*100:5.1f}% | "
            f"{m['precision']*100:5.1f}% | "
            f"{m['overall_recall']*100:5.1f}% | "
            f"{m['macro_f1']*100:6.1f}% | "
            f"{m['precision_at_3']*100:5.1f}% | "
            f"{m['hit_at_3']*100:5.1f}%"
        )
    lines.append("=" * 108)
    lines.append(
        f"Hybrid 4-Class Exact Category Accuracy: {results['hybrid_4class_accuracy']*100:.1f}% | "
        f"4-Class Macro F1: {results['hybrid_4class_macro_f1']*100:.1f}%"
    )
    return "\n".join(lines)


def benchmark_custom_texts(
    detector: HybridPlagiarismDetector,
    suspect_text: str,
    jaccard_cutoff: float = 0.35,
    tfidf_cutoff: float = 0.42,
    sbert_cutoff: float = 0.67,
) -> Dict:
    """Compare Jaccard, TF-IDF, SBERT, and Hybrid VeriText on any user-supplied text."""
    sentences = detector.preprocessor.split_sentences(suspect_text)
    chunks = detector.chunks
    chunk_shingles = [detector.lsh.make_shingles(c.cleaned_tokens) for c in chunks]
    total_words = sum(len(s.split()) for s in sentences)

    per_sentence: List[Dict] = []

    # 1. Shingling + Jaccard
    t0 = time.perf_counter()
    jac_scores, jac_flags = [], []
    for sent in sentences:
        tokens = detector.preprocessor.tokenize(sent)
        q_shingles = detector.lsh.make_shingles(tokens)
        max_j = max((detector.lsh.jaccard(q_shingles, c_sh) for c_sh in chunk_shingles), default=0.0)
        jac_scores.append(max_j)
        jac_flags.append(len(sent.split()) >= detector.min_sentence_words and max_j >= jaccard_cutoff)
    jac_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 2. TF-IDF + Cosine
    t0 = time.perf_counter()
    tfidf_scores, tfidf_flags = [], []
    for sent in sentences:
        t_scored = detector.lexical.top_k_tfidf(sent, k=1)
        max_t = t_scored[0][1] if t_scored else 0.0
        tfidf_scores.append(max_t)
        tfidf_flags.append(len(sent.split()) >= detector.min_sentence_words and max_t >= tfidf_cutoff)
    tfidf_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 3. SBERT Embeddings Only
    t0 = time.perf_counter()
    sbert_scores, sbert_flags = [], []
    for sent in sentences:
        s_scored = detector.semantic.query_top_k(sent, k=1)
        max_s = s_scored[0][1] if s_scored else 0.0
        sbert_scores.append(max_s)
        sbert_flags.append(len(sent.split()) >= detector.min_sentence_words and max_s >= sbert_cutoff)
    sbert_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 4. Hybrid (VeriText)
    t0 = time.perf_counter()
    report = detector.check_document(suspect_text, top_k=10)
    hyb_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    hyb_flags = [r.category != MatchCategory.ORIGINAL for r in report.sentence_results]
    hyb_scores = [max(r.jaccard_score, r.lexical_score, r.semantic_score) for r in report.sentence_results]

    def _summarize(name: str, flags: List[bool], scores: List[float], ms: float) -> Dict:
        flagged_sents = sum(1 for f in flags if f)
        flagged_words = sum(len(s.split()) for s, f in zip(sentences, flags) if f)
        pct = round(_safe_div(flagged_words * 100.0, total_words), 1)
        avg_score = round(_safe_div(sum(scores), len(scores)), 3)
        return {
            "method": name,
            "flagged_sentences": flagged_sents,
            "total_sentences": len(sentences),
            "similarity_percent": pct,
            "avg_score": avg_score,
            "latency_ms": ms,
        }

    for i, sent in enumerate(sentences):
        hyb_cat = (
            report.sentence_results[i].category.value
            if i < len(report.sentence_results)
            else MatchCategory.ORIGINAL.value
        )
        per_sentence.append(
            {
                "Sentence": f"S{i + 1}",
                "Text": sent,
                "Jaccard": round(jac_scores[i], 2),
                "TF-IDF": round(tfidf_scores[i], 2),
                "SBERT": round(sbert_scores[i], 2),
                "Jaccard Flag": "Yes" if jac_flags[i] else "No",
                "TF-IDF Flag": "Yes" if tfidf_flags[i] else "No",
                "SBERT Flag": "Yes" if sbert_flags[i] else "No",
                "Hybrid Category": hyb_cat,
            }
        )

    return {
        "total_sentences": len(sentences),
        "total_words": total_words,
        "methods": [
            _summarize("Shingling + Jaccard", jac_flags, jac_scores, jac_ms),
            _summarize("TF-IDF + Cosine", tfidf_flags, tfidf_scores, tfidf_ms),
            _summarize("SBERT Embeddings Only", sbert_flags, sbert_scores, sbert_ms),
            _summarize("Hybrid (VeriText)", hyb_flags, hyb_scores, hyb_ms),
        ],
        "per_sentence": per_sentence,
    }
