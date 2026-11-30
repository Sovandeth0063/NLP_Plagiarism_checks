"""End-to-end tests for HybridPlagiarismDetector across exact, edited, paraphrased, and edge cases."""

import pytest

from config import THRESHOLDS
from src.engines.hybrid_detector import HybridPlagiarismDetector
from src.engines.semantic_engine import SemanticEngine
from src.ingestion.parser import parse_document_to_chunks
from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import MatchCategory


@pytest.fixture(scope="module")
def semantic_engine():
    return SemanticEngine()


@pytest.fixture(scope="module")
def detector(semantic_engine):
    prep = TextPreprocessor()
    docs = [
        (
            "nlp_notes.txt",
            "Cosine similarity treats each document as a vector of word weights and measures the angle between two vectors. "
            "The car is fast. "
            "Okapi BM25 introduces term frequency saturation so repeated keywords give diminishing returns.",
        ),
        (
            "ir_basics.txt",
            "An inverted index maps every unique term to a sorted list of document identifiers. "
            "MinHash estimates Jaccard similarity using compact random permutation signatures.",
        ),
    ]
    all_meta = []
    all_chunks = []
    for name, text in docs:
        meta, chunks = parse_document_to_chunks(name, text, prep)
        all_meta.append(meta)
        all_chunks.extend(chunks)

    return HybridPlagiarismDetector.build_from_chunks(
        chunks=all_chunks,
        documents=all_meta,
        preprocessor=prep,
        semantic_engine=semantic_engine,
        thresholds=THRESHOLDS,
    )


def test_exact_copy_detection(detector):
    query = "Cosine similarity treats each document as a vector of word weights and measures the angle between two vectors."
    report = detector.check_document(query)
    assert report.total_sentences == 1
    res = report.sentence_results[0]
    assert res.category == MatchCategory.EXACT
    assert res.jaccard_score >= 0.75
    assert res.lexical_score >= 0.85
    assert res.matched_source_name == "nlp_notes.txt"
    assert report.overall_plagiarism_percent == 100.0
    assert len(report.top_matched_sources) == 1


def test_lightly_edited_detection(detector):
    query = "Cosine similarity models each paper as a vector of word weights and computes the angle between two vectors."
    report = detector.check_document(query)
    res = report.sentence_results[0]
    assert res.category in {MatchCategory.EDITED, MatchCategory.EXACT}
    assert res.lexical_score >= 0.45
    assert res.semantic_score >= 0.75
    assert res.matched_source_name == "nlp_notes.txt"


def test_paraphrase_gap(detector):
    # Blueprint Section 4.3: "The car is fast." vs "The automobile is quick."
    query = "The automobile is quick."
    report = detector.check_document(query)
    res = report.sentence_results[0]
    assert res.jaccard_score < 0.2
    assert res.lexical_score < 0.2
    assert res.semantic_score >= 0.78
    assert res.category == MatchCategory.PARAPHRASED
    assert res.matched_source_name == "nlp_notes.txt"


def test_stopwords_only_and_oov_query(detector):
    for edge_input in ("the is and of", "xyzzyqwerty123"):
        report = detector.check_document(edge_input)
        res = report.sentence_results[0]
        assert res.category == MatchCategory.ORIGINAL
        assert res.jaccard_score == 0.0
        assert res.lexical_score == 0.0
        assert res.semantic_score == 0.0
        assert report.overall_plagiarism_percent == 0.0


def test_short_sentence_bypasses_shingling(detector):
    report = detector.check_document("Thank you.")
    res = report.sentence_results[0]
    assert res.jaccard_score == 0.0
    assert res.category == MatchCategory.ORIGINAL


def test_from_scratch_mode_in_detector(detector):
    query = "MinHash estimates Jaccard similarity using compact random permutation signatures."
    report = detector.check_document(query, use_scratch_tfidf=True)
    assert report.mode == "from_scratch"
    res = report.sentence_results[0]
    assert res.scratch_lexical_score is not None
    assert res.scratch_lexical_score >= 0.85
    assert res.category == MatchCategory.EXACT
