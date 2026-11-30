"""Unit tests for pure-Python TF-IDF/cosine (FR-09) and LexicalEngine edge cases."""

import math
import pytest

from src.engines.lexical_engine import LexicalEngine, TfidfFromScratch, cosine_from_scratch
from src.ingestion.preprocessor import TextPreprocessor


def test_cosine_from_scratch_worked_example():
    # Lesson 5 Slide 9 worked example: A = (2, 1, 0), B = (1, 1, 2), C = (4, 2, 0)
    a = {"search": 2.0, "engine": 1.0}
    b = {"search": 1.0, "engine": 1.0, "index": 2.0}
    c = {"search": 4.0, "engine": 2.0}

    expected_ab = 3.0 / (math.sqrt(5.0) * math.sqrt(6.0))
    assert cosine_from_scratch(a, b) == pytest.approx(expected_ab, abs=1e-6)
    assert cosine_from_scratch(a, c) == pytest.approx(1.0, abs=1e-6)


def test_cosine_from_scratch_zero_vectors():
    assert cosine_from_scratch({}, {"search": 1.0}) == 0.0
    assert cosine_from_scratch({"search": 0.0}, {"search": 2.0}) == 0.0
    assert cosine_from_scratch({}, {}) == 0.0


def test_tfidf_from_scratch_stopwords_and_oov():
    prep = TextPreprocessor()
    docs = [
        prep.tokenize("Search engines build inverted indexes for ranking."),
        prep.tokenize("Cosine similarity measures the angle between vectors."),
    ]
    scratch = TfidfFromScratch(smooth_idf=True)
    scratch.fit(docs)

    assert scratch.score_candidates(prep.tokenize("the is and of"), [0, 1]) == {}
    oov_scores = scratch.score_candidates(prep.tokenize("xyzzyqwerty123"), [0, 1])
    assert oov_scores == {0: 0.0, 1: 0.0}


def test_lexical_engine_case_insensitivity_and_bm25():
    prep = TextPreprocessor()
    raw_texts = [
        "Inverted indexes map terms to sorted postings lists.",
        "Cosine similarity compares angles between document vectors.",
        "MinHash signatures approximate Jaccard overlap on k-word shingles.",
        "Sentence-BERT embeds passages into dense semantic representations.",
    ]
    tokenized = [prep.tokenize(t) for t in raw_texts]
    engine = LexicalEngine(preprocessor=prep)
    engine.fit(["c0", "c1", "c2", "c3"], raw_texts, tokenized)

    scores_upper = engine.score_tfidf("INVERTED INDEX", [0, 1, 2, 3])
    scores_lower = engine.score_tfidf("inverted index", [0, 1, 2, 3])
    assert scores_upper[0] == pytest.approx(scores_lower[0], abs=1e-9)
    assert scores_upper[0] > scores_upper[1]

    scratch_scores = engine.score_tfidf_scratch("inverted index", [0, 1, 2, 3])
    assert scratch_scores[0] > scratch_scores[1]

    bm25_hits = engine.top_k_bm25(prep.tokenize("sorted postings"), k=2)
    assert bm25_hits[0] == 0

    assert engine.score_tfidf("the is and of", [0, 1]) == {0: 0.0, 1: 0.0}
    assert engine.score_tfidf("xyzzyqwerty123", [0, 1]) == {0: 0.0, 1: 0.0}
