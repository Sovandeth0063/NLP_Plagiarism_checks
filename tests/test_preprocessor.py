"""Unit tests for the text preprocessing pipeline (FR-02 & Lesson 5 edge cases)."""

from src.ingestion.preprocessor import TextPreprocessor


def test_case_insensitivity():
    prep = TextPreprocessor()
    assert prep.tokenize("Search Engine") == prep.tokenize("search engine")
    assert prep.tokenize("COSINE SIMILARITY") == prep.tokenize("cosine similarity")


def test_stopwords_only():
    prep = TextPreprocessor()
    assert prep.tokenize("the is and of") == []
    assert prep.preprocess_to_text("the is and of") == ""


def test_punctuation_and_stemming_lesson5_example():
    # Matches Lesson 5 Slide 12 example: "The Running dogs are searching quickly!"
    prep = TextPreprocessor(use_stemming=True, remove_stopwords=True)
    assert prep.tokenize("The Running dogs are searching quickly!") == [
        "run",
        "dog",
        "search",
        "quickli",
    ]


def test_split_sentences_preserves_abbreviations_and_decimals():
    prep = TextPreprocessor()
    text = (
        "Dr. Smith tested BM25 with b = 0.75 on TREC-3, e.g. long news articles. "
        "It improved ranking! Did TF-IDF beat it?"
    )
    sentences = prep.split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0].startswith("Dr. Smith tested BM25 with b = 0.75")
    assert sentences[1] == "It improved ranking!"
    assert sentences[2] == "Did TF-IDF beat it?"
