"""Stage 1 & 2 Lexical Similarity Engine: TF-IDF (scikit-learn + from-scratch) & BM25."""

import math
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ingestion.preprocessor import TextPreprocessor


def cosine_from_scratch(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    """Pure-Python sparse cosine similarity (Lesson 5 Slides 35-36)."""
    if not vec_a or not vec_b:
        return 0.0
    dot = sum(w * vec_b.get(t, 0.0) for t, w in vec_a.items())
    norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
    norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
    return dot / (norm_a * norm_b) if (norm_a > 0.0 and norm_b > 0.0) else 0.0


class TfidfFromScratch:
    """Educational pure-Python TF-IDF vectorizer and cosine scorer (FR-09)."""

    def __init__(self, smooth_idf: bool = True):
        self.smooth_idf = smooth_idf
        self.num_docs: int = 0
        self.df: Counter = Counter()
        self.idf: Dict[str, float] = {}
        self.doc_vectors: List[Dict[str, float]] = []

    def _compute_idf(self, term: str) -> float:
        df_t = self.df.get(term, 0)
        if df_t == 0 or self.num_docs == 0:
            return 0.0
        if self.smooth_idf:
            return math.log((self.num_docs + 1) / (df_t + 1)) + 1.0
        return math.log10(self.num_docs / df_t)

    def vectorize_tokens(self, tokens: List[str]) -> Dict[str, float]:
        """Transform a token list into a sparse TF-IDF dict using fitted vocabulary/IDF."""
        if not tokens or not self.idf:
            return {}
        tf = Counter(tokens)
        vec: Dict[str, float] = {}
        for term, count in tf.items():
            idf_val = self.idf.get(term, 0.0)
            if idf_val > 0.0:
                vec[term] = float(count) * idf_val
        return vec

    def fit(self, tokenized_docs: List[List[str]]) -> None:
        """Learn document frequencies and precompute sparse TF-IDF vectors."""
        self.num_docs = len(tokenized_docs)
        self.df = Counter(t for doc in tokenized_docs for t in set(doc))
        self.idf = {t: self._compute_idf(t) for t in self.df}
        self.doc_vectors = [self.vectorize_tokens(doc) for doc in tokenized_docs]

    def score_candidates(
        self,
        query_tokens: List[str],
        candidate_indices: List[int],
    ) -> Dict[int, float]:
        """Compute from-scratch cosine similarity for candidate indices."""
        if not candidate_indices or not query_tokens or not self.doc_vectors:
            return {}
        q_vec = self.vectorize_tokens(query_tokens)
        if not q_vec:
            return {idx: 0.0 for idx in candidate_indices}
        return {
            idx: max(0.0, min(1.0, cosine_from_scratch(q_vec, self.doc_vectors[idx])))
            for idx in candidate_indices
            if 0 <= idx < len(self.doc_vectors)
        }


class LexicalEngine:
    """Combines BM25Okapi candidate retrieval with scikit-learn and from-scratch TF-IDF scoring."""

    def __init__(self, preprocessor: Optional[TextPreprocessor] = None):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            lowercase=False,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
        )
        self.tfidf_matrix = None
        self.bm25: Optional[BM25Okapi] = None
        self.scratch_tfidf = TfidfFromScratch(smooth_idf=True)
        self.chunk_ids: List[str] = []
        self._has_vocab: bool = False

    def fit(
        self,
        chunk_ids: List[str],
        raw_texts: List[str],
        tokenized_texts: List[List[str]],
    ) -> None:
        """Fit TF-IDF (sklearn + from-scratch) and BM25 indexes on tokenized chunks."""
        self.chunk_ids = list(chunk_ids)
        preprocessed_docs = [" ".join(tokens) for tokens in tokenized_texts]

        if any(toks for toks in tokenized_texts):
            self.tfidf_matrix = self.vectorizer.fit_transform(preprocessed_docs)
            self.bm25 = BM25Okapi(tokenized_texts)
            self.scratch_tfidf.fit(tokenized_texts)
            self._has_vocab = True
        else:
            self.tfidf_matrix = None
            self.bm25 = None
            self.scratch_tfidf = TfidfFromScratch(smooth_idf=True)
            self._has_vocab = False

    def _to_tokens(self, query_text_or_tokens) -> List[str]:
        if isinstance(query_text_or_tokens, list):
            return query_text_or_tokens
        return self.preprocessor.tokenize(query_text_or_tokens)

    def score_tfidf(
        self,
        query_text: str,
        candidate_indices: List[int],
    ) -> Dict[int, float]:
        """Compute scikit-learn TF-IDF cosine similarity over candidate chunk indices."""
        if not candidate_indices or not self._has_vocab or self.tfidf_matrix is None:
            return {}
        tokens = self._to_tokens(query_text)
        if not tokens:
            return {idx: 0.0 for idx in candidate_indices}
        q_vec = self.vectorizer.transform([" ".join(tokens)])
        if q_vec.nnz == 0:
            return {idx: 0.0 for idx in candidate_indices}
        sub_matrix = self.tfidf_matrix[candidate_indices]
        scores = cosine_similarity(q_vec, sub_matrix).ravel()
        return {
            idx: max(0.0, min(1.0, float(score)))
            for idx, score in zip(candidate_indices, scores)
        }

    def score_tfidf_scratch(
        self,
        query_text: str,
        candidate_indices: List[int],
    ) -> Dict[int, float]:
        """Compute pure-Python from-scratch TF-IDF cosine similarity over candidate indices."""
        if not candidate_indices or not self._has_vocab:
            return {}
        tokens = self._to_tokens(query_text)
        return self.scratch_tfidf.score_candidates(tokens, candidate_indices)

    def top_k_tfidf(self, query_text: str, k: int = 10) -> List[tuple]:
        """Return top-k (index, score) pairs ranked purely by TF-IDF cosine similarity."""
        if not self._has_vocab or self.tfidf_matrix is None:
            return []
        tokens = self._to_tokens(query_text)
        if not tokens:
            return []
        q_vec = self.vectorizer.transform([" ".join(tokens)])
        if q_vec.nnz == 0:
            return []
        scores = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
        top_idx = np.argsort(scores)[::-1][:k]
        return [(int(i), max(0.0, min(1.0, float(scores[i])))) for i in top_idx if scores[i] > 0]

    def top_k_bm25(self, query_tokens: List[str], k: int = 10) -> List[int]:
        """Return top-k candidate chunk indices ranked by BM25Okapi."""
        if not query_tokens or not self._has_vocab or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(query_tokens)
        top_idx = np.argsort(scores)[::-1][:k]
        hits = [int(i) for i in top_idx if scores[i] > 0]
        if not hits:
            # BM25Okapi yields 0.0 IDF on tiny corpora (N <= 2); fall back to TF-IDF candidates
            return [i for i, _ in self.top_k_tfidf(query_tokens, k=k)]
        return hits
