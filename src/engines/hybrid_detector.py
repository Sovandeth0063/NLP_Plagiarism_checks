"""Stage 3 Hybrid Plagiarism & Paraphrase Detector orchestrating LSH, Lexical, and Semantic engines."""

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib

from config import (
    EMBEDDING_MODEL,
    LSH_THRESHOLD,
    MIN_SENTENCE_WORDS,
    MINHASH_NUM_PERM,
    MINHASH_SEED,
    SHINGLE_K,
    THRESHOLDS,
    TOP_K_CANDIDATES,
)
from src.engines.lexical_engine import LexicalEngine
from src.engines.semantic_engine import SemanticEngine
from src.engines.shingling_lsh import ShinglingLSHEngine
from src.ingestion.preprocessor import TextPreprocessor
from src.schemas import (
    ChunkRecord,
    DocumentMetadata,
    MatchCategory,
    PlagiarismReport,
    SentenceMatchResult,
    SourceAttribution,
)

_CATEGORY_SEVERITY = {
    MatchCategory.ORIGINAL: 0,
    MatchCategory.PARAPHRASED: 1,
    MatchCategory.EDITED: 2,
    MatchCategory.EXACT: 3,
}


class HybridPlagiarismDetector:
    """Three-stage hybrid detector: Candidate Filtering -> Hybrid Scoring -> Decision Fusion."""

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        lsh_engine: ShinglingLSHEngine,
        lexical_engine: LexicalEngine,
        semantic_engine: SemanticEngine,
        chunks: List[ChunkRecord],
        documents: Optional[List[DocumentMetadata]] = None,
        thresholds: Optional[Dict[str, float]] = None,
        min_sentence_words: int = MIN_SENTENCE_WORDS,
    ):
        self.preprocessor = preprocessor
        self.lsh = lsh_engine
        self.lexical = lexical_engine
        self.semantic = semantic_engine
        self.chunks = chunks
        self.documents = documents or []
        self.id_to_idx = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.thresholds = dict(thresholds or THRESHOLDS)
        self.min_sentence_words = min_sentence_words

    def _classify(
        self,
        s_jac: float,
        s_lex: float,
        s_sem: float,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> MatchCategory:
        t = thresholds or self.thresholds
        if s_jac >= t["exact_jaccard"] or s_lex >= t["exact_lexical"]:
            return MatchCategory.EXACT
        if s_lex >= t["edited_lexical_min"] and s_sem >= t["edited_semantic_min"]:
            return MatchCategory.EDITED
        if s_sem >= t["paraphrase_semantic_min"]:
            return MatchCategory.PARAPHRASED
        return MatchCategory.ORIGINAL

    def check_document(
        self,
        suspect_text: str,
        top_k: int = TOP_K_CANDIDATES,
        thresholds: Optional[Dict[str, float]] = None,
        use_scratch_tfidf: bool = False,
    ) -> PlagiarismReport:
        """Analyze suspect text sentence-by-sentence and return a full PlagiarismReport."""
        t0 = time.perf_counter()
        active_thresholds = {**self.thresholds, **(thresholds or {})}
        sentences = self.preprocessor.split_sentences(suspect_text)

        results: List[SentenceMatchResult] = []
        flagged_words = 0
        total_words = 0

        source_stats: Dict[str, Dict] = defaultdict(
            lambda: {"sentences": 0, "words": 0, "max_score": 0.0, "sem_sum": 0.0}
        )

        for idx, sent in enumerate(sentences):
            tokens = self.preprocessor.tokenize(sent)
            word_count = len(sent.split())
            total_words += word_count

            # Edge-case guard: stopword-only or ultra-short (< 3 words) inputs return ORIGINAL (0.0)
            if not tokens or word_count < min(3, self.min_sentence_words) or not self.chunks:
                results.append(
                    SentenceMatchResult(
                        sentence_index=idx,
                        suspect_text=sent,
                        word_count=word_count,
                        category=MatchCategory.ORIGINAL,
                        jaccard_score=0.0,
                        lexical_score=0.0,
                        semantic_score=0.0,
                        scratch_lexical_score=0.0 if use_scratch_tfidf else None,
                    )
                )
                continue

            # Stage 1: Fast Hybrid Candidate Retrieval (LSH + BM25 + FAISS)
            lsh_ids = self.lsh.query_candidates(tokens)
            lsh_indices = {self.id_to_idx[cid] for cid in lsh_ids if cid in self.id_to_idx}
            bm25_indices = set(self.lexical.top_k_bm25(tokens, k=top_k))
            sem_hits = dict(self.semantic.query_top_k(sent, k=top_k))
            candidate_indices = sorted(lsh_indices | bm25_indices | set(sem_hits.keys()))

            if not candidate_indices:
                results.append(
                    SentenceMatchResult(
                        sentence_index=idx,
                        suspect_text=sent,
                        word_count=word_count,
                        category=MatchCategory.ORIGINAL,
                        jaccard_score=0.0,
                        lexical_score=0.0,
                        semantic_score=0.0,
                        scratch_lexical_score=0.0 if use_scratch_tfidf else None,
                    )
                )
                continue

            # Stage 2: Fine-Grained Hybrid Scoring across union of candidates
            sklearn_lex_scores = self.lexical.score_tfidf(sent, candidate_indices)
            scratch_lex_scores = (
                self.lexical.score_tfidf_scratch(sent, candidate_indices)
                if use_scratch_tfidf
                else {}
            )
            active_lex_scores = scratch_lex_scores if use_scratch_tfidf else sklearn_lex_scores

            # Score semantic cosine for any LSH/BM25-only candidates missing from sem_hits
            missing_sem = [c_idx for c_idx in candidate_indices if c_idx not in sem_hits]
            if missing_sem:
                sem_hits.update(self.semantic.score_candidates(sent, missing_sem))

            query_shingles = self.lsh.make_shingles(tokens)

            best_tuple: Tuple[MatchCategory, float, float, float, Optional[float], Optional[ChunkRecord]] = (
                MatchCategory.ORIGINAL,
                0.0,
                0.0,
                0.0,
                0.0 if use_scratch_tfidf else None,
                None,
            )
            best_rank_key = (-1, -1.0)

            for c_idx in candidate_indices:
                chunk = self.chunks[c_idx]
                s_jac = self.lsh.jaccard(query_shingles, self.lsh.make_shingles(chunk.cleaned_tokens))
                s_lex = active_lex_scores.get(c_idx, 0.0)
                s_sem = sem_hits.get(c_idx, 0.0)
                s_scratch = scratch_lex_scores.get(c_idx, 0.0) if use_scratch_tfidf else None

                # Guard against false positives on very short sentences (< min_sentence_words)
                if word_count < self.min_sentence_words:
                    cat = MatchCategory.ORIGINAL
                else:
                    cat = self._classify(s_jac, s_lex, s_sem, active_thresholds)

                rank_key = (_CATEGORY_SEVERITY[cat], max(s_jac, s_lex, s_sem))
                if rank_key > best_rank_key:
                    best_rank_key = rank_key
                    best_tuple = (cat, s_jac, s_lex, s_sem, s_scratch, chunk)

            cat, s_jac, s_lex, s_sem, s_scratch, matched_chunk = best_tuple
            overlap = (
                sorted(set(tokens) & set(matched_chunk.cleaned_tokens))
                if matched_chunk and cat != MatchCategory.ORIGINAL
                else []
            )

            if cat != MatchCategory.ORIGINAL and matched_chunk is not None:
                flagged_words += word_count
                st = source_stats[matched_chunk.source_name]
                st["sentences"] += 1
                st["words"] += word_count
                st["max_score"] = max(st["max_score"], s_jac, s_lex, s_sem)
                st["sem_sum"] += s_sem

            results.append(
                SentenceMatchResult(
                    sentence_index=idx,
                    suspect_text=sent,
                    word_count=word_count,
                    category=cat,
                    jaccard_score=round(s_jac, 4),
                    lexical_score=round(s_lex, 4),
                    semantic_score=round(s_sem, 4),
                    scratch_lexical_score=round(s_scratch, 4) if s_scratch is not None else None,
                    matched_source_name=(
                        matched_chunk.source_name
                        if matched_chunk and cat != MatchCategory.ORIGINAL
                        else None
                    ),
                    matched_source_text=(
                        matched_chunk.raw_text
                        if matched_chunk and cat != MatchCategory.ORIGINAL
                        else None
                    ),
                    matched_chunk_id=(
                        matched_chunk.chunk_id
                        if matched_chunk and cat != MatchCategory.ORIGINAL
                        else None
                    ),
                    overlap_terms=overlap,
                )
            )

        overall_pct = round((flagged_words / total_words * 100.0), 2) if total_words > 0 else 0.0
        counts = {c.value: sum(1 for r in results if r.category == c) for c in MatchCategory}

        top_sources = sorted(
            [
                SourceAttribution(
                    source_name=src_name,
                    matched_sentences=st["sentences"],
                    matched_words=st["words"],
                    contribution_percent=round(
                        (st["words"] / total_words * 100.0) if total_words > 0 else 0.0, 2
                    ),
                    max_score=round(st["max_score"], 4),
                    avg_semantic_score=round(st["sem_sum"] / st["sentences"], 4),
                )
                for src_name, st in source_stats.items()
            ],
            key=lambda s: (s.matched_words, s.max_score),
            reverse=True,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PlagiarismReport(
            overall_plagiarism_percent=overall_pct,
            total_sentences=len(sentences),
            total_words=total_words,
            flagged_words=flagged_words,
            counts_by_category=counts,
            top_matched_sources=top_sources,
            sentence_results=results,
            processing_time_ms=elapsed_ms,
            mode="from_scratch" if use_scratch_tfidf else "sklearn",
        )

    @classmethod
    def build_from_chunks(
        cls,
        chunks: List[ChunkRecord],
        documents: Optional[List[DocumentMetadata]] = None,
        preprocessor: Optional[TextPreprocessor] = None,
        semantic_engine: Optional[SemanticEngine] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> "HybridPlagiarismDetector":
        """Build all three retrieval engines from a list of ChunkRecords."""
        prep = preprocessor or TextPreprocessor()
        lsh = ShinglingLSHEngine(
            k=SHINGLE_K,
            num_perm=MINHASH_NUM_PERM,
            threshold=LSH_THRESHOLD,
            seed=MINHASH_SEED,
        )
        lexical = LexicalEngine(preprocessor=prep)
        semantic = semantic_engine or SemanticEngine(model_name=EMBEDDING_MODEL)

        chunk_ids = [c.chunk_id for c in chunks]
        raw_texts = [c.raw_text for c in chunks]
        tokenized_texts = [c.cleaned_tokens for c in chunks]

        lsh.fit(chunk_ids, tokenized_texts)
        lexical.fit(chunk_ids, raw_texts, tokenized_texts)
        semantic.fit(raw_texts)

        return cls(
            preprocessor=prep,
            lsh_engine=lsh,
            lexical_engine=lexical,
            semantic_engine=semantic,
            chunks=chunks,
            documents=documents or [],
            thresholds=thresholds,
        )

    @classmethod
    def build_from_source_text(
        cls,
        source_text: str,
        source_label: str = "Original Source Text",
        preprocessor: Optional[TextPreprocessor] = None,
        shared_semantic: Optional[SemanticEngine] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> "HybridPlagiarismDetector":
        """Dynamically index a user-supplied source_text in memory, reusing a loaded SBERT model."""
        prep = preprocessor or TextPreprocessor()
        source_sents = prep.split_sentences(source_text)
        chunks = [
            ChunkRecord(
                chunk_id=f"src_s{i:04d}",
                doc_id="dynamic_source",
                source_name=source_label,
                sentence_index=i,
                raw_text=sent,
                cleaned_tokens=prep.tokenize(sent),
            )
            for i, sent in enumerate(source_sents)
        ]

        if shared_semantic is not None:
            temp_semantic = SemanticEngine.__new__(SemanticEngine)
            temp_semantic.model_name = shared_semantic.model_name
            temp_semantic.model = shared_semantic.model
            temp_semantic.index = None
            temp_semantic.embeddings = None
        else:
            temp_semantic = SemanticEngine(model_name=EMBEDDING_MODEL)

        return cls.build_from_chunks(
            chunks=chunks,
            documents=[],
            preprocessor=prep,
            semantic_engine=temp_semantic,
            thresholds=thresholds,
        )

    def save_indexes(self, index_dir: Path) -> None:
        """Persist chunks, document metadata, LSH/lexical state, and FAISS embeddings."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        metadata_payload = {
            "documents": [d.model_dump() for d in self.documents],
            "chunks": [c.model_dump() for c in self.chunks],
            "config": {
                "shingle_k": self.lsh.k,
                "minhash_num_perm": self.lsh.num_perm,
                "minhash_seed": self.lsh.seed,
                "lsh_threshold": self.lsh.threshold,
                "embedding_model": self.semantic.model_name,
            },
        }
        (out_dir / "metadata.json").write_text(
            json.dumps(metadata_payload, indent=2),
            encoding="utf-8",
        )
        joblib.dump(self.lexical, out_dir / "lexical.joblib")
        joblib.dump(self.lsh, out_dir / "lsh.joblib")
        self.semantic.save(out_dir)

    @classmethod
    def load_indexes(
        cls,
        index_dir: Path,
        semantic_engine: Optional[SemanticEngine] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> "HybridPlagiarismDetector":
        """Load persisted indexes from index_dir."""
        in_dir = Path(index_dir)
        meta_path = in_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Index metadata not found at {meta_path}. Run scripts/build_index.py first."
            )

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        documents = [DocumentMetadata(**d) for d in payload.get("documents", [])]
        chunks = [ChunkRecord(**c) for c in payload.get("chunks", [])]
        cfg = payload.get("config", {})

        lexical: LexicalEngine = joblib.load(in_dir / "lexical.joblib")
        lsh: ShinglingLSHEngine = joblib.load(in_dir / "lsh.joblib")
        semantic = semantic_engine or SemanticEngine(
            model_name=cfg.get("embedding_model", EMBEDDING_MODEL)
        )
        if not semantic.load(in_dir):
            semantic.fit([c.raw_text for c in chunks])

        return cls(
            preprocessor=lexical.preprocessor,
            lsh_engine=lsh,
            lexical_engine=lexical,
            semantic_engine=semantic,
            chunks=chunks,
            documents=documents,
            thresholds=thresholds,
        )
