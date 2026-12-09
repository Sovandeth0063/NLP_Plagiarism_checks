"""Pydantic data schemas for VeriText chunks, API contracts, and reports."""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class MatchCategory(str, Enum):
    EXACT = "exact_copy"
    EDITED = "lightly_edited"
    PARAPHRASED = "paraphrased"
    ORIGINAL = "original"


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    source_name: str
    sentence_index: int
    raw_text: str
    cleaned_tokens: List[str]


class DocumentMetadata(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    num_sentences: int
    word_count: int


class SentenceMatchResult(BaseModel):
    sentence_index: int
    suspect_text: str
    word_count: int = 0
    category: MatchCategory
    jaccard_score: float = Field(ge=0.0, le=1.0)
    lexical_score: float = Field(ge=0.0, le=1.0)
    semantic_score: float = Field(ge=0.0, le=1.0)
    scratch_lexical_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    matched_source_name: Optional[str] = None
    matched_source_text: Optional[str] = None
    matched_chunk_id: Optional[str] = None
    overlap_terms: List[str] = Field(default_factory=list)


class SourceAttribution(BaseModel):
    source_name: str
    matched_sentences: int
    matched_words: int
    contribution_percent: float
    max_score: float
    avg_semantic_score: float


class PlagiarismReport(BaseModel):
    overall_plagiarism_percent: float
    total_sentences: int
    total_words: int = 0
    flagged_words: int = 0
    counts_by_category: Dict[str, int]
    top_matched_sources: List[SourceAttribution] = Field(default_factory=list)
    sentence_results: List[SentenceMatchResult]
    processing_time_ms: float = 0.0
    mode: str = "sklearn"


class CheckRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Suspect text to evaluate.")
    top_k: int = Field(default=10, ge=1, le=50)
    thresholds: Optional[Dict[str, float]] = None
    use_scratch_tfidf: bool = False


class CompareRequest(BaseModel):
    source_text: str = Field(..., min_length=1, description="Original/reference text to compare against.")
    suspect_text: str = Field(..., min_length=1, description="Suspect/submitted text to evaluate.")
    source_label: str = Field(default="Original Source Text")
    top_k: int = Field(default=10, ge=1, le=50)
    thresholds: Optional[Dict[str, float]] = None
    use_scratch_tfidf: bool = False
