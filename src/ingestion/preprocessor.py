"""Consistent text preprocessing pipeline shared by corpus indexing and query scoring."""

import re
from typing import List, Set
from nltk.stem import PorterStemmer

STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
}

_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|Fig|Eq|Vol|No|pp|vs|etc|al|e\.g|i\.e|U\.S|U\.K)\.",
    flags=re.IGNORECASE,
)


class TextPreprocessor:
    """Identical tokenization, normalization, stopword filtering, and stemming."""

    def __init__(self, use_stemming: bool = True, remove_stopwords: bool = True):
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self.stemmer = PorterStemmer() if use_stemming else None

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Clean carriage returns, PDF hyphen-wraps, and redundant spaces."""
        if not text:
            return ""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Rejoin hyphenated line breaks produced by PDF extractors (e.g., "infor-\nmation")
        text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
        # Preserve paragraph breaks while collapsing single line breaks inside paragraphs
        paragraphs = re.split(r"\n{2,}", text)
        cleaned_paragraphs = []
        for para in paragraphs:
            collapsed = re.sub(r"\s+", " ", para).strip()
            if collapsed:
                cleaned_paragraphs.append(collapsed)
        return "\n\n".join(cleaned_paragraphs)

    def split_sentences(self, text: str) -> List[str]:
        """Split raw document text into clean non-empty sentences."""
        normalized = self.normalize_whitespace(text)
        if not normalized:
            return []

        sentences: List[str] = []
        for paragraph in normalized.split("\n\n"):
            # Protect common abbreviations and decimal numbers before splitting on sentence end
            protected = _ABBREVIATION_PATTERN.sub(
                lambda m: m.group(0).replace(".", "<DOT>"),
                paragraph,
            )
            protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", protected)

            raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)
            for part in raw_parts:
                restored = part.replace("<DOT>", ".").strip()
                if restored:
                    sentences.append(restored)

        return sentences

    def tokenize(self, text: str) -> List[str]:
        """Lowercase, extract alphanumeric tokens, filter stopwords, and optionally stem."""
        if not text:
            return []
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS]
        if self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]
        return tokens

    def preprocess_to_text(self, text: str) -> str:
        """Return space-joined normalized tokens for vectorizer alignment."""
        return " ".join(self.tokenize(text))
