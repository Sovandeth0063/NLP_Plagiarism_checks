"""Stage 1 & 2 Shingling, Jaccard Similarity, and MinHash LSH engine."""

from typing import List, Set
from datasketch import MinHash, MinHashLSH


class ShinglingLSHEngine:
    """Fast near-duplicate candidate retrieval and exact k-shingle Jaccard scoring."""

    def __init__(
        self,
        k: int = 3,
        num_perm: int = 128,
        threshold: float = 0.35,
        seed: int = 42,
    ):
        self.k = k
        self.num_perm = num_perm
        self.threshold = threshold
        self.seed = seed
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._indexed_ids: Set[str] = set()

    def make_shingles(self, tokens: List[str]) -> Set[str]:
        """Build overlapping k-word shingles; bypass short inputs (< k tokens) to avoid false hits."""
        if len(tokens) < self.k:
            return set()
        return {" ".join(tokens[i : i + self.k]) for i in range(len(tokens) - self.k + 1)}

    def jaccard(self, shingles_a: Set[str], shingles_b: Set[str]) -> float:
        """Compute Jaccard similarity |A ∩ B| / |A ∪ B|."""
        if not shingles_a or not shingles_b:
            return 0.0
        union_size = len(shingles_a | shingles_b)
        if union_size == 0:
            return 0.0
        return len(shingles_a & shingles_b) / union_size

    def _to_minhash(self, shingles: Set[str]) -> MinHash:
        mh = MinHash(num_perm=self.num_perm, seed=self.seed)
        for shingle in sorted(shingles):
            mh.update(shingle.encode("utf-8"))
        return mh

    def index_chunk(self, chunk_id: str, tokens: List[str]) -> None:
        """Insert a chunk into the MinHash LSH index if it has valid shingles."""
        if chunk_id in self._indexed_ids:
            return
        shingles = self.make_shingles(tokens)
        if shingles:
            self.lsh.insert(chunk_id, self._to_minhash(shingles))
            self._indexed_ids.add(chunk_id)

    def fit(self, chunk_ids: List[str], tokenized_texts: List[List[str]]) -> None:
        """Rebuild the LSH index from scratch for a list of chunk IDs and token lists."""
        self.lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)
        self._indexed_ids.clear()
        for cid, tokens in zip(chunk_ids, tokenized_texts):
            self.index_chunk(cid, tokens)

    def query_candidates(self, tokens: List[str]) -> List[str]:
        """Return candidate chunk_ids whose estimated Jaccard exceeds LSH threshold."""
        shingles = self.make_shingles(tokens)
        if not shingles:
            return []
        return list(self.lsh.query(self._to_minhash(shingles)))
