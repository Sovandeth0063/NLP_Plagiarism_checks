"""Stage 1 & 2 Semantic Similarity Engine using Sentence-BERT and FAISS."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Prevent transformers from loading TensorFlow when only PyTorch is used
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from config import EMBEDDING_MODEL, HF_CACHE_DIR


def _ensure_hf_cache_env() -> None:
    """Set HF_HOME before importing huggingface_hub/transformers so cache paths resolve cleanly."""
    if "HF_HOME" in os.environ:
        return
    if HF_CACHE_DIR.exists():
        os.environ["HF_HOME"] = str(HF_CACHE_DIR)
        return
    default_cache = Path.home() / ".cache" / "huggingface"
    try:
        default_cache.mkdir(parents=True, exist_ok=True)
        probe = default_cache / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(HF_CACHE_DIR)


_ensure_hf_cache_env()

try:
    import faiss
except (ImportError, OSError):
    faiss = None

import numpy as np
from sentence_transformers import SentenceTransformer


class _NumpyIndexFlatIP:
    """Exact inner-product fallback matching faiss.IndexFlatIP when FAISS cannot load."""

    def __init__(self, dim: int):
        self.d = dim
        self._vectors: np.ndarray = np.zeros((0, dim), dtype="float32")

    @property
    def ntotal(self) -> int:
        return int(self._vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self._vectors.shape[0] == 0:
            self._vectors = arr.copy()
        else:
            self._vectors = np.vstack([self._vectors, arr])

    def search(self, query_vectors: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        queries = np.asarray(query_vectors, dtype="float32")
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        n_queries = queries.shape[0]
        if self.ntotal == 0 or k <= 0:
            return (
                np.full((n_queries, max(k, 0)), -np.inf, dtype="float32"),
                np.full((n_queries, max(k, 0)), -1, dtype="int64"),
            )
        sims = queries @ self._vectors.T
        eff_k = min(k, self.ntotal)
        order = np.argsort(-sims, axis=1)[:, :eff_k]
        top_scores = np.take_along_axis(sims, order, axis=1).astype("float32")
        top_indices = order.astype("int64")
        if eff_k < k:
            pad = k - eff_k
            top_scores = np.hstack([top_scores, np.full((n_queries, pad), -np.inf, dtype="float32")])
            top_indices = np.hstack([top_indices, np.full((n_queries, pad), -1, dtype="int64")])
        return top_scores, top_indices


def _resolve_local_snapshot(model_name: str) -> Optional[Path]:
    """Return local cached snapshot directory if already downloaded in HF_CACHE_DIR."""
    repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    cache_dir_name = "models--" + repo_id.replace("/", "--")
    snapshots_root = HF_CACHE_DIR / "hub" / cache_dir_name / "snapshots"
    if not snapshots_root.exists():
        return None
    for snap in sorted(snapshots_root.iterdir()):
        if snap.is_dir() and (snap / "modules.json").exists() and (snap / "config.json").exists():
            return snap
    return None


class SemanticEngine:
    """Encodes sentences with all-MiniLM-L6-v2 and performs cosine search via FAISS IndexFlatIP."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name
        local_snap = _resolve_local_snapshot(model_name)
        if local_snap is not None:
            self.model = SentenceTransformer(str(local_snap))
        else:
            try:
                self.model = SentenceTransformer(
                    model_name,
                    cache_folder=str(HF_CACHE_DIR / "hub"),
                    local_files_only=True,
                )
            except Exception:
                self.model = SentenceTransformer(
                    model_name,
                    cache_folder=str(HF_CACHE_DIR / "hub"),
                )
        self.index: Optional[Any] = None
        self.embeddings: Optional[np.ndarray] = None

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, 384), dtype="float32")
        vecs = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vecs.astype("float32")

    def fit(self, raw_texts: List[str]) -> None:
        """Encode all corpus chunks and build a FAISS IndexFlatIP cosine index."""
        if not raw_texts:
            self.embeddings = np.zeros((0, 384), dtype="float32")
            self.index = None
            return
        self.embeddings = self.encode_texts(raw_texts)
        dim = self.embeddings.shape[1]
        # Inner product on L2-normalized vectors equals exact cosine similarity
        self.index = faiss.IndexFlatIP(dim) if faiss is not None else _NumpyIndexFlatIP(dim)
        self.index.add(self.embeddings)

    def query_top_k(self, query_text: str, k: int = 10) -> List[Tuple[int, float]]:
        """Retrieve top-k semantically similar chunk indices and clipped cosine scores."""
        if (
            not query_text
            or not query_text.strip()
            or self.index is None
            or self.index.ntotal == 0
        ):
            return []
        top_k = min(k, self.index.ntotal)
        q_vec = self.encode_texts([query_text])
        scores, indices = self.index.search(q_vec, top_k)
        results: List[Tuple[int, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                clipped = max(0.0, min(1.0, float(score)))
                results.append((int(idx), clipped))
        return results

    def score_candidates(
        self,
        query_text: str,
        candidate_indices: List[int],
    ) -> Dict[int, float]:
        """Score exact semantic cosine similarity for a list of candidate indices."""
        if (
            not candidate_indices
            or not query_text
            or not query_text.strip()
            or self.embeddings is None
            or len(self.embeddings) == 0
        ):
            return {idx: 0.0 for idx in candidate_indices}
        q_vec = self.encode_texts([query_text])[0]
        valid_indices = [idx for idx in candidate_indices if 0 <= idx < len(self.embeddings)]
        if not valid_indices:
            return {}
        cand_vecs = self.embeddings[valid_indices]
        sims = cand_vecs @ q_vec
        return {
            idx: max(0.0, min(1.0, float(score)))
            for idx, score in zip(valid_indices, sims)
        }

    def save(self, index_dir: Path) -> None:
        """Persist FAISS index (when available) and dense embeddings matrix to disk."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.embeddings is not None:
            np.save(out_dir / "embeddings.npy", self.embeddings)
        if faiss is not None and self.index is not None and not isinstance(self.index, _NumpyIndexFlatIP):
            faiss.write_index(self.index, str(out_dir / "faiss.index"))

    def load(self, index_dir: Path) -> bool:
        """Load persisted FAISS index or reconstruct exact NumPy index from embeddings."""
        in_dir = Path(index_dir)
        faiss_path = in_dir / "faiss.index"
        emb_path = in_dir / "embeddings.npy"
        if not emb_path.exists():
            return False
        self.embeddings = np.load(emb_path).astype("float32")
        if faiss is not None and faiss_path.exists():
            self.index = faiss.read_index(str(faiss_path))
        elif len(self.embeddings) > 0:
            dim = self.embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim) if faiss is not None else _NumpyIndexFlatIP(dim)
            self.index.add(self.embeddings)
        else:
            self.index = None
        return True
