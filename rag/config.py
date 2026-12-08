"""Configuration and retrieval result dataclasses for RAG."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class RAGConfig:
    """Configuration for dense/BM25/hybrid indexing, reranking, and retrieval over kb_children/kb_parents."""

    kb_dir: str = "data/kb"
    index_dir: str = "data/kb/index"
    encoder_model: str = "demdecuong/vihealthbert-base-word"
    pooling: str = "mean"
    max_length: int = 256
    batch_size: int = 64
    top_k: int = 3
    search_k: int = 30
    context_unit: str = "parent"
    query_mode: str = "question"
    device: str = "auto"

    # Hybrid / BM25 / Reranker / Cutoff fields (defaults preserve Naive RAG behavior)
    retrieval_mode: str = "dense"
    bm25_dir: Optional[str] = None
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    rrf_k: int = 60
    w_dense: float = 1.0
    w_bm25: float = 1.0
    rerank: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_device: str = "auto"
    rerank_pool: int = 20
    rerank_max_length: int = 512
    score_threshold: Optional[float] = None

    def __post_init__(self) -> None:
        if self.bm25_dir is None or not str(self.bm25_dir).strip():
            self.bm25_dir = str(Path(self.index_dir) / "bm25")
        if self.pooling not in ("mean", "cls"):
            raise ValueError(f"Invalid pooling={self.pooling!r}; expected 'mean' or 'cls'.")
        if self.context_unit not in ("parent", "child"):
            raise ValueError(
                f"Invalid context_unit={self.context_unit!r}; expected 'parent' or 'child'."
            )
        if self.query_mode not in ("question", "question_options"):
            raise ValueError(
                f"Invalid query_mode={self.query_mode!r}; expected 'question' or 'question_options'."
            )
        if self.retrieval_mode not in ("dense", "bm25", "hybrid"):
            raise ValueError(
                f"Invalid retrieval_mode={self.retrieval_mode!r}; expected 'dense', 'bm25', or 'hybrid'."
            )
        if self.max_length <= 0 or self.batch_size <= 0 or self.top_k <= 0 or self.search_k <= 0:
            raise ValueError("max_length, batch_size, top_k, and search_k must be > 0.")
        if self.bm25_k1 < 0 or not (0.0 <= self.bm25_b <= 1.0):
            raise ValueError(
                f"Invalid BM25 params: bm25_k1={self.bm25_k1} (must be >= 0), bm25_b={self.bm25_b} (must be in [0, 1])."
            )
        if self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be > 0; got {self.rrf_k}.")
        if self.w_dense < 0 or self.w_bm25 < 0:
            raise ValueError(f"w_dense and w_bm25 must be >= 0; got {self.w_dense}, {self.w_bm25}.")
        if self.retrieval_mode == "hybrid" and self.w_dense == 0 and self.w_bm25 == 0:
            raise ValueError("In hybrid mode, at least one of w_dense or w_bm25 must be > 0.")
        if self.rerank_pool <= 0 or self.rerank_max_length <= 0:
            raise ValueError("rerank_pool and rerank_max_length must be > 0.")
        if self.score_threshold is not None:
            if not self.rerank:
                raise ValueError(
                    "score_threshold cannot be set when rerank=False (dense/RRF scores are uncalibrated)."
                )
            if not (0.0 <= self.score_threshold <= 1.0):
                raise ValueError(
                    f"score_threshold must be in [0.0, 1.0]; got {self.score_threshold}."
                )


@dataclass
class RetrievedChunk:
    """Single retrieved context unit (parent or child) with scores and provenance."""

    context_id: str
    parent_id: str
    child_ids: list[str]
    score: float
    text: str
    rerank_score: Optional[float] = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Structured retrieval output for a single query, compatible with Hybrid/Reranker hooks."""

    query: str
    contexts: list[str]
    chunks: list[RetrievedChunk]
    retrieved_ids: list[str]
    retrieved_child_ids: list[str]
    top_retrieval_score: Optional[float] = None
    top_rerank_score: Optional[float] = None

    def format_context(self, sep: str = "\n\n---\n\n") -> str:
        """Join retrieved context strings into a single prompt-ready block."""
        return sep.join(self.contexts)
