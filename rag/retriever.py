"""Retrievers and parent-child context resolution for Naive RAG and Hybrid RAG."""

from abc import ABC, abstractmethod
import gc
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import faiss

from .bm25 import BM25Index, bm25_tokenize_query
from .config import RAGConfig, RetrievalResult, RetrievedChunk
from .encoder import ViHealthBertEncoder
from .fusion import weighted_rrf


def _load_jsonl_map(path: Path, id_key: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"KB file not found: {path}")
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            records[rec[id_key]] = rec
    return records


def _validate_context_unit_compatibility(
    context_unit: str,
    children_by_id: Mapping[str, Mapping[str, Any]],
    kb_dir: Path,
) -> None:
    if context_unit != "child" or not children_by_id:
        return
    sample = next(iter(children_by_id.values()))
    if "text_for_dense" not in sample:
        raise ValueError(
            f"KB at '{kb_dir}' was built with compact children (missing 'text_for_dense') "
            "and only supports context_unit='parent'. Pass '--rag_context_unit parent'."
        )


def resolve_candidates_to_contexts(
    candidates: Sequence[tuple[str, float]],
    children_by_id: Mapping[str, Mapping[str, Any]],
    parents_by_id: Mapping[str, Mapping[str, Any]],
    top_k: int = 3,
    context_unit: str = "parent",
    reranker: Any = None,
    query: str = "",
    rerank_pool: Optional[int] = None,
) -> RetrievalResult:
    """Resolve child (child_id, score) candidates into deduplicated parent or child contexts."""
    if context_unit not in ("parent", "child"):
        raise ValueError(f"Invalid context_unit={context_unit!r}; expected 'parent' or 'child'.")

    chunks: list[RetrievedChunk] = []

    if context_unit == "parent":
        parent_best: dict[str, float] = {}
        parent_children: dict[str, list[tuple[str, float]]] = {}
        for cid, score in candidates:
            child_rec = children_by_id.get(cid)
            if child_rec is None:
                continue
            pid = child_rec["parent_id"]
            if pid not in parents_by_id:
                continue
            sc = float(score)
            if pid not in parent_best or sc > parent_best[pid]:
                parent_best[pid] = sc
            parent_children.setdefault(pid, []).append((cid, sc))

        sorted_pids = sorted(parent_best.keys(), key=lambda p: parent_best[p], reverse=True)
        if reranker is not None:
            limit_pool = sorted_pids[:rerank_pool] if rerank_pool is not None else sorted_pids
        else:
            limit_pool = sorted_pids[:top_k]
        for pid in limit_pool:
            p_rec = parents_by_id[pid]
            seen_cids: set[str] = set()
            ordered_cids: list[str] = []
            for cid, _ in sorted(parent_children[pid], key=lambda x: x[1], reverse=True):
                if cid not in seen_cids:
                    seen_cids.add(cid)
                    ordered_cids.append(cid)
            chunks.append(
                RetrievedChunk(
                    context_id=pid,
                    parent_id=pid,
                    child_ids=ordered_cids,
                    score=parent_best[pid],
                    text=p_rec["text_for_llm"],
                    meta={
                        "doc_id": p_rec.get("doc_id"),
                        "doc_type": p_rec.get("doc_type"),
                        "specialty": p_rec.get("specialty"),
                        "entity_name": p_rec.get("entity_name"),
                        "section_key": p_rec.get("section_key"),
                        "section_name": p_rec.get("section_name"),
                    },
                )
            )
    else:
        child_best: dict[str, float] = {}
        for cid, score in candidates:
            if cid not in children_by_id:
                continue
            sc = float(score)
            if cid not in child_best or sc > child_best[cid]:
                child_best[cid] = sc

        sorted_cids = sorted(child_best.keys(), key=lambda c: child_best[c], reverse=True)
        if reranker is not None:
            limit_pool = sorted_cids[:rerank_pool] if rerank_pool is not None else sorted_cids
        else:
            limit_pool = sorted_cids[:top_k]
        for cid in limit_pool:
            c_rec = children_by_id[cid]
            chunks.append(
                RetrievedChunk(
                    context_id=cid,
                    parent_id=c_rec["parent_id"],
                    child_ids=[cid],
                    score=child_best[cid],
                    text=c_rec["text_for_dense"],
                    meta={
                        "doc_id": c_rec.get("doc_id"),
                        "doc_type": c_rec.get("doc_type"),
                        "specialty": c_rec.get("specialty"),
                        "entity_name": c_rec.get("entity_name"),
                        "section_key": c_rec.get("section_key"),
                    },
                )
            )

    if reranker is not None and chunks:
        chunks = list(reranker.rerank(query, chunks, top_k=top_k))
    else:
        chunks = chunks[:top_k]

    contexts = [c.text for c in chunks]
    retrieved_ids = [c.context_id for c in chunks]
    retrieved_child_ids: list[str] = []
    seen_child: set[str] = set()
    for ch in chunks:
        for cid in ch.child_ids:
            if cid not in seen_child:
                seen_child.add(cid)
                retrieved_child_ids.append(cid)

    top_retrieval_score = chunks[0].score if chunks else None
    top_rerank_score = chunks[0].rerank_score if chunks else None

    return RetrievalResult(
        query=query,
        contexts=contexts,
        chunks=chunks,
        retrieved_ids=retrieved_ids,
        retrieved_child_ids=retrieved_child_ids,
        top_retrieval_score=top_retrieval_score,
        top_rerank_score=top_rerank_score,
    )


def apply_score_threshold(
    result: RetrievalResult,
    threshold: Optional[float],
) -> RetrievalResult:
    """Filter out chunks with rerank_score < threshold while preserving original top_rerank_score."""
    if threshold is None:
        return result
    if result.chunks and any(c.rerank_score is None for c in result.chunks):
        raise ValueError("Cannot apply score_threshold when rerank_score is None.")

    orig_top_rerank = result.top_rerank_score
    if orig_top_rerank is None and result.chunks:
        orig_top_rerank = max(float(c.rerank_score) for c in result.chunks)  # type: ignore[arg-type]

    thr = float(threshold)
    kept = [c for c in result.chunks if float(c.rerank_score) >= thr]  # type: ignore[arg-type]

    contexts = [c.text for c in kept]
    retrieved_ids = [c.context_id for c in kept]
    retrieved_child_ids: list[str] = []
    seen_child: set[str] = set()
    for ch in kept:
        for cid in ch.child_ids:
            if cid not in seen_child:
                seen_child.add(cid)
                retrieved_child_ids.append(cid)

    top_retrieval_score = kept[0].score if kept else result.top_retrieval_score
    return RetrievalResult(
        query=result.query,
        contexts=contexts,
        chunks=kept,
        retrieved_ids=retrieved_ids,
        retrieved_child_ids=retrieved_child_ids,
        top_retrieval_score=top_retrieval_score,
        top_rerank_score=orig_top_rerank,
    )


class BaseRetriever(ABC):
    """Abstract retriever interface shared by DenseRetriever and future HybridRetriever."""

    @abstractmethod
    def retrieve_batch(
        self,
        queries: Sequence[str],
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """Retrieve contexts for a batch of queries in input order."""

    def retrieve(self, query: str, top_k: Optional[int] = None) -> RetrievalResult:
        """Retrieve contexts for a single query."""
        return self.retrieve_batch([query], top_k=top_k)[0]

    def unload(self) -> None:
        """Optional hook to release encoder/reranker resources."""


class DenseRetriever(BaseRetriever):
    """FAISS IndexFlatIP dense retriever over ViHealthBERT child embeddings."""

    def __init__(
        self,
        config: RAGConfig,
        encoder: Optional[ViHealthBertEncoder] = None,
        reranker: Any = None,
    ) -> None:
        self.config = config
        self.reranker = reranker

        index_dir = Path(config.index_dir)
        kb_dir = Path(config.kb_dir)

        manifest_path = index_dir / "index_manifest.json"
        ids_path = index_dir / "child_ids.json"
        faiss_path = index_dir / "children_dense.faiss"

        if not manifest_path.exists() or not ids_path.exists() or not faiss_path.exists():
            raise FileNotFoundError(
                f"Incomplete dense index in '{index_dir}'. "
                "Run 'python -m rag.build_index' first."
            )

        with manifest_path.open("r", encoding="utf-8") as f:
            self.manifest: dict[str, Any] = json.load(f)
        with ids_path.open("r", encoding="utf-8") as f:
            self.child_ids: list[str] = json.load(f)
        self.index = faiss.read_index(str(faiss_path))

        self.children_by_id = _load_jsonl_map(kb_dir / "kb_children.jsonl", "child_id")
        _validate_context_unit_compatibility(config.context_unit, self.children_by_id, kb_dir)
        self.parents_by_id = _load_jsonl_map(kb_dir / "kb_parents.jsonl", "parent_id")

        n_manifest = self.manifest.get("n_children")
        if (
            len(self.child_ids) != self.index.ntotal
            or n_manifest != len(self.child_ids)
            or len(self.children_by_id) != n_manifest
        ):
            raise ValueError(
                f"Index manifest mismatch: index.ntotal={self.index.ntotal}, "
                f"child_ids={len(self.child_ids)}, manifest.n_children={n_manifest}, "
                f"kb_children.jsonl={len(self.children_by_id)}. "
                "Please rebuild the index with 'python -m rag.build_index'."
            )

        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = ViHealthBertEncoder(
                model_name=self.manifest.get("encoder_model", config.encoder_model),
                pooling=self.manifest.get("pooling", config.pooling),
                max_length=self.manifest.get("max_length", config.max_length),
                device=config.device,
            )

    def retrieve_batch(
        self,
        queries: Sequence[str],
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        if not queries:
            return []

        k = top_k if top_k is not None else self.config.top_k
        q_embs = self.encoder.encode_queries(queries, batch_size=self.config.batch_size)
        if self.index.ntotal == 0:
            return [
                RetrievalResult(
                    query=q,
                    contexts=[],
                    chunks=[],
                    retrieved_ids=[],
                    retrieved_child_ids=[],
                )
                for q in queries
            ]

        min_pool = k * 5 if self.config.context_unit == "parent" else k
        search_k = min(self.index.ntotal, max(self.config.search_k, min_pool))
        scores, indices = self.index.search(q_embs, search_k)

        results: list[RetrievalResult] = []
        for q, row_scores, row_indices in zip(queries, scores, indices):
            candidates: list[tuple[str, float]] = []
            for idx, sc in zip(row_indices, row_scores):
                if int(idx) < 0:
                    continue
                candidates.append((self.child_ids[int(idx)], float(sc)))
            results.append(
                resolve_candidates_to_contexts(
                    candidates=candidates,
                    children_by_id=self.children_by_id,
                    parents_by_id=self.parents_by_id,
                    top_k=k,
                    context_unit=self.config.context_unit,
                    reranker=self.reranker,
                    query=q,
                )
            )
        return results

    def unload(self) -> None:
        self.encoder.unload()


class HybridRetriever(BaseRetriever):
    """Unified Dense / BM25 / Weighted-RRF Hybrid retriever with optional Cross-Encoder reranking."""

    def __init__(
        self,
        config: RAGConfig,
        encoder: Optional[ViHealthBertEncoder] = None,
        bm25_index: Optional[BM25Index] = None,
        reranker: Any = None,
    ) -> None:
        self.config = config
        self.encoder: Optional[ViHealthBertEncoder] = None
        self.index: Any = None
        self.dense_manifest: Optional[dict[str, Any]] = None
        self.dense_child_ids: Optional[list[str]] = None
        self.bm25_index: Optional[BM25Index] = None
        self.bm25_child_ids: Optional[list[str]] = None

        kb_dir = Path(config.kb_dir)
        self.children_by_id = _load_jsonl_map(kb_dir / "kb_children.jsonl", "child_id")
        _validate_context_unit_compatibility(config.context_unit, self.children_by_id, kb_dir)
        self.parents_by_id = _load_jsonl_map(kb_dir / "kb_parents.jsonl", "parent_id")
        n_kb_children = len(self.children_by_id)

        mode = config.retrieval_mode
        if mode in ("dense", "hybrid"):
            index_dir = Path(config.index_dir)
            manifest_path = index_dir / "index_manifest.json"
            ids_path = index_dir / "child_ids.json"
            faiss_path = index_dir / "children_dense.faiss"

            if not manifest_path.exists() or not ids_path.exists() or not faiss_path.exists():
                raise FileNotFoundError(
                    f"Incomplete dense index in '{index_dir}'. "
                    "Run 'python -m rag.build_index' first."
                )

            with manifest_path.open("r", encoding="utf-8") as f:
                self.dense_manifest = json.load(f)
            with ids_path.open("r", encoding="utf-8") as f:
                self.dense_child_ids = json.load(f)
            self.index = faiss.read_index(str(faiss_path))

            n_dense_manifest = self.dense_manifest.get("n_children")
            if (
                len(self.dense_child_ids) != self.index.ntotal
                or n_dense_manifest != len(self.dense_child_ids)
                or n_kb_children != n_dense_manifest
            ):
                raise ValueError(
                    f"Dense index manifest mismatch: index.ntotal={self.index.ntotal}, "
                    f"child_ids={len(self.dense_child_ids)}, manifest.n_children={n_dense_manifest}, "
                    f"kb_children.jsonl={n_kb_children}. "
                    "Please rebuild the dense index with 'python -m rag.build_index'."
                )

            if encoder is not None:
                self.encoder = encoder
            else:
                self.encoder = ViHealthBertEncoder(
                    model_name=self.dense_manifest.get("encoder_model", config.encoder_model),
                    pooling=self.dense_manifest.get("pooling", config.pooling),
                    max_length=self.dense_manifest.get("max_length", config.max_length),
                    device=config.device,
                )

        if mode in ("bm25", "hybrid"):
            if bm25_index is not None:
                self.bm25_index = bm25_index
            else:
                self.bm25_index = BM25Index.load(config.bm25_dir)

            bm25_manifest_n = (
                self.bm25_index.manifest.get("n_children") if self.bm25_index.manifest else None
            )
            if self.bm25_index.n_docs != n_kb_children or (
                bm25_manifest_n is not None and bm25_manifest_n != n_kb_children
            ):
                raise ValueError(
                    f"BM25 index manifest mismatch: bm25.n_docs={self.bm25_index.n_docs}, "
                    f"manifest.n_children={bm25_manifest_n}, kb_children.jsonl={n_kb_children}. "
                    "Please rebuild BM25 with 'python -m rag.build_bm25 --kb-dir data/kb --index-dir data/kb/index'."
                )

            if self.bm25_index.child_ids is not None:
                self.bm25_child_ids = list(self.bm25_index.child_ids)
            elif self.dense_child_ids is not None:
                self.bm25_child_ids = list(self.dense_child_ids)
            else:
                self.bm25_child_ids = list(self.children_by_id.keys())

            if len(self.bm25_child_ids) != self.bm25_index.n_docs:
                raise ValueError(
                    f"BM25 child_ids length ({len(self.bm25_child_ids)}) != n_docs ({self.bm25_index.n_docs})."
                )

        if mode == "hybrid":
            assert self.dense_child_ids is not None and self.bm25_child_ids is not None
            if (
                len(self.dense_child_ids) != len(self.bm25_child_ids)
                or self.dense_child_ids != self.bm25_child_ids
            ):
                raise ValueError(
                    "Dense and BM25 child_ids are misaligned. "
                    "Please rebuild BM25 with 'python -m rag.build_bm25 --kb-dir data/kb --index-dir data/kb/index'."
                )

        if reranker is not None:
            self.reranker = reranker
        elif config.rerank:
            from .reranker import CrossEncoderReranker

            self.reranker = CrossEncoderReranker(
                model_name=config.reranker_model,
                device=config.rerank_device,
                max_length=config.rerank_max_length,
            )
        else:
            self.reranker = None

    def retrieve_batch(
        self,
        queries: Sequence[str],
        top_k: Optional[int] = None,
        apply_threshold: bool = True,
    ) -> list[RetrievalResult]:
        if not queries:
            return []

        k = top_k if top_k is not None else self.config.top_k
        min_pool = k * 5 if self.config.context_unit == "parent" else k
        base_search_k = max(self.config.search_k, min_pool)
        mode = self.config.retrieval_mode

        dense_candidates_per_q: list[list[tuple[str, float]]] = [[] for _ in queries]
        if mode in ("dense", "hybrid"):
            assert self.encoder is not None and self.index is not None and self.dense_child_ids is not None
            if self.index.ntotal > 0:
                q_embs = self.encoder.encode_queries(queries, batch_size=self.config.batch_size)
                d_search_k = min(self.index.ntotal, base_search_k)
                scores, indices = self.index.search(q_embs, d_search_k)
                for qi, (row_scores, row_indices) in enumerate(zip(scores, indices)):
                    cands: list[tuple[str, float]] = []
                    for idx, sc in zip(row_indices, row_scores):
                        if int(idx) < 0:
                            continue
                        cands.append((self.dense_child_ids[int(idx)], float(sc)))
                    dense_candidates_per_q[qi] = cands

        bm25_candidates_per_q: list[list[tuple[str, float]]] = [[] for _ in queries]
        if mode in ("bm25", "hybrid"):
            assert self.bm25_index is not None and self.bm25_child_ids is not None
            if self.bm25_index.n_docs > 0:
                b_search_k = min(self.bm25_index.n_docs, base_search_k)
                for qi, q in enumerate(queries):
                    q_tokens = bm25_tokenize_query(q)
                    hits = self.bm25_index.search(q_tokens, k=b_search_k)
                    bm25_candidates_per_q[qi] = [
                        (self.bm25_child_ids[row_idx], float(sc)) for row_idx, sc in hits
                    ]

        results: list[RetrievalResult] = []
        for qi, q in enumerate(queries):
            if mode == "dense":
                candidates = dense_candidates_per_q[qi]
            elif mode == "bm25":
                candidates = bm25_candidates_per_q[qi]
            else:
                candidates = weighted_rrf(
                    {
                        "dense": dense_candidates_per_q[qi],
                        "bm25": bm25_candidates_per_q[qi],
                    },
                    weights={"dense": self.config.w_dense, "bm25": self.config.w_bm25},
                    k_rrf=self.config.rrf_k,
                )

            res = resolve_candidates_to_contexts(
                candidates=candidates,
                children_by_id=self.children_by_id,
                parents_by_id=self.parents_by_id,
                top_k=k,
                context_unit=self.config.context_unit,
                reranker=self.reranker,
                query=q,
                rerank_pool=self.config.rerank_pool,
            )
            if apply_threshold and self.config.score_threshold is not None:
                res = apply_score_threshold(res, self.config.score_threshold)
            results.append(res)
        return results

    def unload(self) -> None:
        if self.encoder is not None and hasattr(self.encoder, "unload"):
            self.encoder.unload()
            self.encoder = None
        if self.reranker is not None and hasattr(self.reranker, "unload"):
            self.reranker.unload()
            self.reranker = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
