"""Pure-NumPy Okapi BM25 sparse retriever and Vietnamese word-segmented tokenizer."""

from array import array
from collections import Counter
import json
from pathlib import Path
from typing import Any, Optional, Sequence
import unicodedata

import numpy as np


def bm25_tokenize_doc(seg_text: str) -> list[str]:
    """Normalize NFC, lowercase, split whitespace, keep _ compounds, drop pure-punctuation tokens."""
    if not seg_text:
        return []
    norm = unicodedata.normalize("NFC", seg_text).lower()
    return [tok for tok in norm.split() if any(ch.isalnum() for ch in tok)]


def bm25_tokenize_query(query: str) -> list[str]:
    """Segment a raw Vietnamese query with underthesea and apply BM25 token normalization."""
    if not query:
        return []
    from chunking.tokenize_vi import segment_vi

    return bm25_tokenize_doc(segment_vi(query))


class BM25Index:
    """CSR-backed Okapi BM25 inverted index using Lucene positive IDF."""

    def __init__(
        self,
        vocab: dict[str, int],
        indptr: np.ndarray,
        doc_idx: np.ndarray,
        tf: np.ndarray,
        doc_len: np.ndarray,
        k1: float = 1.2,
        b: float = 0.75,
        avgdl: Optional[float] = None,
        child_ids: Optional[Sequence[str]] = None,
        manifest: Optional[dict[str, Any]] = None,
        stopwords: Optional[Sequence[str]] = None,
    ) -> None:
        self.vocab = dict(vocab)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.doc_idx = np.asarray(doc_idx, dtype=np.int32)
        self.tf = np.asarray(tf, dtype=np.float32)
        self.doc_len = np.asarray(doc_len, dtype=np.float32)
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = int(self.doc_len.shape[0])
        self.avgdl = (
            float(avgdl)
            if avgdl is not None
            else (float(self.doc_len.mean()) if self.n_docs > 0 else 0.0)
        )
        self.child_ids = list(child_ids) if child_ids is not None else None
        self.manifest = dict(manifest) if manifest is not None else {}

        if stopwords is not None:
            self.stopwords: frozenset[str] = frozenset(str(w) for w in stopwords if w)
        else:
            raw_sw = self.manifest.get("stopwords")
            self.stopwords = frozenset(str(w) for w in raw_sw if w) if raw_sw else frozenset()

        if self.n_docs > 0 and len(self.indptr) > 1:
            df = (self.indptr[1:] - self.indptr[:-1]).astype(np.float64)
            self.idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        else:
            self.idf = np.zeros((0,), dtype=np.float32)

    @classmethod
    def build(
        cls,
        docs_tokens: Sequence[Sequence[str]],
        k1: float = 1.2,
        b: float = 0.75,
        child_ids: Optional[Sequence[str]] = None,
        stopwords: Optional[Sequence[str]] = None,
    ) -> "BM25Index":
        if child_ids is not None and len(child_ids) != len(docs_tokens):
            raise ValueError(
                f"child_ids length ({len(child_ids)}) != docs_tokens length ({len(docs_tokens)})."
            )

        sw = frozenset(str(w) for w in stopwords if w) if stopwords else frozenset()
        n_docs = len(docs_tokens)
        doc_len = np.zeros(n_docs, dtype=np.float32)

        postings_doc: dict[str, array] = {}
        postings_tf: dict[str, array] = {}
        for doc_i, toks in enumerate(docs_tokens):
            if not toks:
                continue
            if sw:
                filtered = [t for t in toks if t not in sw]
                if not filtered:
                    continue
                doc_len[doc_i] = float(len(filtered))
                counts = Counter(filtered)
            else:
                doc_len[doc_i] = float(len(toks))
                counts = Counter(toks)
            for term, cnt in counts.items():
                d_arr = postings_doc.get(term)
                if d_arr is None:
                    d_arr = array("i")
                    t_arr = array("f")
                    postings_doc[term] = d_arr
                    postings_tf[term] = t_arr
                else:
                    t_arr = postings_tf[term]
                d_arr.append(doc_i)
                t_arr.append(float(cnt))

        avgdl = float(doc_len.mean()) if n_docs > 0 else 0.0
        sorted_terms = sorted(postings_doc.keys())
        vocab: dict[str, int] = {term: tid for tid, term in enumerate(sorted_terms)}

        indptr = np.zeros(len(sorted_terms) + 1, dtype=np.int64)
        total_nnz = sum(len(postings_doc[t]) for t in sorted_terms)
        doc_idx = np.empty(total_nnz, dtype=np.int32)
        tf = np.empty(total_nnz, dtype=np.float32)

        cursor = 0
        for tid, term in enumerate(sorted_terms):
            d_arr = postings_doc.pop(term)
            t_arr = postings_tf.pop(term)
            n = len(d_arr)
            end = cursor + n
            indptr[tid] = cursor
            doc_idx[cursor:end] = np.frombuffer(d_arr, dtype=np.int32)
            tf[cursor:end] = np.frombuffer(t_arr, dtype=np.float32)
            cursor = end
        indptr[len(sorted_terms)] = cursor

        return cls(
            vocab=vocab,
            indptr=indptr,
            doc_idx=doc_idx,
            tf=tf,
            doc_len=doc_len,
            k1=k1,
            b=b,
            avgdl=avgdl,
            child_ids=child_ids,
            stopwords=sw,
        )

    def search(self, query_tokens: Sequence[str], k: int = 50) -> list[tuple[int, float]]:
        """Score documents against query_tokens and return top-k (row_idx, score) pairs."""
        if self.n_docs == 0 or self.avgdl <= 0.0 or k <= 0 or not query_tokens:
            return []

        if self.stopwords:
            effective_tokens: Sequence[str] = [tok for tok in query_tokens if tok not in self.stopwords]
            if not effective_tokens:
                return []
        else:
            effective_tokens = query_tokens

        scores = np.zeros(self.n_docs, dtype=np.float32)
        for tok in effective_tokens:
            tid = self.vocab.get(tok)
            if tid is None:
                continue
            start = int(self.indptr[tid])
            end = int(self.indptr[tid + 1])
            if start == end:
                continue
            d = self.doc_idx[start:end]
            f = self.tf[start:end]
            denom = f + self.k1 * (1.0 - self.b + self.b * (self.doc_len[d] / self.avgdl))
            term_scores = self.idf[tid] * (f * (self.k1 + 1.0)) / denom
            np.add.at(scores, d, term_scores)

        nonzero = np.flatnonzero(scores > 0.0)
        if nonzero.size == 0:
            return []

        if nonzero.size > k:
            top_local = np.argpartition(-scores[nonzero], k - 1)[:k]
            cand_indices = nonzero[top_local]
        else:
            cand_indices = nonzero

        ordered = sorted(
            (int(idx) for idx in cand_indices),
            key=lambda idx: (-float(scores[idx]), idx),
        )
        return [(idx, float(scores[idx])) for idx in ordered[:k]]

    def save(
        self,
        bm25_dir: str | Path,
        extra_manifest: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        out_dir = Path(bm25_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        with (out_dir / "vocab.json").open("w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)
        np.savez(
            out_dir / "postings.npz",
            indptr=self.indptr,
            doc_idx=self.doc_idx,
            tf=self.tf,
        )
        np.save(out_dir / "doc_len.npy", self.doc_len)

        if self.child_ids is not None:
            with (out_dir / "child_ids.json").open("w", encoding="utf-8") as f:
                json.dump(self.child_ids, f, ensure_ascii=False)

        manifest: dict[str, Any] = {
            "n_children": self.n_docs,
            "vocab_size": len(self.vocab),
            "nnz": int(self.doc_idx.shape[0]),
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
        }
        if self.stopwords:
            manifest["stopwords"] = sorted(self.stopwords)
        if extra_manifest:
            manifest.update(extra_manifest)
        self.manifest = manifest

        with (out_dir / "bm25_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        return manifest

    @classmethod
    def load(cls, bm25_dir: str | Path) -> "BM25Index":
        idx_dir = Path(bm25_dir)
        vocab_path = idx_dir / "vocab.json"
        postings_path = idx_dir / "postings.npz"
        doc_len_path = idx_dir / "doc_len.npy"
        manifest_path = idx_dir / "bm25_manifest.json"
        child_ids_path = idx_dir / "child_ids.json"

        if (
            not vocab_path.exists()
            or not postings_path.exists()
            or not doc_len_path.exists()
            or not manifest_path.exists()
        ):
            raise FileNotFoundError(
                f"Incomplete BM25 index in '{idx_dir}'. "
                "Run 'python -m rag.build_bm25 --kb-dir data/kb --index-dir data/kb/index' first."
            )

        with vocab_path.open("r", encoding="utf-8") as f:
            vocab = json.load(f)
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        doc_len = np.load(doc_len_path)
        with np.load(postings_path) as data:
            indptr = np.array(data["indptr"], dtype=np.int64)
            doc_idx = np.array(data["doc_idx"], dtype=np.int32)
            tf = np.array(data["tf"], dtype=np.float32)

        child_ids: Optional[list[str]] = None
        if child_ids_path.exists():
            with child_ids_path.open("r", encoding="utf-8") as f:
                child_ids = json.load(f)

        if len(doc_len) != manifest.get("n_children"):
            raise ValueError(
                f"BM25 manifest mismatch: doc_len={len(doc_len)} vs manifest.n_children={manifest.get('n_children')}."
            )
        if child_ids is not None and len(child_ids) != len(doc_len):
            raise ValueError(
                f"BM25 child_ids mismatch: child_ids={len(child_ids)} vs doc_len={len(doc_len)}."
            )

        return cls(
            vocab=vocab,
            indptr=indptr,
            doc_idx=doc_idx,
            tf=tf,
            doc_len=doc_len,
            k1=manifest.get("k1", 1.2),
            b=manifest.get("b", 0.75),
            avgdl=manifest.get("avgdl"),
            child_ids=child_ids,
            manifest=manifest,
            stopwords=manifest.get("stopwords"),
        )
