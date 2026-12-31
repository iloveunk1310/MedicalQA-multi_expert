#!/usr/bin/env python3
"""Multi-mode CPU-only KB assembler merging KL2026 prebuilt indices with the base KB.

Reuses existing float32[N, 768] IndexFlatIP vectors directly via streaming binary I/O
(0 GPU seconds, no ViHealthBERT or underthesea required), synchronizes BM25 stopwords
via bm25_manifest.json, writes compact kb_children.jsonl, and enforces strict invariants.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import pickle
import re
import struct
import sys
import time
from typing import Any, Optional, Sequence
import unicodedata

import numpy as np

# Ensure repository root is importable when run as `python scripts/assemble_kl2026_kb.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rag.bm25 import BM25Index, bm25_tokenize_doc

KL2026_PREFIX = "kl26__"
VALID_MODES = ("kl2026", "base", "unified")
VALID_KL_SOURCES = ("vinmec", "drug_monograph", "drug_product")
VALID_BASE_SOURCES = ("byt", "duocthu", "vimedaqa")
VALID_STOPWORDS_MODES = ("auto", "kl2026", "none")

# Exact 37 Vietnamese stopwords from KL_2026_CTTT3_08_MaNguon/2026_KL_CTTT3_08/src/src/config.py
KL2026_STOPWORDS: frozenset[str] = frozenset(
    {
        "và",
        "của",
        "với",
        "có",
        "là",
        "được",
        "cho",
        "từ",
        "để",
        "trong",
        "các",
        "một",
        "những",
        "như",
        "khi",
        "đã",
        "về",
        "không",
        "này",
        "nhiều",
        "thì",
        "nên",
        "cũng",
        "vào",
        "ra",
        "trên",
        "do",
        "nhưng",
        "hay",
        "lại",
        "hoặc",
        "người",
        "sau",
        "trước",
        "đến",
        "nếu",
        "theo",
    }
)

KL2026_SOURCE_SPECS: dict[str, dict[str, str]] = {
    "vinmec": {
        "doc_type": "vinmec_article",
        "source_label": "Cẩm nang Y khoa (Vinmec)",
        "prefix_tpl": "[Nguồn: Cẩm nang Y khoa (Vinmec) | Bài viết: {entity}]",
        "specialty": "Cẩm nang Y khoa",
    },
    "drug_monograph": {
        "doc_type": "tbd_drug_monograph",
        "source_label": "Chuyên luận Hoạt chất (Thuốc Biệt Dược)",
        "prefix_tpl": "[Nguồn: Thuốc Biệt Dược (Hoạt chất) | Hoạt chất: {entity}]",
        "specialty": "Dược lý - Hoạt chất",
    },
    "drug_product": {
        "doc_type": "tbd_drug_product",
        "source_label": "Danh mục Thuốc đăng ký (Thuốc Biệt Dược)",
        "prefix_tpl": "[Nguồn: Thuốc Biệt Dược (Thuốc đăng ký) | Thuốc: {entity}]",
        "specialty": "Dược phẩm - Thuốc đăng ký",
    },
}

_BASE_DOC_TYPE_MAP: dict[str, str] = {
    "clinical_guideline": "byt",
    "technical_procedure": "byt",
    "surgical_procedure": "byt",
    "drug_monograph": "duocthu",
    "vimedaqa_article": "vimedaqa",
}

FAISS_FLAT_HEADER_SIZE = 45
FAISS_FOURCC_IXFI = b"IxFI"
EXPECTED_DIM = 768
DEFAULT_ENCODER_MODEL = "demdecuong/vihealthbert-base-word"
DEFAULT_POOLING = "mean"
DEFAULT_MAX_LENGTH = 256

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:?!%)])")
_SPACE_AFTER_OPEN_PAREN_RE = re.compile(r"(\()\s+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_HASH3_HEADING_RE = re.compile(r"\s*#\s+#\s+#\s+")
_HASH2_HEADING_RE = re.compile(r"\s*#\s+#\s+")


# ---------------------------------------------------------------------------
# Standalone unpickler for KL2026 src.preprocessing.chunker.Chunk
# ---------------------------------------------------------------------------


@dataclass
class _KL2026Chunk:
    """Lightweight replacement for KL2026 Chunk that drops heavy token lists on unpickle."""

    chunk_id: str = ""
    doc_id: Any = ""
    text: str = ""
    start_idx: int = 0
    end_idx: int = 0
    chunk_type: str = "parent"
    parent_id: Optional[str] = None

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.chunk_id = str(state.get("chunk_id", ""))
            self.doc_id = state.get("doc_id", "")
            raw_text = state.get("text")
            if raw_text:
                self.text = str(raw_text)
            else:
                tokens = state.get("tokens")
                self.text = " ".join(str(t) for t in tokens) if tokens else ""
            self.start_idx = int(state.get("start_idx", 0) or 0)
            self.end_idx = int(state.get("end_idx", 0) or 0)
            self.chunk_type = str(state.get("chunk_type", "parent"))
            self.parent_id = state.get("parent_id")
            # Intentionally drop `tokens` immediately to minimize peak RAM.
        else:
            raise pickle.UnpicklingError(f"Unsupported Chunk state type: {type(state).__name__}")


class _KL2026Unpickler(pickle.Unpickler):
    """Unpickles KL2026 Chunk objects without requiring underthesea or the legacy repo on sys.path."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "src.preprocessing.chunker" and name == "Chunk":
            return _KL2026Chunk
        return super().find_class(module, name)


def load_kl2026_pickle(path: Path) -> Any:
    """Load a KL2026 pickle file using the standalone Chunk unpickler."""
    with path.open("rb") as f:
        return _KL2026Unpickler(f).load()


# ---------------------------------------------------------------------------
# Text formatting & ID helpers
# ---------------------------------------------------------------------------


def detokenize_underthesea(text: str) -> str:
    """Convert underthesea underscore-joined tokens into natural spaced Vietnamese text."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFC", text).replace("_", " ")
    norm = _MULTI_SPACE_RE.sub(" ", norm).strip()
    norm = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", norm)
    norm = _SPACE_AFTER_OPEN_PAREN_RE.sub(r"\1", norm)
    norm = _HASH3_HEADING_RE.sub("\n### ", norm)
    norm = _HASH2_HEADING_RE.sub("\n## ", norm)
    return norm.strip()


def _format_kl_doc_id(raw_doc_id: Any) -> str:
    s = str(raw_doc_id).strip()
    if s.startswith(KL2026_PREFIX):
        return s
    if s.startswith("doc"):
        return f"{KL2026_PREFIX}{s}"
    return f"{KL2026_PREFIX}doc{s}"


def _format_kl_id(raw_id: Any) -> str:
    s = str(raw_id).strip()
    if s.startswith(KL2026_PREFIX):
        return s
    return f"{KL2026_PREFIX}{s}"


def _resolve_kl_entity(source: str, meta: dict[str, Any], raw_doc_id: Any) -> str:
    title = str(meta.get("title") or "").strip()
    drug_name = str(meta.get("drug_name") or "").strip()
    if source == "vinmec":
        return title or str(raw_doc_id)
    return drug_name or title or str(raw_doc_id)


def build_kl2026_parent_record(chunk: _KL2026Chunk, meta: dict[str, Any]) -> dict[str, Any]:
    """Convert a KL2026 parent Chunk and doc metadata into a kb_parents.jsonl record."""
    source = str(meta.get("source") or "").strip()
    spec = KL2026_SOURCE_SPECS[source]
    raw_doc_id = chunk.doc_id
    entity = _resolve_kl_entity(source, meta, raw_doc_id)
    contextual_prefix = spec["prefix_tpl"].format(entity=entity)
    natural_text = detokenize_underthesea(chunk.text)
    text_for_llm = f"{contextual_prefix}\n{natural_text}" if natural_text else contextual_prefix
    section_types = meta.get("section_types") or []
    section_key = str(section_types[0]) if section_types else "general"

    return {
        "parent_id": _format_kl_id(chunk.chunk_id),
        "doc_id": _format_kl_doc_id(raw_doc_id),
        "doc_type": spec["doc_type"],
        "source": spec["source_label"],
        "decision_number": None,
        "effective_date": None,
        "specialty": [spec["specialty"]],
        "entity_name": entity,
        "section_key": section_key,
        "section_name": entity,
        "contextual_prefix": contextual_prefix,
        "text": natural_text,
        "text_for_llm": text_for_llm,
        "word_count": len(natural_text.split()) if natural_text else 0,
        "part_index": 1,
        "n_parts": 1,
        "meta": {
            "kl_source": source,
            "url": meta.get("url") or "",
            "section_types": list(section_types),
            "kl_raw_doc_id": str(raw_doc_id),
        },
    }


def _compact_child_record(
    *,
    child_id: str,
    parent_id: str,
    doc_id: str,
    doc_type: str,
    specialty: Any,
    entity_name: str,
    section_key: str,
) -> dict[str, Any]:
    """Emit a compact kb_children.jsonl record without redundant dense/raw text fields."""
    return {
        "child_id": child_id,
        "parent_id": parent_id,
        "doc_id": doc_id,
        "doc_type": doc_type,
        "specialty": specialty,
        "entity_name": entity_name,
        "section_key": section_key,
    }


def classify_base_source(rec: dict[str, Any]) -> str:
    """Classify a base KB record into 'byt', 'duocthu', or 'vimedaqa'."""
    doc_type = str(rec.get("doc_type") or "").strip()
    mapped = _BASE_DOC_TYPE_MAP.get(doc_type)
    if mapped is not None:
        return mapped
    cid = str(rec.get("child_id") or rec.get("parent_id") or "")
    if cid.startswith("byt_"):
        return "byt"
    if cid.startswith("DTQGVN2018_"):
        return "duocthu"
    if cid.startswith("VMAQA_"):
        return "vimedaqa"
    raise ValueError(f"Unrecognized base KB source for record doc_type={doc_type!r}, id={cid!r}")


# ---------------------------------------------------------------------------
# Streaming binary FAISS IndexFlatIP (IxFI) slicing & concatenation
# ---------------------------------------------------------------------------


def read_ixfi_header(path: Path, expected_dim: int = EXPECTED_DIM) -> dict[str, Any]:
    """Read and strictly validate a 45-byte FAISS IndexFlatIP (IxFI) binary header."""
    if not path.exists():
        raise FileNotFoundError(f"FAISS index file not found: {path}")
    file_size = path.stat().st_size
    if file_size < FAISS_FLAT_HEADER_SIZE:
        raise ValueError(
            f"FAISS index '{path}' is too small ({file_size} bytes < {FAISS_FLAT_HEADER_SIZE})."
        )
    with path.open("rb") as f:
        hdr = f.read(FAISS_FLAT_HEADER_SIZE)

    fourcc = hdr[0:4]
    d = struct.unpack("<i", hdr[4:8])[0]
    ntotal = struct.unpack("<q", hdr[8:16])[0]
    is_trained = hdr[32]
    metric_type = struct.unpack("<i", hdr[33:37])[0]
    code_count = struct.unpack("<Q", hdr[37:45])[0]

    if fourcc != FAISS_FOURCC_IXFI:
        raise ValueError(
            f"Unsupported FAISS format in '{path}': fourcc={fourcc!r}, expected {FAISS_FOURCC_IXFI!r}."
        )
    if d != expected_dim:
        raise ValueError(f"FAISS dim mismatch in '{path}': d={d}, expected {expected_dim}.")
    if ntotal < 0:
        raise ValueError(f"Invalid negative ntotal={ntotal} in '{path}'.")
    if metric_type != 0:
        raise ValueError(
            f"Unsupported FAISS metric_type={metric_type} in '{path}'; expected 0 (INNER_PRODUCT)."
        )
    if code_count != ntotal * d:
        raise ValueError(
            f"FAISS header code_count mismatch in '{path}': code_count={code_count} != ntotal*d={ntotal * d}."
        )
    expected_size = FAISS_FLAT_HEADER_SIZE + ntotal * d * 4
    if file_size != expected_size:
        raise ValueError(
            f"FAISS file size mismatch in '{path}': size={file_size} != expected={expected_size}."
        )

    return {
        "raw_header": hdr,
        "fourcc": fourcc,
        "d": d,
        "ntotal": ntotal,
        "is_trained": int(is_trained),
        "metric_type": int(metric_type),
        "code_count": int(code_count),
        "file_size": file_size,
    }


def make_ixfi_header(template_hdr: bytes, new_ntotal: int, d: int = EXPECTED_DIM) -> bytes:
    """Clone a 45-byte IxFI header with updated ntotal (bytes 8..16) and code_count (bytes 37..45)."""
    if len(template_hdr) != FAISS_FLAT_HEADER_SIZE:
        raise ValueError(f"Expected {FAISS_FLAT_HEADER_SIZE}-byte template header.")
    buf = bytearray(template_hdr)
    struct.pack_into("<q", buf, 8, int(new_ntotal))
    struct.pack_into("<Q", buf, 37, int(new_ntotal) * int(d))
    return bytes(buf)


def stream_concat_ixfi(
    source_slices: Sequence[tuple[Path, Sequence[int]]],
    out_path: Path,
    expected_dim: int = EXPECTED_DIM,
    chunk_rows: int = 8192,
) -> dict[str, Any]:
    """Slice and concatenate float32[N, d] rows from IxFI files in streaming chunks."""
    if not source_slices:
        raise ValueError("source_slices must not be empty.")

    infos: list[tuple[Path, dict[str, Any], Sequence[int]]] = []
    total_rows = 0
    for src_path, row_indices in source_slices:
        if not row_indices:
            continue
        info = read_ixfi_header(src_path, expected_dim=expected_dim)
        infos.append((src_path, info, row_indices))
        total_rows += len(row_indices)

    if not infos or total_rows == 0:
        raise ValueError("No FAISS vector rows selected to write.")

    template_hdr = infos[0][1]["raw_header"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_hdr = make_ixfi_header(template_hdr, total_rows, d=expected_dim)
    row_bytes = expected_dim * 4

    with out_path.open("wb") as out_f:
        out_f.write(new_hdr)
        for src_path, info, row_indices in infos:
            ntotal = info["ntotal"]
            n_sel = len(row_indices)
            is_full_sequential = (
                n_sel == ntotal
                and row_indices[0] == 0
                and row_indices[-1] == ntotal - 1
                and all(row_indices[i] == i for i in range(n_sel))
            )
            if is_full_sequential:
                bytes_to_copy = ntotal * row_bytes
                copy_buf_size = chunk_rows * row_bytes
                with src_path.open("rb") as src_f:
                    src_f.seek(FAISS_FLAT_HEADER_SIZE)
                    remaining = bytes_to_copy
                    while remaining > 0:
                        chunk = src_f.read(min(copy_buf_size, remaining))
                        if not chunk:
                            raise IOError(f"Unexpected EOF while copying '{src_path}'.")
                        out_f.write(chunk)
                        remaining -= len(chunk)
            else:
                mm = np.memmap(
                    src_path,
                    dtype=np.float32,
                    mode="r",
                    offset=FAISS_FLAT_HEADER_SIZE,
                    shape=(ntotal, expected_dim),
                )
                try:
                    idx_arr = np.asarray(row_indices, dtype=np.int64)
                    if idx_arr.min() < 0 or idx_arr.max() >= ntotal:
                        raise IndexError(
                            f"Row index out of bounds for '{src_path}' (ntotal={ntotal})."
                        )
                    for start in range(0, n_sel, chunk_rows):
                        batch_idx = idx_arr[start : start + chunk_rows]
                        block = np.ascontiguousarray(mm[batch_idx], dtype=np.float32)
                        out_f.write(block.tobytes())
                finally:
                    del mm

    return read_ixfi_header(out_path, expected_dim=expected_dim)


# ---------------------------------------------------------------------------
# Argument parsing & validation
# ---------------------------------------------------------------------------


def parse_source_list(raw: str, valid_sources: Sequence[str], flag_name: str) -> list[str]:
    """Parse a comma-separated source list ('all' or subset of valid_sources)."""
    cleaned = (raw or "").strip()
    if not cleaned:
        raise ValueError(
            f"{flag_name} must not be empty. Valid values: {', '.join(valid_sources)} or 'all'."
        )
    parts = [p.strip().lower() for p in cleaned.split(",") if p.strip()]
    if not parts:
        raise ValueError(
            f"{flag_name} must not be empty. Valid values: {', '.join(valid_sources)} or 'all'."
        )
    if "all" in parts:
        return list(valid_sources)

    unknown = [p for p in parts if p not in valid_sources]
    if unknown:
        raise ValueError(
            f"Invalid {flag_name}: {', '.join(unknown)}. "
            f"Valid values: {', '.join(valid_sources)} or 'all'."
        )
    # Preserve deterministic canonical order without duplicates
    selected = set(parts)
    return [s for s in valid_sources if s in selected]


def resolve_bm25_stopwords(mode: str, has_kl2026: bool) -> frozenset[str]:
    """Resolve effective BM25 stopword set for the requested mode."""
    if mode == "none":
        return frozenset()
    if mode == "kl2026":
        return KL2026_STOPWORDS
    if mode == "auto":
        return KL2026_STOPWORDS if has_kl2026 else frozenset()
    raise ValueError(f"Invalid bm25_stopwords={mode!r}; expected one of {VALID_STOPWORDS_MODES}.")


def validate_and_resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI inputs early before reading heavy pickle/FAISS files."""
    mode = args.mode
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid --mode={mode!r}; expected one of {VALID_MODES}.")

    base_kb_dir = Path(args.base_kb_dir)
    base_index_dir = Path(args.base_index_dir) if args.base_index_dir else base_kb_dir / "index"
    kl_indices_dir = Path(args.kl_indices_dir) if args.kl_indices_dir else None
    out_dir = Path(args.out_dir)

    use_base = mode in ("base", "unified")
    use_kl = mode in ("kl2026", "unified")

    out_resolved = out_dir.resolve()
    base_resolved = base_kb_dir.resolve()
    if out_resolved == base_resolved and not args.allow_overwrite_base:
        raise ValueError(
            f"Refusing to overwrite --base-kb-dir ('{base_kb_dir}') directly. "
            "Choose a separate --out-dir or pass --allow-overwrite-base explicitly."
        )
    if kl_indices_dir is not None and out_resolved == kl_indices_dir.resolve():
        raise ValueError(
            f"Refusing to overwrite --kl-indices-dir ('{kl_indices_dir}') directly. "
            "Choose a separate --out-dir."
        )

    base_sources = (
        parse_source_list(args.base_sources, VALID_BASE_SOURCES, "--base-sources")
        if use_base
        else []
    )
    kl_sources = (
        parse_source_list(args.kl_sources, VALID_KL_SOURCES, "--kl-sources")
        if use_kl
        else []
    )

    if use_base and not base_sources:
        raise ValueError("No base sources selected.")
    if use_kl and not kl_sources:
        raise ValueError("No KL2026 sources selected.")
    if use_kl and kl_indices_dir is None:
        raise ValueError(f"--kl-indices-dir is required for --mode {mode}.")

    # Verify required input files exist before heavy processing
    if use_base:
        for req in (
            base_kb_dir / "kb_parents.jsonl",
            base_kb_dir / "kb_children.jsonl",
            base_index_dir / "children_dense.faiss",
            base_index_dir / "child_ids.json",
        ):
            if not req.exists():
                raise FileNotFoundError(f"Missing required base KB input file: {req}")

    if use_kl:
        assert kl_indices_dir is not None
        for req in (
            kl_indices_dir / "faiss_index.bin",
            kl_indices_dir / "faiss_docstore.pkl",
            kl_indices_dir / "parent_chunks.pkl",
            kl_indices_dir / "tokenized_corpus.pkl",
        ):
            if not req.exists():
                raise FileNotFoundError(f"Missing required KL2026 input file: {req}")

    active_stopwords = resolve_bm25_stopwords(args.bm25_stopwords, has_kl2026=use_kl)

    return {
        "mode": mode,
        "use_base": use_base,
        "use_kl": use_kl,
        "base_kb_dir": base_kb_dir,
        "base_index_dir": base_index_dir,
        "kl_indices_dir": kl_indices_dir,
        "out_dir": out_dir,
        "base_sources": base_sources,
        "kl_sources": kl_sources,
        "bm25_stopwords_mode": args.bm25_stopwords,
        "active_stopwords": active_stopwords,
        "k1": float(args.k1),
        "b": float(args.b),
        "dry_run": bool(args.dry_run),
    }


# ---------------------------------------------------------------------------
# Core assembly pipeline
# ---------------------------------------------------------------------------


def _filter_tokens(tokens: Sequence[str], stopwords: frozenset[str]) -> list[str]:
    if not stopwords:
        return list(tokens)
    return [t for t in tokens if t not in stopwords]


def assemble_kb(cfg: dict[str, Any]) -> dict[str, Any]:
    """Assemble base/kl2026/unified KB, FAISS IndexFlatIP, and CSR BM25 index on CPU."""
    t0 = time.perf_counter()
    mode: str = cfg["mode"]
    use_base: bool = cfg["use_base"]
    use_kl: bool = cfg["use_kl"]
    base_kb_dir: Path = cfg["base_kb_dir"]
    base_index_dir: Path = cfg["base_index_dir"]
    kl_indices_dir: Optional[Path] = cfg["kl_indices_dir"]
    out_dir: Path = cfg["out_dir"]
    base_sources: list[str] = cfg["base_sources"]
    base_source_set = set(base_sources)
    kl_sources: list[str] = cfg["kl_sources"]
    kl_source_set = set(kl_sources)
    active_stopwords: frozenset[str] = cfg["active_stopwords"]
    dry_run: bool = cfg["dry_run"]

    by_source_children: Counter[str] = Counter()
    by_source_parents: dict[str, set[str]] = {}
    by_source_docs: dict[str, set[str]] = {}

    def _track(src_key: str, doc_id: str, parent_id: str) -> None:
        by_source_children[src_key] += 1
        by_source_parents.setdefault(src_key, set()).add(parent_id)
        by_source_docs.setdefault(src_key, set()).add(doc_id)

    # ---- Step 1: Scan base KB (if enabled) ----
    base_selected_rows: list[int] = []
    base_compact_children: list[dict[str, Any]] = []
    selected_base_parent_ids: set[str] = set()
    base_tokens_by_sel_idx: list[list[str]] = []
    base_faiss_path: Optional[Path] = None

    if use_base:
        base_faiss_path = base_index_dir / "children_dense.faiss"
        base_hdr = read_ixfi_header(base_faiss_path, expected_dim=EXPECTED_DIM)
        with (base_index_dir / "child_ids.json").open("r", encoding="utf-8") as f:
            base_child_ids: list[str] = json.load(f)
        if len(base_child_ids) != base_hdr["ntotal"]:
            raise ValueError(
                f"Base child_ids length ({len(base_child_ids)}) != FAISS ntotal ({base_hdr['ntotal']})."
            )
        base_row_by_cid = {cid: idx for idx, cid in enumerate(base_child_ids)}

        base_items: list[tuple[int, dict[str, Any], Optional[list[str]]]] = []
        with (base_kb_dir / "kb_children.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                src = classify_base_source(rec)
                if src not in base_source_set:
                    continue
                cid = rec["child_id"]
                row_idx = base_row_by_cid.get(cid)
                if row_idx is None:
                    raise ValueError(f"Base child_id '{cid}' missing from base child_ids.json.")
                pid = rec["parent_id"]
                doc_id = str(rec.get("doc_id") or "")
                compact = _compact_child_record(
                    child_id=cid,
                    parent_id=pid,
                    doc_id=doc_id,
                    doc_type=str(rec.get("doc_type") or ""),
                    specialty=rec.get("specialty"),
                    entity_name=str(rec.get("entity_name") or ""),
                    section_key=str(rec.get("section_key") or ""),
                )
                toks: Optional[list[str]] = None
                if not dry_run:
                    raw_seg = rec.get("text_for_dense_seg") or rec.get("text_for_dense") or ""
                    toks = _filter_tokens(bm25_tokenize_doc(raw_seg), active_stopwords)
                base_items.append((row_idx, compact, toks))
                selected_base_parent_ids.add(pid)
                _track(f"base:{src}", doc_id, pid)

        base_items.sort(key=lambda x: x[0])
        base_selected_rows = [it[0] for it in base_items]
        base_compact_children = [it[1] for it in base_items]
        if not dry_run:
            base_tokens_by_sel_idx = [it[2] if it[2] is not None else [] for it in base_items]
        del base_items, base_row_by_cid, base_child_ids
        gc.collect()

    # ---- Step 2: Scan KL2026 docstore (if enabled) ----
    kl_selected_rows: list[int] = []
    kl_compact_children: list[dict[str, Any]] = []
    needed_kl_raw_parent_ids: set[str] = set()
    kl_doc_meta: dict[str, dict[str, Any]] = {}
    kl_faiss_path: Optional[Path] = None
    kl_ntotal = 0

    if use_kl:
        assert kl_indices_dir is not None
        kl_faiss_path = kl_indices_dir / "faiss_index.bin"
        kl_hdr = read_ixfi_header(kl_faiss_path, expected_dim=EXPECTED_DIM)
        kl_ntotal = kl_hdr["ntotal"]

        docstore = load_kl2026_pickle(kl_indices_dir / "faiss_docstore.pkl")
        if len(docstore) != kl_ntotal:
            raise ValueError(
                f"KL2026 faiss_docstore.pkl length ({len(docstore)}) != FAISS ntotal ({kl_ntotal})."
            )

        for row_idx in range(kl_ntotal):
            entry = docstore[row_idx]
            src = str(entry.get("source") or "").strip()
            if src not in kl_source_set:
                continue
            spec = KL2026_SOURCE_SPECS[src]
            raw_doc_id = entry.get("doc_id")
            raw_doc_key = str(raw_doc_id)
            if raw_doc_key not in kl_doc_meta:
                kl_doc_meta[raw_doc_key] = {
                    "source": src,
                    "title": str(entry.get("title") or "").strip(),
                    "drug_name": str(entry.get("drug_name") or "").strip(),
                    "url": str(entry.get("url") or "").strip(),
                    "section_types": list(entry.get("section_types") or []),
                }

            raw_pid = str(entry.get("parent_id") or "")
            raw_cid = str(entry.get("chunk_id") or f"row_{row_idx}")
            pref_pid = _format_kl_id(raw_pid)
            pref_cid = _format_kl_id(raw_cid)
            pref_doc_id = _format_kl_doc_id(raw_doc_id)
            entity = _resolve_kl_entity(src, kl_doc_meta[raw_doc_key], raw_doc_id)
            sec_types = kl_doc_meta[raw_doc_key]["section_types"]
            sec_key = str(sec_types[0]) if sec_types else "general"

            kl_selected_rows.append(row_idx)
            kl_compact_children.append(
                _compact_child_record(
                    child_id=pref_cid,
                    parent_id=pref_pid,
                    doc_id=pref_doc_id,
                    doc_type=spec["doc_type"],
                    specialty=[spec["specialty"]],
                    entity_name=entity,
                    section_key=sec_key,
                )
            )
            needed_kl_raw_parent_ids.add(raw_pid)
            _track(f"kl2026:{src}", pref_doc_id, pref_pid)

        del docstore
        gc.collect()

    total_children = len(base_compact_children) + len(kl_compact_children)
    if total_children == 0:
        raise ValueError("Selected sources yielded 0 child chunks.")

    by_source_summary: dict[str, dict[str, int]] = {}
    all_src_keys = sorted(by_source_children.keys())
    total_parents_est = 0
    total_docs_est = 0
    for k in all_src_keys:
        nd = len(by_source_docs.get(k, set()))
        np_ = len(by_source_parents.get(k, set()))
        nc = int(by_source_children[k])
        by_source_summary[k] = {"docs": nd, "parents": np_, "children": nc}
        total_parents_est += np_
        total_docs_est += nd

    estimated_faiss_bytes = FAISS_FLAT_HEADER_SIZE + total_children * EXPECTED_DIM * 4

    if dry_run:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "dry_run": True,
            "mode": mode,
            "base_sources": base_sources,
            "kl_sources": kl_sources,
            "bm25_stopwords_mode": cfg["bm25_stopwords_mode"],
            "stopwords_enabled": bool(active_stopwords),
            "stopwords_count": len(active_stopwords),
            "children_compact": True,
            "n_docs": total_docs_est,
            "n_parents": total_parents_est,
            "n_children": total_children,
            "estimated_faiss_bytes": estimated_faiss_bytes,
            "estimated_faiss_mb": round(estimated_faiss_bytes / (1024 * 1024), 2),
            "by_source": by_source_summary,
            "out_dir": str(out_dir),
            "elapsed_seconds": elapsed,
        }

    # ---- Step 3: Write kb_children.jsonl (base first, kl2026 second) ----
    index_out_dir = out_dir / "index"
    index_out_dir.mkdir(parents=True, exist_ok=True)
    children_out_path = out_dir / "kb_children.jsonl"
    parents_out_path = out_dir / "kb_parents.jsonl"

    all_child_ids: list[str] = []
    seen_child_ids: set[str] = set()
    duplicate_child_ids = 0
    child_parent_ids: list[str] = []

    with children_out_path.open("w", encoding="utf-8") as cf:
        for group in (base_compact_children, kl_compact_children):
            for rec in group:
                cid = rec["child_id"]
                if cid in seen_child_ids:
                    duplicate_child_ids += 1
                else:
                    seen_child_ids.add(cid)
                all_child_ids.append(cid)
                child_parent_ids.append(rec["parent_id"])
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if duplicate_child_ids > 0:
        raise RuntimeError(f"Detected {duplicate_child_ids} duplicate child_ids during assembly.")

    del base_compact_children, kl_compact_children, seen_child_ids
    gc.collect()

    # ---- Step 4: Write kb_parents.jsonl (base verbatim, kl2026 formatted) ----
    written_parent_ids: set[str] = set()
    duplicate_parent_ids = 0
    with parents_out_path.open("w", encoding="utf-8") as pf:
        if use_base:
            with (base_kb_dir / "kb_parents.jsonl").open("r", encoding="utf-8") as bpf:
                for line in bpf:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    rec = json.loads(stripped)
                    pid = rec["parent_id"]
                    if pid not in selected_base_parent_ids:
                        continue
                    if pid in written_parent_ids:
                        duplicate_parent_ids += 1
                        continue
                    written_parent_ids.add(pid)
                    pf.write(stripped + "\n")

        if use_kl:
            assert kl_indices_dir is not None
            parent_chunks = load_kl2026_pickle(kl_indices_dir / "parent_chunks.pkl")
            for chunk in parent_chunks:
                raw_pid = str(chunk.chunk_id)
                if raw_pid not in needed_kl_raw_parent_ids:
                    continue
                pref_pid = _format_kl_id(raw_pid)
                if pref_pid in written_parent_ids:
                    duplicate_parent_ids += 1
                    continue
                meta = kl_doc_meta.get(str(chunk.doc_id))
                if meta is None:
                    raise RuntimeError(
                        f"Missing doc metadata for KL2026 parent '{raw_pid}' (doc_id={chunk.doc_id!r})."
                    )
                p_rec = build_kl2026_parent_record(chunk, meta)
                written_parent_ids.add(pref_pid)
                pf.write(json.dumps(p_rec, ensure_ascii=False) + "\n")
            del parent_chunks
            gc.collect()

    orphan_children = sum(1 for pid in child_parent_ids if pid not in written_parent_ids)
    if orphan_children > 0:
        raise RuntimeError(
            f"Referential integrity violation: orphan_children={orphan_children} out of {len(child_parent_ids)}."
        )
    if duplicate_parent_ids > 0:
        raise RuntimeError(f"Detected {duplicate_parent_ids} duplicate parent_ids during assembly.")

    n_parents = len(written_parent_ids)
    del child_parent_ids, written_parent_ids, selected_base_parent_ids, needed_kl_raw_parent_ids, kl_doc_meta
    gc.collect()

    # ---- Step 5: Stream-slice & concatenate FAISS IndexFlatIP ----
    source_slices: list[tuple[Path, Sequence[int]]] = []
    if use_base and base_faiss_path is not None and base_selected_rows:
        source_slices.append((base_faiss_path, base_selected_rows))
    if use_kl and kl_faiss_path is not None and kl_selected_rows:
        source_slices.append((kl_faiss_path, kl_selected_rows))

    faiss_out_path = index_out_dir / "children_dense.faiss"
    out_hdr = stream_concat_ixfi(source_slices, faiss_out_path, expected_dim=EXPECTED_DIM)

    ids_out_path = index_out_dir / "child_ids.json"
    with ids_out_path.open("w", encoding="utf-8") as f:
        json.dump(all_child_ids, f, ensure_ascii=False)

    stat_children = children_out_path.stat()
    built_at = datetime.now(timezone.utc).isoformat()
    index_manifest: dict[str, Any] = {
        "encoder_model": DEFAULT_ENCODER_MODEL,
        "pooling": DEFAULT_POOLING,
        "max_length": DEFAULT_MAX_LENGTH,
        "embedding_dim": EXPECTED_DIM,
        "index_type": "IndexFlatIP",
        "normalized_l2": True,
        "n_children": len(all_child_ids),
        "limit": None,
        "assembled_mode": mode,
        "kb_children_file": str(children_out_path),
        "kb_children_size_bytes": stat_children.st_size,
        "kb_children_mtime": stat_children.st_mtime,
        "built_at": built_at,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with (index_out_dir / "index_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(index_manifest, f, ensure_ascii=False, indent=2)

    del base_selected_rows
    gc.collect()

    # ---- Step 6: Build & save synchronized CSR BM25 index ----
    docs_tokens: list[list[str]] = base_tokens_by_sel_idx
    if use_kl:
        assert kl_indices_dir is not None
        tokenized_corpus = load_kl2026_pickle(kl_indices_dir / "tokenized_corpus.pkl")
        if len(tokenized_corpus) != kl_ntotal:
            raise ValueError(
                f"KL2026 tokenized_corpus.pkl length ({len(tokenized_corpus)}) != FAISS ntotal ({kl_ntotal})."
            )
        for row_idx in kl_selected_rows:
            raw_toks = tokenized_corpus[row_idx]
            norm_toks = bm25_tokenize_doc(" ".join(raw_toks)) if raw_toks else []
            docs_tokens.append(_filter_tokens(norm_toks, active_stopwords))
        del tokenized_corpus, kl_selected_rows
        gc.collect()

    t_bm25 = time.perf_counter()
    bm25_index = BM25Index.build(
        docs_tokens,
        k1=cfg["k1"],
        b=cfg["b"],
        child_ids=all_child_ids,
        stopwords=sorted(active_stopwords) if active_stopwords else None,
    )
    bm25_dir = index_out_dir / "bm25"
    bm25_manifest = bm25_index.save(
        bm25_dir,
        extra_manifest={
            "limit": None,
            "bm25_stopwords_mode": cfg["bm25_stopwords_mode"],
            "kb_children_file": str(children_out_path),
            "kb_children_size_bytes": stat_children.st_size,
            "kb_children_mtime": stat_children.st_mtime,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - t_bm25, 2),
        },
    )
    bm25_n_docs = bm25_index.n_docs
    del docs_tokens, bm25_index
    gc.collect()

    # ---- Step 7: Write assembly_report.json ----
    elapsed_total = round(time.perf_counter() - t0, 2)
    file_sizes = {
        "kb_parents.jsonl": parents_out_path.stat().st_size,
        "kb_children.jsonl": children_out_path.stat().st_size,
        "index/children_dense.faiss": faiss_out_path.stat().st_size,
        "index/child_ids.json": ids_out_path.stat().st_size,
        "index/bm25/vocab.json": (bm25_dir / "vocab.json").stat().st_size,
        "index/bm25/postings.npz": (bm25_dir / "postings.npz").stat().st_size,
        "index/bm25/doc_len.npy": (bm25_dir / "doc_len.npy").stat().st_size,
    }
    report: dict[str, Any] = {
        "dry_run": False,
        "mode": mode,
        "base_sources": base_sources,
        "kl_sources": kl_sources,
        "bm25_stopwords_mode": cfg["bm25_stopwords_mode"],
        "stopwords_enabled": bool(active_stopwords),
        "stopwords_count": len(active_stopwords),
        "stopwords": sorted(active_stopwords) if active_stopwords else [],
        "children_compact": True,
        "n_docs": total_docs_est,
        "n_parents": n_parents,
        "n_children": len(all_child_ids),
        "faiss_ntotal": out_hdr["ntotal"],
        "bm25_n_docs": bm25_n_docs,
        "bm25_vocab_size": bm25_manifest["vocab_size"],
        "bm25_nnz": bm25_manifest["nnz"],
        "orphan_children": orphan_children,
        "duplicate_child_ids": duplicate_child_ids,
        "duplicate_parent_ids": duplicate_parent_ids,
        "by_source": by_source_summary,
        "file_sizes_bytes": file_sizes,
        "total_size_mb": round(sum(file_sizes.values()) / (1024 * 1024), 2),
        "out_dir": str(out_dir),
        "built_at": built_at,
        "elapsed_seconds": elapsed_total,
    }
    with (out_dir / "assembly_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Assemble Vietnamese medical KBs across base (BYT/DuocThu/ViMedAQA) and "
            "KL2026 (Vinmec/ThuocBietDuoc) on CPU without re-encoding vectors."
        )
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=list(VALID_MODES),
        help="Assembly mode: kl2026 (legacy only), base (filter current KB), or unified (both).",
    )
    ap.add_argument("--base-kb-dir", default="data/kb", help="Path to current base KB directory.")
    ap.add_argument(
        "--base-index-dir",
        default=None,
        help="Path to base KB index directory (defaults to <base-kb-dir>/index).",
    )
    ap.add_argument(
        "--kl-indices-dir",
        default=None,
        help="Path to KL2026 indices directory (required for kl2026 and unified modes).",
    )
    ap.add_argument("--out-dir", required=True, help="Output directory for assembled KB and indices.")
    ap.add_argument(
        "--allow-overwrite-base",
        action="store_true",
        help="Explicitly allow --out-dir to equal --base-kb-dir (disabled by default for safety).",
    )
    ap.add_argument(
        "--kl-sources",
        default="all",
        help="Comma-separated KL2026 sources: vinmec,drug_monograph,drug_product or 'all'.",
    )
    ap.add_argument(
        "--base-sources",
        default="all",
        help="Comma-separated base KB sources: byt,duocthu,vimedaqa or 'all'.",
    )
    ap.add_argument(
        "--bm25-stopwords",
        choices=list(VALID_STOPWORDS_MODES),
        default="auto",
        help="BM25 stopword sync mode: auto (KL2026 37 stopwords when KL2026 included), kl2026, or none.",
    )
    ap.add_argument("--k1", type=float, default=1.2, help="BM25 k1 parameter.")
    ap.add_argument("--b", type=float, default=0.75, help="BM25 b parameter.")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report counts/sizes without creating or writing --out-dir.",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        cfg = validate_and_resolve_config(args)
        report = assemble_kb(cfg)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
