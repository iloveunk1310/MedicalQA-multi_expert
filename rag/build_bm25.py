"""Build CSR Okapi BM25 inverted index and manifest from data/kb/kb_children.jsonl."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Optional

from .bm25 import BM25Index, bm25_tokenize_doc
from .config import RAGConfig


def build_bm25_index(
    kb_dir: str = RAGConfig.kb_dir,
    index_dir: str = RAGConfig.index_dir,
    bm25_dir: Optional[str] = None,
    k1: float = 1.2,
    b: float = 0.75,
    limit: Optional[int] = None,
) -> dict[str, Any]:
    """Build BM25 index from kb_children.jsonl aligned with dense child_ids.json when present."""
    t0 = time.perf_counter()
    children_path = Path(kb_dir) / "kb_children.jsonl"
    if not children_path.exists():
        raise FileNotFoundError(f"KB children file not found: {children_path}")

    child_ids: list[str] = []
    seg_texts_by_id: dict[str, str] = {}
    with children_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            cid = rec["child_id"]
            child_ids.append(cid)
            seg_texts_by_id[cid] = rec["text_for_dense_seg"]
            if limit is not None and len(child_ids) >= limit:
                break

    if not child_ids:
        raise ValueError(f"No child records found in {children_path}")

    dense_ids_path = Path(index_dir) / "child_ids.json"
    if limit is None and dense_ids_path.exists():
        with dense_ids_path.open("r", encoding="utf-8") as f:
            dense_child_ids: list[str] = json.load(f)
        if len(dense_child_ids) != len(child_ids) or set(dense_child_ids) != set(seg_texts_by_id):
            raise ValueError(
                f"Dense child_ids.json ({len(dense_child_ids)}) does not match "
                f"kb_children.jsonl ({len(child_ids)}). "
                "Please rebuild the dense index with 'python -m rag.build_index' first."
            )
        ordered_child_ids = dense_child_ids
    else:
        ordered_child_ids = child_ids

    docs_tokens = [bm25_tokenize_doc(seg_texts_by_id[cid]) for cid in ordered_child_ids]
    bm25_index = BM25Index.build(docs_tokens, k1=k1, b=b, child_ids=ordered_child_ids)

    target_dir = Path(bm25_dir) if bm25_dir else Path(index_dir) / "bm25"
    stat = children_path.stat()
    elapsed = round(time.perf_counter() - t0, 2)
    extra_manifest: dict[str, Any] = {
        "limit": limit,
        "kb_children_file": str(children_path),
        "kb_children_size_bytes": stat.st_size,
        "kb_children_mtime": stat.st_mtime,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
    }
    return bm25_index.save(target_dir, extra_manifest=extra_manifest)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BM25 sparse index for Vietnamese medical KB.")
    parser.add_argument("--kb-dir", default=RAGConfig.kb_dir)
    parser.add_argument("--index-dir", default=RAGConfig.index_dir)
    parser.add_argument("--bm25-dir", default=None)
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    manifest = build_bm25_index(
        kb_dir=args.kb_dir,
        index_dir=args.index_dir,
        bm25_dir=args.bm25_dir,
        k1=args.k1,
        b=args.b,
        limit=args.limit,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
