#!/usr/bin/env python3
"""Prepare and deduplicate tmnam20/ViMedAQA (train) contexts into Unified Document JSONL.

Strictly extracts only ``context`` and metadata fields (never ``question`` or ``answer``).
Intended ONLY for evaluating on VM14K (0% leakage) and running Web CAMEC — NOT for
evaluating on ViMedAQA test (which shares 91.7% of contexts and 100% of article URLs
with the train split).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Iterable, Optional

TOPIC_INT_TO_NAME: dict[int, str] = {
    0: "body-part",
    1: "disease",
    2: "drug",
    3: "medicine",
}
VALID_TOPICS: tuple[str, ...] = ("body-part", "disease", "drug", "medicine")
TOPIC_VN_LABELS: dict[str, str] = {
    "disease": "Bệnh lý",
    "drug": "Thuốc",
    "medicine": "Dược liệu",
    "body-part": "Giải phẫu - Sinh lý",
}
TOPIC_CODES: dict[str, str] = {
    "body-part": "BODY",
    "disease": "DISEASE",
    "drug": "DRUG",
    "medicine": "MEDICINE",
}
SOURCE_LABEL = "Cẩm nang Y khoa (ViMedAQA)"
SCOPE_NOTE = (
    "KB source derived ONLY from tmnam20/ViMedAQA (config='all', split='train') "
    "context passages (no question/answer pairs). Intended for VM14K evaluation "
    "(0% leakage) and Web CAMEC. Do NOT evaluate RAG on ViMedAQA test split because "
    "ViMedAQA splits randomly by QA row (91.7% context and 100% article_url overlap "
    "with train)."
)

ALLOWED_INPUT_FIELDS: tuple[str, ...] = (
    "context",
    "question_idx",
    "title",
    "keyword",
    "topic",
    "article_url",
    "author",
)

_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
_QIDX_PREFIX_RE = re.compile(r"^(body-part|disease|drug|medicine)_", re.IGNORECASE)

_BOILERPLATE_ANCHOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"trên đây là\s+(?:một số\s+|những\s+|các\s+|toàn bộ\s+)?(?:thông tin|kiến thức|chia sẻ|giải đáp|nội dung)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:qua bài\s+(?:viết|phân tích|chia sẻ)[^.\n]{0,100},?\s*)?(?:hy vọng|hi vọng|mong rằng)\s+"
        r"(?:bài viết|những thông tin|các thông tin|thông tin|qua bài viết|bạn đọc|bạn đã|chia sẻ)",
        re.IGNORECASE,
    ),
    re.compile(
        r"bài viết\s+(?:trên|này)\s+(?:đã cung cấp|chỉ mang tính|hy vọng|hi vọng|mong rằng|sẽ giúp)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:những\s+|các\s+)?thông tin\s+(?:trong bài viết|trên đây)\s+chỉ mang tính(?:\s+chất)?\s+tham khảo",
        re.IGNORECASE,
    ),
    re.compile(
        r"cảm ơn bạn\s+(?:đã\s+(?:theo dõi|đọc)|luôn đồng hành)",
        re.IGNORECASE,
    ),
    re.compile(
        r"chúc bạn\s+(?:và gia đình\s+)?(?:luôn\s+)?(?:có\s+|thật nhiều\s+|dồi dào\s+)?(?:một\s+)?sức kh[oỏ]e",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:liên hệ|đặt lịch|chia sẻ|đồng hành|theo dõi)[^.\n]{0,80}\byoumed\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byoumed\b[^.\n]{0,80}(?:tư vấn|đặt lịch|ứng dụng|đồng hành|bài viết)",
        re.IGNORECASE,
    ),
)

_TAIL_SENTENCE_WINDOW = 4


def normalize_unicode(text: str) -> str:
    """Normalize text to Unicode NFC."""
    return unicodedata.normalize("NFC", text)


def normalize_text(raw: Any) -> str:
    """Normalize text to NFC with clean line breaks and collapsed inline whitespace."""
    if raw is None:
        return ""
    text = normalize_unicode(str(raw))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    merged = "\n".join(cleaned_lines)
    merged = _MULTI_BLANK_RE.sub("\n\n", merged)
    return merged.strip()


def normalize_exact_key(text: str) -> str:
    """Canonical lowercase single-spaced NFC key for exact deduplication."""
    return _MULTI_SPACE_RE.sub(" ", normalize_unicode(text).lower().replace("\n", " ")).strip()


def decode_topic(raw_topic: Any, question_idx: str = "") -> str:
    """Decode ViMedAQA topic from int ClassLabel, numeric string, label string, or question_idx."""
    if isinstance(raw_topic, bool):
        raw_topic = None
    if isinstance(raw_topic, int):
        mapped = TOPIC_INT_TO_NAME.get(raw_topic)
        if mapped:
            return mapped
    elif raw_topic is not None:
        s = normalize_text(raw_topic).lower()
        if s in VALID_TOPICS:
            return s
        if s.isdigit():
            mapped = TOPIC_INT_TO_NAME.get(int(s))
            if mapped:
                return mapped

    m = _QIDX_PREFIX_RE.match(normalize_text(question_idx))
    if m:
        return m.group(1).lower()
    return "unknown"


def _iter_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of sentences/lines inside text."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _SENTENCE_BOUNDARY_RE.finditer(text):
        seg_start = pos
        seg_end = m.start()
        if seg_end > seg_start:
            while seg_start < seg_end and text[seg_start].isspace():
                seg_start += 1
            while seg_end > seg_start and text[seg_end - 1].isspace():
                seg_end -= 1
            if seg_end > seg_start:
                spans.append((seg_start, seg_end))
        pos = m.end()
    if pos < len(text):
        seg_start = pos
        seg_end = len(text)
        while seg_start < seg_end and text[seg_start].isspace():
            seg_start += 1
        while seg_end > seg_start and text[seg_end - 1].isspace():
            seg_end -= 1
        if seg_end > seg_start:
            spans.append((seg_start, seg_end))
    return spans


def strip_youmed_boilerplate(text: str) -> tuple[str, str]:
    """Strip closing YouMed blog outro sentences from the tail of a context passage.

    Only inspects the trailing 4 sentences and cuts from the start of the earliest
    matching outro sentence to the end, preserving preceding clinical content.
    """
    if not text:
        return "", ""
    spans = _iter_sentence_spans(text)
    if not spans:
        return text, ""

    window_spans = spans[-_TAIL_SENTENCE_WINDOW:]
    cut_pos: Optional[int] = None
    for start, end in window_spans:
        sentence = text[start:end]
        if any(pat.search(sentence) for pat in _BOILERPLATE_ANCHOR_PATTERNS):
            cut_pos = start
            break

    if cut_pos is None:
        return text, ""

    cleaned = text[:cut_pos].rstrip()
    stripped_tail = text[cut_pos:].strip()
    return cleaned, stripped_tail


def build_word_shingles(text: str, shingle_size: int = 3) -> frozenset[str]:
    """Build normalized lowercase word n-gram shingle set for Jaccard near-dup detection."""
    tokens = _WORD_TOKEN_RE.findall(normalize_unicode(text).lower())
    if shingle_size <= 0 or len(tokens) < shingle_size:
        return frozenset()
    return frozenset(" ".join(tokens[i : i + shingle_size]) for i in range(len(tokens) - shingle_size + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Exact Jaccard similarity between two shingle sets."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    inter = sum(1 for x in a if x in b)
    if inter == 0:
        return 0.0
    union = len(a) + len(b) - inter
    return inter / union


def _canonical_exact_sort_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    title = rec["title"]
    return (
        0 if title else 1,
        -len(title),
        rec["topic"],
        rec["article_url"],
        title,
        rec["question_idx"],
    )


def _canonical_mode(values: list[str]) -> str:
    non_empty = [v for v in values if v]
    if not non_empty:
        return ""
    counts = Counter(non_empty)
    return min(counts.keys(), key=lambda v: (-counts[v], v))


def _record_meta_summary(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "question_idx": rec["question_idx"],
        "topic": rec["topic"],
        "keyword": rec["keyword"],
        "title": rec["title"],
        "article_url": rec["article_url"],
        "word_count": len(rec["context"].split()),
        "char_count": len(rec["context"]),
        "text": rec["context"],
    }


def extract_safe_record(raw_row: dict[str, Any]) -> dict[str, str]:
    """Extract ONLY allowed context + metadata fields; never touch question or answer."""
    qidx = normalize_text(raw_row.get("question_idx"))
    return {
        "context": normalize_text(raw_row.get("context")),
        "question_idx": qidx,
        "title": normalize_text(raw_row.get("title")),
        "keyword": normalize_text(raw_row.get("keyword")),
        "topic": decode_topic(raw_row.get("topic"), question_idx=qidx),
        "article_url": normalize_text(raw_row.get("article_url")),
        "author": normalize_text(raw_row.get("author")),
    }


def load_rows_from_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            rows.append({k: obj.get(k) for k in ALLOWED_INPUT_FIELDS})
    return rows


def load_rows_from_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore

        table = pq.read_table(path)
        available = [c for c in ALLOWED_INPUT_FIELDS if c in table.column_names]
        if available:
            table = table.select(available)
        return table.to_pylist()
    except ImportError:
        import pandas as pd  # type: ignore

        df = pd.read_parquet(path)
        available = [c for c in ALLOWED_INPUT_FIELDS if c in df.columns]
        return df[available].to_dict(orient="records")


def load_vimedaqa_rows(
    *,
    input_jsonl: Optional[str] = None,
    input_parquet: Optional[str] = None,
    dataset_id: str = "tmnam20/ViMedAQA",
    config: str = "all",
    split: str = "train",
    parquet_filename: str = "all/train-00000-of-00001.parquet",
) -> tuple[list[dict[str, Any]], str]:
    """Load raw rows (restricted to ALLOWED_INPUT_FIELDS) from local file or Hugging Face."""
    if input_jsonl:
        p = Path(input_jsonl)
        if not p.exists():
            raise FileNotFoundError(f"Input JSONL not found: {p}")
        return load_rows_from_jsonl(p), f"jsonl:{p}"

    if input_parquet:
        p = Path(input_parquet)
        if not p.exists():
            raise FileNotFoundError(f"Input parquet not found: {p}")
        return load_rows_from_parquet(p), f"parquet:{p}"

    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(dataset_id, config, split=split)
        keep_cols = [c for c in ALLOWED_INPUT_FIELDS if c in ds.column_names]
        drop_cols = [c for c in ds.column_names if c not in keep_cols]
        if drop_cols:
            ds = ds.remove_columns(drop_cols)
        return [dict(row) for row in ds], f"datasets:{dataset_id}/{config}/{split}"
    except ImportError:
        pass

    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        local_pq = hf_hub_download(
            repo_id=dataset_id,
            filename=parquet_filename,
            repo_type="dataset",
        )
        return load_rows_from_parquet(Path(local_pq)), f"hf_parquet:{dataset_id}/{parquet_filename}"
    except ImportError as exc:
        raise RuntimeError(
            "Unable to load ViMedAQA automatically: install 'datasets' or "
            "'huggingface_hub' + 'pyarrow' (or pass --input-parquet / --input-jsonl)."
        ) from exc


def prepare_vimedaqa_kb(
    raw_rows: Iterable[dict[str, Any]],
    *,
    min_words: int = 10,
    near_dup_threshold: float = 0.92,
    shingle_size: int = 3,
    max_bucket_size: int = 500,
    source_desc: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run cleaning, boilerplate stripping, two-tier dedup, and deterministic grouping."""
    raw_count = 0
    dropped_empty_raw = 0
    boilerplate_stripped_count = 0
    dropped_short_after_clean = 0
    boilerplate_samples_by_key: dict[str, dict[str, Any]] = {}
    cleaned_records: list[dict[str, Any]] = []

    for raw_row in raw_rows:
        raw_count += 1
        rec = extract_safe_record(raw_row)
        raw_ctx = rec["context"]
        if not raw_ctx:
            dropped_empty_raw += 1
            continue

        cleaned_ctx, stripped_tail = strip_youmed_boilerplate(raw_ctx)
        if stripped_tail:
            boilerplate_stripped_count += 1
            ex_key_raw = normalize_exact_key(raw_ctx)
            if ex_key_raw not in boilerplate_samples_by_key:
                boilerplate_samples_by_key[ex_key_raw] = {
                    "question_idx": rec["question_idx"],
                    "topic": rec["topic"],
                    "keyword": rec["keyword"],
                    "title": rec["title"],
                    "article_url": rec["article_url"],
                    "kept_tail": cleaned_ctx[-220:] if cleaned_ctx else "",
                    "stripped_tail": stripped_tail,
                    "dropped_short_after_strip": len(cleaned_ctx.split()) < min_words,
                }

        if not cleaned_ctx or len(cleaned_ctx.split()) < min_words:
            dropped_short_after_clean += 1
            continue

        rec["context"] = cleaned_ctx
        cleaned_records.append(rec)

    # Tier 1: Exact deduplication after Unicode NFC + whitespace/case normalization
    exact_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in cleaned_records:
        exact_groups[normalize_exact_key(rec["context"])].append(rec)

    exact_unique: list[dict[str, Any]] = []
    dropped_exact_dup = 0
    for key in sorted(exact_groups.keys()):
        group = exact_groups[key]
        group.sort(key=_canonical_exact_sort_key)
        exact_unique.append(group[0])
        dropped_exact_dup += len(group) - 1

    # Tier 2: Global near-duplicate deduplication (word n-gram Jaccard >= threshold, keep longer)
    items_with_shingles: list[tuple[dict[str, Any], frozenset[str]]] = [
        (rec, build_word_shingles(rec["context"], shingle_size=shingle_size))
        for rec in exact_unique
    ]
    items_with_shingles.sort(
        key=lambda pair: (
            -len(pair[0]["context"]),
            -len(pair[1]),
            pair[0]["topic"],
            pair[0]["article_url"],
            pair[0]["title"],
            pair[0]["context"],
        )
    )

    kept_records: list[dict[str, Any]] = []
    kept_shingles: list[frozenset[str]] = []
    inverted_index: dict[str, list[int]] = defaultdict(list)
    near_dup_pairs: list[dict[str, Any]] = []
    skipped_bucket_hits = 0

    for rec, shingles in items_with_shingles:
        n_sh = len(shingles)
        best_match_idx: Optional[int] = None
        best_jaccard = 0.0

        if n_sh > 0:
            candidate_ids: set[int] = set()
            for sh in shingles:
                bucket = inverted_index.get(sh)
                if not bucket:
                    continue
                if len(bucket) > max_bucket_size:
                    skipped_bucket_hits += 1
                    continue
                candidate_ids.update(bucket)

            for k_idx in sorted(candidate_ids):
                k_sh = kept_shingles[k_idx]
                n_k = len(k_sh)
                if n_k == 0:
                    continue
                min_sz = n_sh if n_sh < n_k else n_k
                max_sz = n_k if n_sh < n_k else n_sh
                if (min_sz / max_sz) < near_dup_threshold:
                    continue
                sim = jaccard_similarity(shingles, k_sh)
                if sim >= near_dup_threshold and sim > best_jaccard:
                    best_jaccard = sim
                    best_match_idx = k_idx

        if best_match_idx is not None:
            near_dup_pairs.append(
                {
                    "jaccard": round(best_jaccard, 6),
                    "kept": _record_meta_summary(kept_records[best_match_idx]),
                    "dropped": _record_meta_summary(rec),
                }
            )
            continue

        new_idx = len(kept_records)
        kept_records.append(rec)
        kept_shingles.append(shingles)
        for sh in shingles:
            inverted_index[sh].append(new_idx)

    # Deterministic grouping by article_url
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in kept_records:
        group_key = rec["article_url"] or f"no_url::{rec['topic']}::{rec['keyword']}"
        grouped[group_key].append(rec)

    article_entries: list[tuple[str, str, list[dict[str, Any]]]] = []
    for group_key, recs in grouped.items():
        topic = _canonical_mode([r["topic"] for r in recs]) or "unknown"
        article_entries.append((topic, group_key, recs))
    article_entries.sort(key=lambda t: (t[0], t[1]))

    docs: list[dict[str, Any]] = []
    per_topic_counter: Counter[str] = Counter()
    sections_by_topic: Counter[str] = Counter()

    for topic, group_key, recs in article_entries:
        per_topic_counter[topic] += 1
        topic_code = TOPIC_CODES.get(topic, topic.upper().replace("-", "_") or "UNKNOWN")
        doc_id = f"VMAQA_{topic_code}_{per_topic_counter[topic]:04d}"

        recs_sorted = sorted(recs, key=lambda r: (r["title"], r["context"]))
        sections: dict[str, str] = {}
        section_titles: dict[str, str] = {}
        for idx, rec in enumerate(recs_sorted, start=1):
            sec_key = f"sec_{idx:02d}"
            sections[sec_key] = rec["context"]
            section_titles[sec_key] = rec["title"]
        sections_by_topic[topic] += len(sections)

        keyword = _canonical_mode([r["keyword"] for r in recs_sorted])
        author = _canonical_mode([r["author"] for r in recs_sorted])
        article_url = recs_sorted[0]["article_url"] if recs_sorted[0]["article_url"] else ""

        docs.append(
            {
                "doc_id": doc_id,
                "doc_type": "vimedaqa_article",
                "source": SOURCE_LABEL,
                "specialty": TOPIC_VN_LABELS.get(topic, topic),
                "title": keyword,
                "sections": sections,
                "section_titles": section_titles,
                "meta": {
                    "topic": topic,
                    "article_url": article_url,
                    "author": author,
                },
            }
        )

    report: dict[str, Any] = {
        "source": source_desc,
        "scope_note": SCOPE_NOTE,
        "params": {
            "min_words": min_words,
            "near_dup_threshold": near_dup_threshold,
            "shingle_size": shingle_size,
            "max_bucket_size": max_bucket_size,
        },
        "raw_rows": raw_count,
        "dropped_empty_raw": dropped_empty_raw,
        "boilerplate_stripped_count": boilerplate_stripped_count,
        "boilerplate_unique_samples": len(boilerplate_samples_by_key),
        "dropped_short_after_clean": dropped_short_after_clean,
        "exact_unique_before_near_dup": len(exact_unique),
        "dropped_exact_dup": dropped_exact_dup,
        "dropped_near_dup": len(near_dup_pairs),
        "skipped_bucket_hits": skipped_bucket_hits,
        "final_sections": len(kept_records),
        "final_docs": len(docs),
        "docs_by_topic": {k: per_topic_counter[k] for k in sorted(per_topic_counter)},
        "sections_by_topic": {k: sections_by_topic[k] for k in sorted(sections_by_topic)},
        "near_dup_pairs": near_dup_pairs,
        "boilerplate_samples": [
            boilerplate_samples_by_key[k] for k in sorted(boilerplate_samples_by_key)
        ],
    }
    return docs, report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare and deduplicate ViMedAQA (train) contexts into Unified Document JSONL."
    )
    parser.add_argument("--input-parquet", default=None, help="Optional local parquet path.")
    parser.add_argument("--input-jsonl", default=None, help="Optional local jsonl path.")
    parser.add_argument("--dataset-id", default="tmnam20/ViMedAQA")
    parser.add_argument("--config", default="all")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--parquet-filename",
        default="all/train-00000-of-00001.parquet",
        help="Parquet filename inside the Hugging Face dataset repository.",
    )
    parser.add_argument("--output", default="data/vimedaqa_unified.jsonl")
    parser.add_argument("--report", default="data/vimedaqa_prep_report.json")
    parser.add_argument("--min-words", type=int, default=10)
    parser.add_argument("--near-dup-threshold", type=float, default=0.92)
    parser.add_argument("--shingle-size", type=int, default=3)
    parser.add_argument("--max-bucket-size", type=int, default=500)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline and print summary stats without writing output or report files.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    if args.min_words < 1:
        raise ValueError("--min-words must be >= 1")
    if not (0.0 < args.near_dup_threshold <= 1.0):
        raise ValueError("--near-dup-threshold must be in (0, 1]")
    if args.shingle_size < 1:
        raise ValueError("--shingle-size must be >= 1")

    raw_rows, source_desc = load_vimedaqa_rows(
        input_jsonl=args.input_jsonl,
        input_parquet=args.input_parquet,
        dataset_id=args.dataset_id,
        config=args.config,
        split=args.split,
        parquet_filename=args.parquet_filename,
    )
    docs, report = prepare_vimedaqa_kb(
        raw_rows,
        min_words=args.min_words,
        near_dup_threshold=args.near_dup_threshold,
        shingle_size=args.shingle_size,
        max_bucket_size=args.max_bucket_size,
        source_desc=source_desc,
    )

    if not args.dry_run:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")

        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        with rep_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    summary = {
        "dry_run": args.dry_run,
        "source": report["source"],
        "raw_rows": report["raw_rows"],
        "dropped_empty_raw": report["dropped_empty_raw"],
        "boilerplate_stripped_count": report["boilerplate_stripped_count"],
        "dropped_short_after_clean": report["dropped_short_after_clean"],
        "dropped_exact_dup": report["dropped_exact_dup"],
        "dropped_near_dup": report["dropped_near_dup"],
        "final_sections": report["final_sections"],
        "final_docs": report["final_docs"],
        "docs_by_topic": report["docs_by_topic"],
        "sections_by_topic": report["sections_by_topic"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
