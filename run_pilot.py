"""
Script chính chạy pilot.

Ví dụ dùng:
    python run_pilot.py --dataset vm14k --strategy zeroshot --sample_per_level 100 \
        --vm14k_path test/data-processed-shuffled0.jsonl

    python run_pilot.py --dataset vm14k --strategy rag --sample_per_level 100 \
        --vm14k_path test/data-processed-shuffled0.jsonl

    # 5 run ablation Hybrid RAG + Rerank + Cutoff (D8):
    # 1) Dense + rerank:
    python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode dense \
        --rerank --run_tag dense_rr --vm14k_path test/data-processed-shuffled0.jsonl --model_name gemma3-12b
    # 2) BM25 thuần (không rerank):
    python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode bm25 \
        --no-rerank --run_tag bm25 --vm14k_path test/data-processed-shuffled0.jsonl --model_name gemma3-12b
    # 3) Hybrid RRF (không rerank):
    python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode hybrid \
        --no-rerank --run_tag hybrid --vm14k_path test/data-processed-shuffled0.jsonl --model_name gemma3-12b
    # 4) Hybrid + rerank (không cutoff -> thu top_rerank_score để quét ngưỡng):
    python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode hybrid \
        --rerank --run_tag hybrid_rr --vm14k_path test/data-processed-shuffled0.jsonl --model_name gemma3-12b
    # 5) Hybrid + rerank + cutoff t* (dùng lại cache từ run 4):
    python run_pilot.py --dataset vm14k --strategy hybrid_rag --retrieval_mode hybrid \
        --rerank --rag_score_threshold 0.35 --run_tag hybrid_rr_t \
        --retrieval_cache results/vm14k_hybrid_rag-hybrid_rr_gemma3-12b.retrieval.jsonl \
        --vm14k_path test/data-processed-shuffled0.jsonl --model_name gemma3-12b

    python run_pilot.py --dataset vimedaqa --strategy cot --sample 200 \
        --vimedaqa_path tmnam20/ViMedAQA

Mẹo Colab T4 (15 GB VRAM):
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    Đặt max_tokens=32 trong configs/models.yaml cho tác vụ MCQ, và chạy từng model với --model_name.

Mỗi lần chạy sẽ lặp qua TẤT CẢ model khai báo trong configs/models.yaml (hoặc 1 model nếu dùng --model_name),
ghi kết quả ra results/<dataset>_<strategy>[-<run_tag>]_<model_name>.jsonl
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any, Callable
from tqdm import tqdm

from data_loaders import (
    load_vm14k, load_vimedaqa, stratified_sample_by_difficulty, random_sample,
)
from prompts import extract_option_pairs, format_mcq_prompt, format_abstractive_prompt
from model_wrappers import load_model_configs, LLMClient
from parse_utils import parse_mcq_answer

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def _is_error_record(rec: dict[str, Any]) -> bool:
    raw = rec.get("raw_output")
    pred = rec.get("pred_answer")
    return (isinstance(raw, str) and raw.startswith("[ERROR]")) or (
        isinstance(pred, str) and pred.startswith("[ERROR]")
    )


def _load_done_ids(out_path: Path) -> set:
    """Đọc kết quả hợp lệ đã có để resume, tự động bỏ qua dòng [ERROR] cũ."""
    if not out_path.exists():
        return set()
    done = set()
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if _is_error_record(rec):
                continue
            if "id" in rec and rec["id"] is not None:
                done.add(rec["id"])
    return done


def _batched(seq, batch_size):
    for i in range(0, len(seq), batch_size):
        yield seq[i: i + batch_size]


def _get_valid_letters(options) -> list[str]:
    return [k for k, _ in extract_option_pairs(options)]


def _resolve_specialty(item: dict[str, Any]) -> Any:
    spec = item.get("specialty")
    if spec is not None and spec != "" and spec != []:
        return spec
    return item.get("medical_topic")


def select_vm14k_items(
    items: list[dict[str, Any]],
    sample_per_level: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if sample_per_level <= 0:
        return list(items)
    return stratified_sample_by_difficulty(
        items,
        n_per_level=sample_per_level,
        seed=seed,
        difficulty_field="difficulty_level",
    )


def _build_rag_query(item: dict[str, Any], query_mode: str = "question") -> str:
    question = str(item.get("question") or "").strip()
    if query_mode == "question_options" and item.get("options"):
        opts = " ".join(f"{k}. {v}" for k, v in extract_option_pairs(item["options"]))
        return f"{question}\n{opts}".strip()
    return question


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _log_error_record(
    error_path: Path,
    item_id: Any,
    model_name: str,
    strategy: str,
    error: Any,
) -> None:
    error_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "id": item_id,
        "model": model_name,
        "strategy": strategy,
        "error": str(error),
    }
    with open(error_path, "a", encoding="utf-8") as ef:
        ef.write(json.dumps(entry, ensure_ascii=False) + "\n")
        ef.flush()


def _generate_batch_resilient(
    client: LLMClient,
    batch_entries: list[Any],
    prompts: list[str],
    id_getter: Callable[[Any], Any],
    error_path: Path,
    model_name: str,
    strategy: str,
) -> list[tuple[Any, dict[str, Any]]]:
    """Gọi generate_batch; nếu lỗi thì dọn VRAM/traceback rồi fallback từng câu."""
    batch_err_msg: str | None = None
    try:
        results = client.generate_batch(prompts)
        return list(zip(batch_entries, results))
    except Exception as batch_exc:
        batch_err_msg = str(batch_exc)

    _clear_cuda_cache()
    if len(batch_entries) <= 1:
        if batch_entries:
            _log_error_record(
                error_path, id_getter(batch_entries[0]), model_name, strategy, batch_err_msg
            )
        return []

    rescued: list[tuple[Any, dict[str, Any]]] = []
    for entry, prompt in zip(batch_entries, prompts):
        item_err_msg: str | None = None
        try:
            res = client.generate(prompt)
            rescued.append((entry, res))
            continue
        except Exception as item_exc:
            item_err_msg = str(item_exc)

        _clear_cuda_cache()
        _log_error_record(
            error_path, id_getter(entry), model_name, strategy, item_err_msg
        )
    return rescued


def run_vm14k(
    items,
    model_name,
    client,
    strategy,
    out_path,
    retriever=None,
    rag_top_k: int = 3,
    rag_query_mode: str = "question",
    rag_reasoning: bool = False,
):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = out_path.with_suffix(".errors.jsonl")

    done_ids = _load_done_ids(out_path)
    remaining = [it for it in items if it.get("id") not in done_ids]
    if done_ids:
        print(f"[RESUME] Bỏ qua {len(done_ids)} câu đã chạy trước đó, "
              f"còn lại {len(remaining)} câu")

    if strategy == "rag" and retriever is None:
        raise ValueError("Retriever is required when strategy='rag'")

    bs = getattr(client.cfg, "batch_size", 1)
    with open(out_path, "a", encoding="utf-8") as f:
        for batch in tqdm(list(_batched(remaining, bs)),
                           desc=f"{model_name}/{strategy}/vm14k"):
            if strategy == "rag":
                queries = [_build_rag_query(it, query_mode=rag_query_mode) for it in batch]
                ret_results = retriever.retrieve_batch(queries, top_k=rag_top_k)
                prompt_strategy = "rag_reasoning" if rag_reasoning else "rag"
                prompts = [
                    format_mcq_prompt(
                        it["question"],
                        it["options"],
                        prompt_strategy,
                        context=rr.format_context(),
                    )
                    for it, rr in zip(batch, ret_results)
                ]
                batch_entries = list(zip(batch, ret_results))
            else:
                prompts = [format_mcq_prompt(it["question"], it["options"], strategy)
                           for it in batch]
                batch_entries = [(it, None) for it in batch]

            succeeded = _generate_batch_resilient(
                client=client,
                batch_entries=batch_entries,
                prompts=prompts,
                id_getter=lambda entry: entry[0].get("id"),
                error_path=error_path,
                model_name=model_name,
                strategy=strategy,
            )

            for (item, rr), result in succeeded:
                valid_letters = _get_valid_letters(item["options"])
                pred, parse_method = parse_mcq_answer(
                    result["text"],
                    valid_letters=valid_letters,
                    options=item["options"],
                )
                record = {
                    "id": item.get("id"),
                    "difficulty": item.get("difficulty_level", "UNKNOWN"),
                    "specialty": _resolve_specialty(item),
                    "gold_answer": item.get("answer"),
                    "pred_answer": pred,
                    "parse_method": parse_method,
                    "correct": (pred == item.get("answer")) if pred is not None else None,
                    "raw_output": result["text"],
                    "latency_sec": result["latency_sec"],
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "model": model_name,
                    "strategy": strategy,
                }
                if rr is not None:
                    record["retrieved_ids"] = rr.retrieved_ids
                    record["retrieved_child_ids"] = rr.retrieved_child_ids
                    record["top_retrieval_score"] = rr.top_retrieval_score
                    record["top_rerank_score"] = rr.top_rerank_score
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()


def run_vimedaqa(
    items,
    model_name,
    client,
    strategy,
    out_path,
    retriever=None,
    rag_top_k: int = 3,
    rag_query_mode: str = "question",
):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = out_path.with_suffix(".errors.jsonl")

    done_ids = _load_done_ids(out_path)
    # Lấy id ưu tiên key "id", nếu không có thì lấy "question_idx" (cho data từ HuggingFace)
    remaining = [it for it in items if it.get("id", it.get("question_idx")) not in done_ids]
    if done_ids:
        print(f"[RESUME] Bỏ qua {len(done_ids)} câu đã chạy trước đó, "
              f"còn lại {len(remaining)} câu")

    if strategy == "rag" and retriever is None:
        raise ValueError("Retriever is required when strategy='rag'")

    bs = getattr(client.cfg, "batch_size", 1)
    with open(out_path, "a", encoding="utf-8") as f:
        for batch in tqdm(list(_batched(remaining, bs)),
                           desc=f"{model_name}/{strategy}/vimedaqa"):
            if strategy == "rag":
                queries = [_build_rag_query(it, query_mode=rag_query_mode) for it in batch]
                ret_results = retriever.retrieve_batch(queries, top_k=rag_top_k)
                prompts = [
                    format_abstractive_prompt(
                        it["question"],
                        rr.format_context() if rr.contexts else it.get("context", ""),
                        strategy,
                    )
                    for it, rr in zip(batch, ret_results)
                ]
                batch_entries = list(zip(batch, ret_results))
            else:
                prompts = [format_abstractive_prompt(
                    it["question"], it.get("context", ""), strategy) for it in batch]
                batch_entries = [(it, None) for it in batch]

            succeeded = _generate_batch_resilient(
                client=client,
                batch_entries=batch_entries,
                prompts=prompts,
                id_getter=lambda entry: entry[0].get("id", entry[0].get("question_idx")),
                error_path=error_path,
                model_name=model_name,
                strategy=strategy,
            )

            for (item, rr), result in succeeded:
                record = {
                    "id": item.get("id", item.get("question_idx")),  # Tương thích HF dataset
                    "question": item["question"],
                    "gold_answer": item.get("answer"),
                    "pred_answer": result["text"],
                    "latency_sec": result["latency_sec"],
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "model": model_name,
                    "strategy": strategy,
                }
                if rr is not None:
                    record["retrieved_ids"] = rr.retrieved_ids
                    record["retrieved_child_ids"] = rr.retrieved_child_ids
                    record["top_retrieval_score"] = rr.top_retrieval_score
                    record["top_rerank_score"] = rr.top_rerank_score
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()


def _build_retriever(args):
    if args.strategy != "rag":
        return None
    from rag.retriever import DenseRetriever

    rag_cfg = build_rag_config_from_args(args)
    return DenseRetriever(rag_cfg)


def build_retrieval_cache_config(cfg) -> dict[str, Any]:
    """Build normalized retrieval config dict stored in .retrieval.jsonl header."""
    mode = cfg.retrieval_mode
    return {
        "retrieval_mode": mode,
        "kb_dir": str(Path(cfg.kb_dir)),
        "index_dir": str(Path(cfg.index_dir)) if mode in ("dense", "hybrid") else None,
        "bm25_dir": str(Path(cfg.bm25_dir)) if mode in ("bm25", "hybrid") and cfg.bm25_dir else None,
        "top_k": int(cfg.top_k),
        "search_k": int(cfg.search_k),
        "context_unit": cfg.context_unit,
        "query_mode": cfg.query_mode,
        "rrf_k": int(cfg.rrf_k) if mode == "hybrid" else None,
        "w_dense": float(cfg.w_dense) if mode == "hybrid" else None,
        "w_bm25": float(cfg.w_bm25) if mode == "hybrid" else None,
        "rerank": bool(cfg.rerank),
        "reranker_model": cfg.reranker_model if cfg.rerank else None,
        "rerank_pool": int(cfg.rerank_pool) if cfg.rerank else None,
        "rerank_max_length": int(cfg.rerank_max_length) if cfg.rerank else None,
    }


def load_retrieval_cache(
    cache_path: Path,
    expected_config: dict[str, Any],
) -> dict[Any, dict[str, Any]]:
    """Load retrieval cache and verify its config header matches expected_config."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return {}

    lines = [ln.strip() for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return {}

    header = json.loads(lines[0])
    if not isinstance(header, dict) or header.get("_meta") is not True or "config" not in header:
        raise ValueError(
            f"Retrieval cache '{cache_path}' is missing a valid _meta config header."
        )
    if header["config"] != expected_config:
        raise ValueError(
            f"Retrieval cache config mismatch in '{cache_path}': "
            f"cached={header['config']} vs expected={expected_config}. "
            "Use a new --retrieval_cache or --run_tag."
        )

    cached: dict[Any, dict[str, Any]] = {}
    for ln in lines[1:]:
        rec = json.loads(ln)
        if "id" in rec and rec["id"] is not None:
            cached[rec["id"]] = rec
    return cached


def prepare_retrieval_cache(
    items: list[dict[str, Any]],
    cache_path: Path,
    rag_cfg,
    done_ids: set | None = None,
    retriever: Any = None,
    retriever_factory: Callable[[Any], Any] | None = None,
) -> dict[Any, dict[str, Any]]:
    """Phase 1: retrieve & rerank uncached items (without threshold), persist cache, then unload."""
    cache_path = Path(cache_path)
    expected_cfg = build_retrieval_cache_config(rag_cfg)
    cached = load_retrieval_cache(cache_path, expected_cfg)
    done = done_ids or set()

    needed = [
        it for it in items
        if it.get("id") not in done and it.get("id") not in cached
    ]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        with open(cache_path, "w", encoding="utf-8") as cf:
            cf.write(json.dumps({"_meta": True, "config": expected_cfg}, ensure_ascii=False) + "\n")
            cf.flush()

    if not needed:
        return cached

    if retriever is not None:
        ret = retriever
    elif retriever_factory is not None:
        ret = retriever_factory(replace(rag_cfg, score_threshold=None))
    else:
        from rag.retriever import HybridRetriever

        ret = HybridRetriever(replace(rag_cfg, score_threshold=None))

    try:
        bs = max(1, int(getattr(rag_cfg, "batch_size", 64)))
        with open(cache_path, "a", encoding="utf-8") as cf:
            for batch in tqdm(list(_batched(needed, bs)), desc=f"Phase1/retrieve({rag_cfg.retrieval_mode})"):
                queries = [_build_rag_query(it, query_mode=rag_cfg.query_mode) for it in batch]
                t0 = time.perf_counter()
                ret_results = ret.retrieve_batch(queries, top_k=rag_cfg.top_k)
                per_item_latency = round((time.perf_counter() - t0) / max(1, len(batch)), 6)
                for it, rr in zip(batch, ret_results):
                    entry = {
                        "id": it.get("id"),
                        "retrieval_mode": rag_cfg.retrieval_mode,
                        "query": rr.query,
                        "chunks": [
                            {
                                "context_id": ch.context_id,
                                "parent_id": ch.parent_id,
                                "child_ids": list(ch.child_ids),
                                "score": ch.score,
                                "rerank_score": ch.rerank_score,
                            }
                            for ch in rr.chunks
                        ],
                        "top_retrieval_score": rr.top_retrieval_score,
                        "top_rerank_score": rr.top_rerank_score,
                        "retrieval_latency_sec": per_item_latency,
                    }
                    cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    cf.flush()
                    cached[entry["id"]] = entry
    finally:
        if hasattr(ret, "unload"):
            ret.unload()
        _clear_cuda_cache()

    return cached


def _load_kb_text_map(kb_dir: Path, context_unit: str) -> dict[str, str]:
    if context_unit == "parent":
        path = kb_dir / "kb_parents.jsonl"
        id_key, text_key = "parent_id", "text_for_llm"
    else:
        path = kb_dir / "kb_children.jsonl"
        id_key, text_key = "child_id", "text_for_dense"
    if not path.exists():
        raise FileNotFoundError(f"KB file not found: {path}")
    text_map: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if text_key not in rec:
                if context_unit == "child":
                    raise ValueError(
                        f"KB at '{kb_dir}' uses compact kb_children.jsonl (missing '{text_key}') "
                        "and only supports context_unit='parent'. Pass '--rag_context_unit parent'."
                    )
                raise KeyError(f"Missing required field '{text_key}' in {path}")
            text_map[rec[id_key]] = rec[text_key]
    return text_map


def _reconstruct_retrieval_result(
    cache_entry: dict[str, Any],
    text_map: dict[str, str],
):
    from rag.config import RetrievalResult, RetrievedChunk

    chunks: list[RetrievedChunk] = []
    for ch in cache_entry.get("chunks", []):
        cid = ch["context_id"]
        if cid not in text_map:
            raise KeyError(f"Context id '{cid}' from retrieval cache not found in KB.")
        chunks.append(
            RetrievedChunk(
                context_id=cid,
                parent_id=ch["parent_id"],
                child_ids=list(ch.get("child_ids", [])),
                score=float(ch["score"]),
                text=text_map[cid],
                rerank_score=ch.get("rerank_score"),
            )
        )

    retrieved_ids = [c.context_id for c in chunks]
    retrieved_child_ids: list[str] = []
    seen_child: set[str] = set()
    for c in chunks:
        for child_id in c.child_ids:
            if child_id not in seen_child:
                seen_child.add(child_id)
                retrieved_child_ids.append(child_id)

    return RetrievalResult(
        query=cache_entry.get("query", ""),
        contexts=[c.text for c in chunks],
        chunks=chunks,
        retrieved_ids=retrieved_ids,
        retrieved_child_ids=retrieved_child_ids,
        top_retrieval_score=cache_entry.get("top_retrieval_score"),
        top_rerank_score=cache_entry.get("top_rerank_score"),
    )


def run_vm14k_hybrid(
    items: list[dict[str, Any]],
    model_name: str,
    client,
    out_path: Path,
    cache_path: Path,
    rag_cfg,
    run_tag: str | None = None,
    kb_dir: str | Path | None = None,
    rag_reasoning: bool = False,
) -> None:
    """Phase 2: read cached retrieval, apply cutoff, fallback to zeroshot if empty, and generate."""
    from rag.retriever import apply_score_threshold

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = out_path.with_suffix(".errors.jsonl")

    done_ids = _load_done_ids(out_path)
    remaining = [it for it in items if it.get("id") not in done_ids]
    if done_ids:
        print(f"[RESUME] Bỏ qua {len(done_ids)} câu đã chạy trước đó, "
              f"còn lại {len(remaining)} câu")
    if not remaining:
        return

    cached = load_retrieval_cache(Path(cache_path), build_retrieval_cache_config(rag_cfg))
    kb_root = Path(kb_dir) if kb_dir is not None else Path(rag_cfg.kb_dir)
    text_map = _load_kb_text_map(kb_root, rag_cfg.context_unit)

    bs = getattr(client.cfg, "batch_size", 1)
    with open(out_path, "a", encoding="utf-8") as f:
        for batch in tqdm(list(_batched(remaining, bs)),
                           desc=f"{model_name}/hybrid_rag/vm14k"):
            prompts: list[str] = []
            batch_entries: list[tuple[dict[str, Any], Any, bool]] = []
            for it in batch:
                qid = it.get("id")
                if qid not in cached:
                    raise KeyError(
                        f"Question id {qid!r} missing from retrieval cache '{cache_path}'."
                    )
                raw_rr = _reconstruct_retrieval_result(cached[qid], text_map)
                filtered_rr = apply_score_threshold(raw_rr, rag_cfg.score_threshold)
                if not filtered_rr.contexts:
                    rag_fallback = True
                    prompt = format_mcq_prompt(it["question"], it["options"], "zeroshot")
                else:
                    rag_fallback = False
                    prompt = format_mcq_prompt(
                        it["question"],
                        it["options"],
                        "rag_reasoning" if rag_reasoning else "rag",
                        context=filtered_rr.format_context(),
                    )
                prompts.append(prompt)
                batch_entries.append((it, filtered_rr, rag_fallback))

            succeeded = _generate_batch_resilient(
                client=client,
                batch_entries=batch_entries,
                prompts=prompts,
                id_getter=lambda entry: entry[0].get("id"),
                error_path=error_path,
                model_name=model_name,
                strategy="hybrid_rag",
            )

            for (item, filtered_rr, rag_fallback), result in succeeded:
                valid_letters = _get_valid_letters(item["options"])
                pred, parse_method = parse_mcq_answer(
                    result["text"],
                    valid_letters=valid_letters,
                    options=item["options"],
                )
                record = {
                    "id": item.get("id"),
                    "difficulty": item.get("difficulty_level", "UNKNOWN"),
                    "specialty": _resolve_specialty(item),
                    "gold_answer": item.get("answer"),
                    "pred_answer": pred,
                    "parse_method": parse_method,
                    "correct": (pred == item.get("answer")) if pred is not None else None,
                    "raw_output": result["text"],
                    "latency_sec": result["latency_sec"],
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "model": model_name,
                    "strategy": "hybrid_rag",
                    "retrieval_mode": rag_cfg.retrieval_mode,
                    "retrieved_ids": filtered_rr.retrieved_ids,
                    "retrieved_child_ids": filtered_rr.retrieved_child_ids,
                    "top_retrieval_score": filtered_rr.top_retrieval_score,
                    "top_rerank_score": filtered_rr.top_rerank_score,
                    "rerank_scores": [c.rerank_score for c in filtered_rr.chunks],
                    "score_threshold": rag_cfg.score_threshold,
                    "rag_fallback": rag_fallback,
                    "rag_reasoning": bool(rag_reasoning),
                    "run_tag": run_tag,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()


def build_output_path(
    results_dir: Path,
    dataset: str,
    strategy: str,
    model_name: str,
    run_tag: str | None = None,
) -> Path:
    if strategy == "hybrid_rag" and run_tag:
        return Path(results_dir) / f"{dataset}_{strategy}-{run_tag}_{model_name}.jsonl"
    return Path(results_dir) / f"{dataset}_{strategy}_{model_name}.jsonl"


def build_rag_config_from_args(args):
    from rag.config import RAGConfig

    if args.strategy == "rag":
        return RAGConfig(
            kb_dir=args.kb_dir,
            index_dir=args.index_dir,
            top_k=args.rag_top_k,
            search_k=args.search_k,
            context_unit=args.rag_context_unit,
            query_mode=args.rag_query_mode,
            device=args.rag_device,
        )
    if args.strategy == "hybrid_rag":
        if args.dataset != "vm14k":
            raise ValueError(
                f"Chiến lược 'hybrid_rag' hiện chỉ hỗ trợ '--dataset vm14k', không hỗ trợ {args.dataset!r}."
            )
        return RAGConfig(
            kb_dir=args.kb_dir,
            index_dir=args.index_dir,
            bm25_dir=args.bm25_dir,
            top_k=args.rag_top_k,
            search_k=args.search_k,
            context_unit=args.rag_context_unit,
            query_mode=args.rag_query_mode,
            device=args.rag_device,
            retrieval_mode=args.retrieval_mode,
            rrf_k=args.rrf_k,
            w_dense=args.w_dense,
            w_bm25=args.w_bm25,
            rerank=args.rerank,
            reranker_model=args.reranker_model,
            rerank_device=args.rerank_device,
            rerank_pool=args.rerank_pool,
            rerank_max_length=args.rerank_max_length,
            score_threshold=args.rag_score_threshold,
        )
    return None


def apply_model_config_overrides(model_cfgs, args):
    """Override batch_size, quantization, and max_tokens on loaded ModelConfig items."""
    if getattr(args, "batch_size", None) is not None and args.batch_size <= 0:
        raise ValueError(f"--batch_size must be > 0; got {args.batch_size}.")
    if getattr(args, "max_tokens", None) is not None and args.max_tokens <= 0:
        raise ValueError(f"--max_tokens must be > 0; got {args.max_tokens}.")

    updates: dict[str, Any] = {}
    if getattr(args, "backend", None) is not None:
        updates["backend"] = args.backend
    if getattr(args, "batch_size", None) is not None:
        updates["batch_size"] = args.batch_size
    if getattr(args, "max_tokens", None) is not None:
        updates["max_tokens"] = args.max_tokens
    if getattr(args, "quantization", None) is not None:
        updates["quantization"] = None if args.quantization == "none" else args.quantization
    if getattr(args, "enable_thinking", None) is not None:
        updates["enable_thinking"] = args.enable_thinking

    if not updates:
        return model_cfgs
    return [replace(cfg, **updates) for cfg in model_cfgs]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["vm14k", "vimedaqa"], required=True)
    ap.add_argument("--strategy", choices=["zeroshot", "cot", "rag", "hybrid_rag"], required=True)
    ap.add_argument("--results_dir", default=str(RESULTS_DIR))
    ap.add_argument("--vm14k_path", default="data/vm14k_test.jsonl")
    # Đổi default thành tên repo trên HuggingFace
    ap.add_argument("--vimedaqa_path", default="tmnam20/ViMedAQA")
    ap.add_argument("--sample_per_level", type=int, default=100,
                     help="Số câu lấy mỗi mức độ khó (chỉ áp dụng cho vm14k; đặt <= 0 để giữ nguyên 100%% tập dữ liệu theo thứ tự gốc)")
    ap.add_argument("--sample", type=int, default=200,
                     help="Số câu lấy ngẫu nhiên (chỉ áp dụng cho vimedaqa)")
    ap.add_argument("--models_config", default="configs/models.yaml")
    ap.add_argument("--model_name", default=None,
                     help="Chỉ chạy 1 model theo 'name' trong models.yaml. "
                          "KHUYẾN NGHỊ dùng trên Colab/Kaggle: chạy từng model "
                          "một lần runtime, tránh load nhiều model 7B cùng lúc gây OOM.")
    ap.add_argument("--batch_size", type=int, default=None,
                     help="Ghi đè batch_size trong models.yaml (vd: --batch_size 2).")
    ap.add_argument(
        "--backend",
        choices=["local_hf", "vllm", "openai_compatible"],
        default=None,
        help="Ghi đè backend trong models.yaml (vd: local_hf, vllm, openai_compatible).",
    )
    ap.add_argument("--quantization", choices=["none", "4bit", "8bit"], default=None,
                     help="Ghi đè quantization trong models.yaml ('none' = không quantize / null).")
    ap.add_argument("--max_tokens", type=int, default=None,
                     help="Ghi đè max_tokens trong models.yaml (vd: --max_tokens 32).")
    ap.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=None,
                     help="Ghi đè enable_thinking trong models.yaml (vd: --no-enable_thinking cho Qwen3.5).")
    ap.add_argument("--kb_dir", default="data/kb")
    ap.add_argument("--index_dir", default="data/kb/index")
    ap.add_argument("--bm25_dir", default=None)
    ap.add_argument("--rag_top_k", type=int, default=3)
    ap.add_argument("--rag_context_unit", choices=["parent", "child"], default="parent")
    ap.add_argument(
        "--rag_query_mode",
        choices=["question", "question_options"],
        default=None,
        help="Mặc định: 'question_options' cho hybrid_rag, 'question' cho rag.",
    )
    ap.add_argument("--rag_device", default="auto")
    ap.add_argument("--retrieval_mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    ap.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--reranker_model", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--rerank_device", default="auto")
    ap.add_argument("--rerank_pool", type=int, default=20)
    ap.add_argument("--rerank_max_length", type=int, default=512)
    ap.add_argument("--rrf_k", type=int, default=60)
    ap.add_argument("--w_dense", type=float, default=1.0)
    ap.add_argument("--w_bm25", type=float, default=1.0)
    ap.add_argument("--search_k", type=int, default=None,
                     help="Mặc định: 50 cho hybrid_rag, 30 cho rag.")
    ap.add_argument("--rag_score_threshold", type=float, default=None)
    ap.add_argument(
        "--rag_reasoning",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Dùng prompt MCQ_RAG_REASONING (suy luận ngắn gọn <= ~100 từ) cho RAG MCQ. "
             "Khuyến nghị kèm --max_tokens 320 --no-enable_thinking; vẫn tái sử dụng được .retrieval.jsonl cũ.",
    )
    ap.add_argument("--run_tag", default=None)
    ap.add_argument("--retrieval_cache", default=None)
    args = ap.parse_args(argv)

    if args.rag_query_mode is None:
        args.rag_query_mode = "question_options" if args.strategy == "hybrid_rag" else "question"
    if args.search_k is None:
        args.search_k = 50 if args.strategy == "hybrid_rag" else 30
    return args


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_cfgs = load_model_configs(args.models_config)
    if args.model_name:
        model_cfgs = [c for c in model_cfgs if c.name == args.model_name]
        if not model_cfgs:
            raise ValueError(f"Không tìm thấy model '{args.model_name}' trong "
                              f"{args.models_config}")
    model_cfgs = apply_model_config_overrides(model_cfgs, args)

    if args.dataset == "vm14k":
        items = load_vm14k(args.vm14k_path)
        items = select_vm14k_items(items, args.sample_per_level)
    else:
        items = load_vimedaqa(args.vimedaqa_path)
        items = random_sample(items, n=args.sample)
        print(f"Đã lấy mẫu {len(items)} câu ViMedAQA (random)")

    if args.strategy == "hybrid_rag":
        rag_cfg = build_rag_config_from_args(args)
        if args.retrieval_cache:
            cache_path = Path(args.retrieval_cache)
        else:
            ref_model = args.model_name or model_cfgs[0].name
            cache_path = build_output_path(
                results_dir, args.dataset, args.strategy, ref_model, args.run_tag
            ).with_suffix(".retrieval.jsonl")

        shared_done_ids = (
            _load_done_ids(
                build_output_path(
                    results_dir, args.dataset, args.strategy, model_cfgs[0].name, args.run_tag
                )
            )
            if len(model_cfgs) == 1
            else set()
        )
        prepare_retrieval_cache(
            items=items,
            cache_path=cache_path,
            rag_cfg=rag_cfg,
            done_ids=shared_done_ids,
        )

        for cfg in model_cfgs:
            print(f"\n=== Model: {cfg.name} ===")
            try:
                client = LLMClient(cfg)
            except Exception as e:
                print(f"[SKIP] Không khởi tạo được model {cfg.name}: {e}")
                continue

            out_path = build_output_path(
                results_dir, args.dataset, args.strategy, cfg.name, args.run_tag
            )
            run_vm14k_hybrid(
                items=items,
                model_name=cfg.name,
                client=client,
                out_path=out_path,
                cache_path=cache_path,
                rag_cfg=rag_cfg,
                run_tag=args.run_tag,
                kb_dir=args.kb_dir,
                rag_reasoning=args.rag_reasoning,
            )
            print(f"Đã lưu: {out_path}")

            if cfg.backend in ("local_hf", "vllm"):
                client.unload()
        return

    retriever = _build_retriever(args)
    try:
        for cfg in model_cfgs:
            print(f"\n=== Model: {cfg.name} ===")
            try:
                client = LLMClient(cfg)
            except Exception as e:
                print(f"[SKIP] Không khởi tạo được model {cfg.name}: {e}")
                continue

            out_path = build_output_path(
                results_dir, args.dataset, args.strategy, cfg.name
            )
            if args.dataset == "vm14k":
                run_vm14k(
                    items,
                    cfg.name,
                    client,
                    args.strategy,
                    out_path,
                    retriever=retriever,
                    rag_top_k=args.rag_top_k,
                    rag_query_mode=args.rag_query_mode,
                    rag_reasoning=args.rag_reasoning,
                )
            else:
                run_vimedaqa(
                    items,
                    cfg.name,
                    client,
                    args.strategy,
                    out_path,
                    retriever=retriever,
                    rag_top_k=args.rag_top_k,
                    rag_query_mode=args.rag_query_mode,
                )
            print(f"Đã lưu: {out_path}")

            if cfg.backend in ("local_hf", "vllm"):
                client.unload()
    finally:
        if retriever is not None:
            retriever.unload()


if __name__ == "__main__":
    main()
