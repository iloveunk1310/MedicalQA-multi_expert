"""Batch evaluator for CAMEC Multi-Agent pipeline outputting evaluate.py-compatible JSONL.

Usage:
    python scripts/run_mas_eval.py --vm14k_path test/data-processed-shuffled0.jsonl --sample_per_level 20 --run_tag pilot
    python evaluate.py --results_dir results --skip_abstractive
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.async_llm import load_mas_config
from app.main import build_orchestrator_from_config
from app.schemas import AskRequest
from data_loaders import load_vm14k, stratified_sample_by_difficulty
from prompts import extract_option_pairs


def _is_error_record(rec: dict[str, Any]) -> bool:
    raw = rec.get("raw_output")
    pred = rec.get("pred_answer")
    return (isinstance(raw, str) and raw.startswith("[ERROR]")) or (
        isinstance(pred, str) and pred.startswith("[ERROR]")
    )


def _load_done_ids(out_path: Path) -> set[Any]:
    if not out_path.exists():
        return set()
    done: set[Any] = set()
    with out_path.open("r", encoding="utf-8") as f:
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
            if rec.get("id") is not None:
                done.add(rec["id"])
    return done


def build_eval_output_path(
    results_dir: Path,
    model_label: str,
    run_tag: Optional[str] = None,
) -> Path:
    if run_tag and run_tag.strip():
        return Path(results_dir) / f"vm14k_camec-{run_tag.strip()}_{model_label}.jsonl"
    return Path(results_dir) / f"vm14k_camec_{model_label}.jsonl"


def _normalize_item_options(raw_opts: Any) -> dict[str, str]:
    pairs = extract_option_pairs(raw_opts)
    return {k: v for k, v in pairs}


async def run_batch_eval(
    items: list[dict[str, Any]],
    orchestrator: Any,
    out_path: Path,
    *,
    model_label: str,
    run_tag: Optional[str] = None,
    router_mode: Optional[str] = None,
    max_rounds: Optional[int] = None,
    score_threshold: Optional[float] = None,
    concurrency: int = 1,
) -> dict[str, int]:
    """Execute orchestrator across VM14K items with resume support and evaluate.py schema."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = out_path.with_suffix(".errors.jsonl")

    done_ids = _load_done_ids(out_path)
    remaining = [it for it in items if it.get("id") not in done_ids]
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    write_lock = asyncio.Lock()

    n_ok = 0
    n_err = 0

    async def _process_one(item: dict[str, Any]) -> None:
        nonlocal n_ok, n_err
        qid = item.get("id")
        async with sem:
            try:
                req = AskRequest(
                    question=item["question"],
                    options=_normalize_item_options(item["options"]),
                    max_rounds=max_rounds,
                    router_mode=router_mode,  # type: ignore[arg-type]
                    score_threshold=score_threshold,
                )
                trace = await orchestrator.run(req)
                gold = item.get("answer")
                pred = trace.pred_answer
                rec = {
                    "id": qid,
                    "difficulty": item.get("difficulty_level", item.get("difficulty", "UNKNOWN")),
                    "specialty": item.get("specialty") or item.get("medical_topic"),
                    "gold_answer": gold,
                    "pred_answer": pred,
                    "parse_method": trace.parse_method or "parse_fail",
                    "correct": (pred == gold) if pred is not None else None,
                    "raw_output": trace.final_answer,
                    "latency_sec": trace.total_latency_sec,
                    "prompt_tokens": trace.total_usage.prompt_tokens,
                    "completion_tokens": trace.total_usage.completion_tokens,
                    "model": model_label,
                    "strategy": "camec",
                    "run_tag": run_tag,
                    "route_label": trace.route.label,
                    "route_confidence": trace.route.confidence,
                    "router_mode": trace.route.router_mode,
                    "num_rounds": trace.num_rounds,
                    "rag_abstained": trace.rag_abstained,
                    "top_rerank_score": trace.top_rerank_score,
                    "retrieved_ids": [c.parent_id for c in trace.citations],
                    "converged": trace.converged,
                }
                async with write_lock:
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                    n_ok += 1
            except Exception as exc:
                err_entry = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "id": qid,
                    "model": model_label,
                    "strategy": "camec",
                    "error": str(exc),
                }
                async with write_lock:
                    with error_path.open("a", encoding="utf-8") as ef:
                        ef.write(json.dumps(err_entry, ensure_ascii=False) + "\n")
                        ef.flush()
                    n_err += 1

    await asyncio.gather(*(_process_one(it) for it in remaining))
    return {"skipped": len(done_ids), "succeeded": n_ok, "failed": n_err, "total": len(items)}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Chạy đánh giá lô CAMEC Multi-Agent tương thích evaluate.py.")
    ap.add_argument("--vm14k_path", default="test/data-processed-shuffled0.jsonl")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--config", default="configs/mas_web.yaml")
    ap.add_argument("--profile", default=None, help="local_4gb | colab_t4")
    ap.add_argument("--router_mode", choices=["local", "api"], default=None)
    ap.add_argument("--sample_per_level", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_rounds", type=int, default=None, choices=[0, 1, 2])
    ap.add_argument("--score_threshold", type=float, default=None)
    ap.add_argument("--run_tag", default=None)
    ap.add_argument("--model_label", default="camec_web")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


async def _async_main(args: argparse.Namespace) -> int:
    cfg = load_mas_config(args.config, profile=args.profile)
    items = load_vm14k(args.vm14k_path)
    if args.sample_per_level and args.sample_per_level > 0:
        items = stratified_sample_by_difficulty(
            items,
            n_per_level=args.sample_per_level,
            seed=args.seed,
            difficulty_field="difficulty_level",
        )
    if args.limit is not None and args.limit > 0:
        items = items[: args.limit]

    out_path = build_eval_output_path(Path(args.results_dir), args.model_label, args.run_tag)
    print(f"[CAMEC EVAL] profile={cfg.profile_name} items={len(items)} out={out_path}")

    orchestrator, cleanup = build_orchestrator_from_config(cfg)
    try:
        stats = await run_batch_eval(
            items,
            orchestrator,
            out_path,
            model_label=args.model_label,
            run_tag=args.run_tag,
            router_mode=args.router_mode,
            max_rounds=args.max_rounds,
            score_threshold=args.score_threshold,
            concurrency=args.concurrency,
        )
        print(f"[DONE] {stats}")
        return 0 if stats["failed"] == 0 else 1
    finally:
        await cleanup()


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
