"""FastAPI backend for CAMEC MedicalQA Multi-Agent Web UI with SSE streaming and trace audit."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agents.cot_expert import CoTExpertAgent
from app.agents.judge import JudgeAgent
from app.agents.rag_expert import RAGExpertAgent
from app.agents.zeroshot import ZeroShotAgent
from app.core.async_llm import AsyncLLMClient, MASProfileConfig, load_mas_config
from app.core.orchestrator import MASOrchestrator
from app.core.router import ComplexityRouter
from app.schemas import AskRequest, AskResponse, SSEEvent
from app.storage.trace_store import TraceStore, format_trace_log_markdown

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

CURATED_FREETEXT_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "ft_low_def",
        "mode": "free_text",
        "difficulty": "LOW (Gợi ý)",
        "topic": "Định nghĩa cơ bản",
        "question": "Chỉ số huyết áp bình thường ở người trưởng thành khỏe mạnh là bao nhiêu?",
    },
    {
        "id": "ft_med_drug",
        "mode": "free_text",
        "difficulty": "MEDIUM (Gợi ý)",
        "topic": "Dược thư",
        "question": "Liều dùng và các chống chỉ định chính của Paracetamol ở người lớn suy gan là gì?",
    },
    {
        "id": "ft_high_clinical",
        "mode": "free_text",
        "difficulty": "HIGH (Gợi ý)",
        "topic": "Lâm sàng & Tương tác",
        "question": (
            "Bệnh nhân nam 68 tuổi có tăng huyết áp, đái tháo đường type 2 và suy thận mạn eGFR 28 mL/phút "
            "đang dùng metformin và enalapril. Hôm nay đau khớp gối dữ dội, có nên kê thêm NSAID "
            "(ibuprofen) không và cần chẩn đoán phân biệt/xử trí như thế nào để đảm bảo an toàn?"
        ),
    },
]


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _load_vm14k_samples(
    vm14k_path: str | Path,
    max_total: int = 40,
    difficulty: Optional[str] = None,
) -> list[dict[str, Any]]:
    path = Path(vm14k_path)
    if not path.exists():
        return []

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_level = max(1, max_total // 4)
    target_diff = difficulty.strip().lower() if difficulty else None

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            diff = str(rec.get("difficulty_level") or "UNKNOWN")
            if target_diff and diff.lower() != target_diff:
                continue
            cap = max_total if target_diff else per_level
            if len(buckets[diff]) >= cap:
                continue
            raw_opts = rec.get("options")
            if isinstance(raw_opts, list):
                opts = {chr(ord("A") + i): str(v) for i, v in enumerate(raw_opts)}
            elif isinstance(raw_opts, dict):
                opts = {str(k).upper(): str(v) for k, v in raw_opts.items()}
            else:
                continue
            buckets[diff].append(
                {
                    "id": str(rec.get("id", "")),
                    "mode": "mcq",
                    "difficulty": diff,
                    "topic": ", ".join(rec.get("medical_topic") or []),
                    "question": str(rec.get("question", "")),
                    "options": opts,
                    "gold_answer": rec.get("answer"),
                }
            )
            if sum(len(v) for v in buckets.values()) >= max_total:
                break

    ordered: list[dict[str, Any]] = []
    for key in ("Easy", "Medium", "Challenging", "Hard"):
        ordered.extend(buckets.pop(key, []))
    for remaining_items in buckets.values():
        ordered.extend(remaining_items)
    return ordered[:max_total]


def build_orchestrator_from_config(
    cfg: MASProfileConfig,
) -> tuple[MASOrchestrator, Callable[[], Awaitable[None]]]:
    """Instantiate live HybridRetriever, Quyet Router (local + api), Agents, and MASOrchestrator."""
    from rag.config import RAGConfig
    from rag.retriever import HybridRetriever

    ret_cfg = cfg.retrieval
    rag_config = RAGConfig(
        kb_dir=ret_cfg.kb_dir,
        index_dir=ret_cfg.index_dir,
        bm25_dir=ret_cfg.bm25_dir,
        encoder_model=ret_cfg.encoder_model,
        pooling=ret_cfg.pooling,
        max_length=ret_cfg.max_length,
        top_k=ret_cfg.top_k,
        search_k=ret_cfg.search_k,
        context_unit=ret_cfg.context_unit,
        device=ret_cfg.encoder_device,
        retrieval_mode=ret_cfg.retrieval_mode,
        rrf_k=ret_cfg.rrf_k,
        w_dense=ret_cfg.w_dense,
        w_bm25=ret_cfg.w_bm25,
        rerank=ret_cfg.rerank,
        reranker_model=ret_cfg.reranker_model,
        rerank_device=ret_cfg.rerank_device,
        rerank_pool=ret_cfg.rerank_pool,
        rerank_max_length=ret_cfg.rerank_max_length,
        score_threshold=ret_cfg.score_threshold,
    )
    retriever = HybridRetriever(rag_config)

    router_local = AsyncLLMClient(cfg.router.local) if cfg.router.local.is_configured else None
    router_api = AsyncLLMClient(cfg.router.api) if cfg.router.api.is_configured else None
    router = ComplexityRouter(
        local_client=router_local,
        api_client=router_api,
        default_mode=cfg.router.default_mode,  # type: ignore[arg-type]
        choice_temperature=cfg.router.choice_temperature,
        timeout_sec=cfg.router.timeout_sec,
    )

    zs_client = AsyncLLMClient(cfg.experts["zeroshot"])
    cot_client = AsyncLLMClient(cfg.experts["cot"])
    rag_client = AsyncLLMClient(cfg.experts["rag"])
    judge_client = AsyncLLMClient(cfg.judge.llm)

    orchestrator = MASOrchestrator(
        router=router,
        zeroshot_agent=ZeroShotAgent(zs_client),
        cot_agent=CoTExpertAgent(cot_client),
        rag_agent=RAGExpertAgent(
            rag_client,
            retriever,
            top_k=ret_cfg.top_k,
            default_score_threshold=ret_cfg.score_threshold,
        ),
        judge_agent=JudgeAgent(
            judge_client,
            pass_threshold=cfg.judge.pass_threshold,
            early_stop_threshold=cfg.judge.early_stop_threshold,
        ),
        default_max_rounds=cfg.judge.default_max_rounds,
        max_allowed_rounds=cfg.judge.max_allowed_rounds,
    )

    async def _cleanup() -> None:
        await router.aclose()
        await zs_client.aclose()
        await cot_client.aclose()
        await rag_client.aclose()
        await judge_client.aclose()
        if hasattr(retriever, "unload"):
            retriever.unload()

    return orchestrator, _cleanup


def create_app(
    *,
    config: Optional[MASProfileConfig] = None,
    orchestrator: Optional[MASOrchestrator] = None,
    trace_store: Optional[TraceStore] = None,
) -> FastAPI:
    """Create FastAPI app with injectable orchestrator/trace_store for fast unit tests."""

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        cfg = config if config is not None else load_mas_config()
        cleanup_fn: Optional[Callable[[], Awaitable[None]]] = None

        if orchestrator is not None:
            app_inst.state.orchestrator = orchestrator
            app_inst.state.kb_loaded = True
        else:
            orch, cleanup_fn = build_orchestrator_from_config(cfg)
            app_inst.state.orchestrator = orch
            app_inst.state.kb_loaded = True

        app_inst.state.config = cfg
        app_inst.state.trace_store = (
            trace_store
            if trace_store is not None
            else TraceStore(
                sqlite_path=cfg.storage.sqlite_path,
                jsonl_path=cfg.storage.jsonl_path,
            )
        )
        app_inst.state.semaphore = asyncio.Semaphore(cfg.max_concurrency)
        try:
            yield
        finally:
            if cleanup_fn is not None:
                await cleanup_fn()

    app_inst = FastAPI(
        title="MedicalQA Multi-Agent (CAMEC)",
        version="1.0.0",
        lifespan=lifespan,
    )

    if STATIC_DIR.exists():
        app_inst.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app_inst.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app_inst.get("/")
    async def serve_index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy giao diện static/index.html")
        return FileResponse(str(index_path), media_type="text/html; charset=utf-8")

    @app_inst.get("/api/health")
    async def health() -> dict[str, Any]:
        cfg: MASProfileConfig = app_inst.state.config
        orch: MASOrchestrator = app_inst.state.orchestrator
        available_modes: list[str] = []
        if getattr(orch.router, "local_client", None) is not None:
            available_modes.append("local")
        if getattr(orch.router, "api_client", None) is not None:
            available_modes.append("api")
        if not available_modes:
            available_modes = [cfg.router.default_mode]

        return {
            "status": "ok",
            "profile": cfg.profile_name,
            "max_concurrency": cfg.max_concurrency,
            "kb_loaded": bool(getattr(app_inst.state, "kb_loaded", False)),
            "router": {
                "default_mode": cfg.router.default_mode,
                "available_modes": available_modes,
                "local_model": cfg.router.local.model_id,
                "local_model_path": cfg.router.local.model_path,
                "local_server_url": cfg.router.local.base_url,
                "api_model": cfg.router.api.model_id,
                "api_configured": cfg.router.api.is_configured,
                "choice_temperature": cfg.router.choice_temperature,
            },
            "retrieval": {
                "mode": cfg.retrieval.retrieval_mode,
                "encoder_model": cfg.retrieval.encoder_model,
                "encoder_device": cfg.retrieval.encoder_device,
                "reranker_model": cfg.retrieval.reranker_model,
                "rerank_device": cfg.retrieval.rerank_device,
                "rerank_pool": cfg.retrieval.rerank_pool,
                "score_threshold": cfg.retrieval.score_threshold,
            },
            "judge": {
                "model": cfg.judge.llm.model_id,
                "pass_threshold": cfg.judge.pass_threshold,
                "early_stop_threshold": cfg.judge.early_stop_threshold,
                "default_max_rounds": cfg.judge.default_max_rounds,
                "max_allowed_rounds": cfg.judge.max_allowed_rounds,
            },
        }

    @app_inst.get("/api/samples")
    async def get_samples(
        difficulty: Optional[str] = Query(default=None),
        limit: int = Query(default=24, ge=1, le=100),
    ) -> dict[str, Any]:
        cfg: MASProfileConfig = app_inst.state.config
        vm14k_samples = await asyncio.to_thread(
            _load_vm14k_samples,
            cfg.samples.vm14k_path,
            min(limit, cfg.samples.max_vm14k_samples),
            difficulty,
        )
        return {
            "free_text": CURATED_FREETEXT_SAMPLES,
            "vm14k": vm14k_samples,
        }

    @app_inst.get("/api/traces")
    async def list_traces(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        store: TraceStore = app_inst.state.trace_store
        items = await store.list_recent(limit=limit)
        return {"items": items}

    @app_inst.get("/api/traces/{trace_id}")
    async def get_trace(trace_id: str) -> dict[str, Any]:
        store: TraceStore = app_inst.state.trace_store
        item = await store.get(trace_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy trace_id '{trace_id}'")
        return item

    @app_inst.get("/api/traces/{trace_id}/log")
    async def get_trace_log(trace_id: str) -> PlainTextResponse:
        store: TraceStore = app_inst.state.trace_store
        item = await store.get(trace_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy trace_id '{trace_id}'")
        log_md = format_trace_log_markdown(item)
        return PlainTextResponse(
            content=log_md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'inline; filename="trace_{trace_id}.md"'},
        )

    @app_inst.post("/api/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        sem: asyncio.Semaphore = app_inst.state.semaphore
        orch: MASOrchestrator = app_inst.state.orchestrator
        store: TraceStore = app_inst.state.trace_store

        async with sem:
            try:
                trace = await orch.run(req)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Lỗi xử lý câu hỏi: {exc}") from exc

        await store.save(trace)
        return AskResponse(**trace.model_dump())

    @app_inst.post("/api/ask/stream")
    async def ask_stream(req: AskRequest) -> StreamingResponse:
        sem: asyncio.Semaphore = app_inst.state.semaphore
        orch: MASOrchestrator = app_inst.state.orchestrator
        store: TraceStore = app_inst.state.trace_store

        async def _event_gen():
            queue: asyncio.Queue[Optional[SSEEvent]] = asyncio.Queue()

            async def _on_event(evt: SSEEvent) -> None:
                await queue.put(evt)

            async def _runner() -> None:
                async with sem:
                    try:
                        trace = await orch.run(req, on_event=_on_event)
                        await store.save(trace)
                    except Exception as exc:
                        await queue.put(
                            SSEEvent(event="error", data={"message": str(exc)})
                        )
                    finally:
                        await queue.put(None)

            task = asyncio.create_task(_runner())
            try:
                while True:
                    evt = await queue.get()
                    if evt is None:
                        break
                    yield _format_sse(evt.event, evt.data)
            finally:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app_inst


app = create_app()
