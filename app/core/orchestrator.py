"""MASOrchestrator: complexity-aware routing, parallel experts, RAG abstain, and bounded Judge loop."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Optional
import uuid

from chunking.normalize import normalize_unicode
from parse_utils import parse_mcq_answer

from app.agents.cot_expert import CoTExpertAgent
from app.agents.judge import CLINICAL_DISCLAIMER, JudgeAgent
from app.agents.rag_expert import RAGExpertAgent
from app.agents.zeroshot import ZeroShotAgent
from app.core.router import ComplexityRouter
from app.schemas import (
    AskRequest,
    ExecutionTrace,
    RetrievedEvidence,
    RoundTrace,
    SSEEvent,
    TokenUsage,
)

EventCallback = Callable[[SSEEvent], Awaitable[None]]


class MASOrchestrator:
    """Orchestrates CAMEC multi-agent collaboration with optional Phase-2 kg_expert plug-in slot."""

    def __init__(
        self,
        *,
        router: ComplexityRouter,
        zeroshot_agent: ZeroShotAgent,
        cot_agent: CoTExpertAgent,
        rag_agent: RAGExpertAgent,
        judge_agent: JudgeAgent,
        default_max_rounds: int = 1,
        max_allowed_rounds: int = 2,
        kg_expert: Any = None,
    ) -> None:
        self.router = router
        self.zeroshot_agent = zeroshot_agent
        self.cot_agent = cot_agent
        self.rag_agent = rag_agent
        self.judge_agent = judge_agent
        self.default_max_rounds = int(default_max_rounds)
        self.max_allowed_rounds = int(max_allowed_rounds)
        self.kg_expert = kg_expert  # Phase-2 Neo4j GraphRAG plug-in slot

    @staticmethod
    async def _emit(callback: Optional[EventCallback], event: SSEEvent) -> None:
        if callback is not None:
            await callback(event)

    async def run(
        self,
        request: AskRequest,
        on_event: Optional[EventCallback] = None,
    ) -> ExecutionTrace:
        t_start = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]

        question = normalize_unicode(request.question).strip()
        options: Optional[dict[str, str]] = None
        if request.options:
            options = {
                k: normalize_unicode(v).strip()
                for k, v in request.options.items()  # type: ignore[union-attr]
            }
        mode = "mcq" if options else "free_text"
        eff_max_rounds = (
            self.default_max_rounds
            if request.max_rounds is None
            else min(int(request.max_rounds), self.max_allowed_rounds)
        )

        # Step 1: Route via Quyet-1.0-Medium (local <-> api)
        route = await self.router.classify(
            question,
            options,
            mode_override=request.router_mode,
        )
        await self._emit(on_event, SSEEvent(event="routed", data=route.model_dump()))

        total_usage = TokenUsage().add(route.usage)

        # Step 2a: Fast-path for LOW complexity
        if route.label == "LOW":
            zs_report = await self.zeroshot_agent.answer(question, options)
            total_usage = total_usage.add(zs_report.usage)
            pred_answer = None
            parse_method = None
            if options:
                pred_answer, parse_method = parse_mcq_answer(
                    zs_report.content,
                    valid_letters=list(options.keys()),
                    options=options,
                )
            trace = ExecutionTrace(
                trace_id=trace_id,
                mode=mode,
                question=question,
                options=options,
                route=route,
                zeroshot_report=zs_report,
                rounds=[],
                num_rounds=0,
                rag_abstained=False,
                top_rerank_score=None,
                citations=[],
                final_answer=zs_report.content,
                pred_answer=pred_answer,
                parse_method=parse_method,
                disclaimer=CLINICAL_DISCLAIMER,
                converged=True,
                total_latency_sec=round(time.perf_counter() - t_start, 4),
                total_usage=total_usage,
            )
            await self._emit(on_event, SSEEvent(event="final", data=trace.model_dump()))
            return trace

        # Step 2b: Parallel expert council (CoT || RAG)
        async def _handle_retrieved(payload: dict[str, Any]) -> None:
            await self._emit(on_event, SSEEvent(event="retrieved", data=payload))

        cot_task = self.cot_agent.answer(question, options, round_index=1)
        rag_task = self.rag_agent.answer(
            question,
            options,
            round_index=1,
            score_threshold=request.score_threshold,
            on_retrieved=_handle_retrieved,
        )
        cot_report, (rag_report, cached_ret_res) = await asyncio.gather(cot_task, rag_task)
        total_usage = total_usage.add(cot_report.usage).add(rag_report.usage)
        cached_evidence: list[RetrievedEvidence] = list(rag_report.citations)

        rounds: list[RoundTrace] = []
        round_idx = 1

        await self._emit(
            on_event,
            SSEEvent(
                event="experts_round",
                data={
                    "round_index": round_idx,
                    "cot": cot_report.model_dump(),
                    "rag": rag_report.model_dump(),
                },
            ),
        )

        verdict = await self.judge_agent.evaluate(
            question,
            cot_report,
            rag_report,
            options,
            round_index=round_idx,
            max_rounds=eff_max_rounds,
        )
        total_usage = total_usage.add(verdict.usage)
        rounds.append(
            RoundTrace(
                round_index=round_idx,
                cot_report=cot_report,
                rag_report=rag_report,
                judge_verdict=verdict,
            )
        )
        await self._emit(on_event, SSEEvent(event="judge_round", data=verdict.model_dump()))

        # Bounded asymmetric critique/revision loop (freeze passing/abstained experts)
        revisions_done = 0
        while not verdict.converged and revisions_done < eff_max_rounds:
            revisions_done += 1
            round_idx += 1

            freeze_cot = "cot" in verdict.frozen_experts
            freeze_rag = rag_report.abstained or ("rag" in verdict.frozen_experts)

            cot_rev_task = (
                None
                if freeze_cot
                else self.cot_agent.answer(
                    question,
                    options,
                    round_index=round_idx,
                    previous_answer=cot_report.content,
                    critique_feedback=verdict.critique_cot or verdict.summary,
                )
            )
            rag_rev_task = (
                None
                if freeze_rag
                else self.rag_agent.answer(
                    question,
                    options,
                    round_index=round_idx,
                    cached_result=cached_ret_res,
                    cached_evidence=cached_evidence,
                    previous_answer=rag_report.content,
                    critique_feedback=verdict.critique_rag or verdict.summary,
                )
            )

            if cot_rev_task is not None and rag_rev_task is not None:
                cot_report, (rag_report, _) = await asyncio.gather(cot_rev_task, rag_rev_task)
            elif cot_rev_task is not None:
                cot_report = await cot_rev_task
                rag_report = rag_report.model_copy(
                    update={
                        "round_index": round_idx,
                        "frozen": True,
                        "latency_sec": 0.0,
                        "usage": TokenUsage(),
                    }
                )
            elif rag_rev_task is not None:
                cot_report = cot_report.model_copy(
                    update={
                        "round_index": round_idx,
                        "frozen": True,
                        "latency_sec": 0.0,
                        "usage": TokenUsage(),
                    }
                )
                rag_report, _ = await rag_rev_task

            total_usage = total_usage.add(cot_report.usage).add(rag_report.usage)
            await self._emit(
                on_event,
                SSEEvent(
                    event="experts_round",
                    data={
                        "round_index": round_idx,
                        "cot": cot_report.model_dump(),
                        "rag": rag_report.model_dump(),
                        "frozen_experts": list(verdict.frozen_experts),
                        "revised_experts": list(verdict.revised_experts),
                    },
                ),
            )

            verdict = await self.judge_agent.evaluate(
                question,
                cot_report,
                rag_report,
                options,
                round_index=round_idx,
                max_rounds=eff_max_rounds,
            )
            total_usage = total_usage.add(verdict.usage)
            rounds.append(
                RoundTrace(
                    round_index=round_idx,
                    cot_report=cot_report,
                    rag_report=rag_report,
                    judge_verdict=verdict,
                )
            )
            await self._emit(on_event, SSEEvent(event="judge_round", data=verdict.model_dump()))

        final_citations = [] if rag_report.abstained else list(rag_report.citations)
        final_answer = verdict.final_answer
        if not verdict.converged:
            final_answer = (
                f"{final_answer}\n\n"
                "[Cảnh báo: Hội đồng chưa đạt đồng thuận hoàn toàn sau số vòng phản biện tối đa; "
                "câu trả lời trên là phương án an toàn nhất được tổng hợp.]"
            )

        pred_answer = None
        parse_method = None
        if options:
            pred_answer, parse_method = parse_mcq_answer(
                verdict.final_answer,
                valid_letters=list(options.keys()),
                options=options,
            )
            if pred_answer is None and cot_report.pred_answer:
                pred_answer, parse_method = cot_report.pred_answer, "fallback_cot"

        trace = ExecutionTrace(
            trace_id=trace_id,
            mode=mode,
            question=question,
            options=options,
            route=route,
            zeroshot_report=None,
            rounds=rounds,
            num_rounds=len(rounds),
            rag_abstained=rag_report.abstained,
            top_rerank_score=rag_report.top_rerank_score,
            citations=final_citations,
            final_answer=final_answer,
            pred_answer=pred_answer,
            parse_method=parse_method,
            disclaimer=CLINICAL_DISCLAIMER,
            converged=verdict.converged,
            total_latency_sec=round(time.perf_counter() - t_start, 4),
            total_usage=total_usage,
        )
        await self._emit(on_event, SSEEvent(event="final", data=trace.model_dump()))
        return trace
