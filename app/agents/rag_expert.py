"""Evidence-based RAG Expert Agent wrapping rag.HybridRetriever with Rerank Score Cutoff Abstain."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, Optional

from parse_utils import parse_mcq_answer
from rag.retriever import apply_score_threshold

from app.core.async_llm import AsyncLLMClient
from app.schemas import ExpertReport, RetrievedEvidence, TokenUsage

RAG_SYSTEM = (
    "Bạn là bác sĩ chuyên khoa có khả năng kết hợp y học thực chứng và suy luận lâm sàng (RAG Expert). "
    "Các đoạn trích từ Phác đồ Bộ Y tế / Dược thư Quốc gia bên dưới CHỈ đóng vai trò tài liệu tham khảo bổ trợ, "
    "có thể không bao quát hết hoặc thiếu chi tiết so với tình huống câu hỏi.\n"
    "- Hãy vận dụng kiến thức y khoa chuyên môn và suy luận nội tại của bạn kết hợp với thông tin đúng, "
    "liên quan trực tiếp trong tài liệu tham khảo (liều dùng, phác đồ, chỉ định, chống chỉ định, tiêu chuẩn chẩn đoán...).\n"
    "- Chỉ gắn trích dẫn [Nguồn 1], [Nguồn 2] cho những ý thực sự lấy từ tài liệu tương ứng; "
    "KHÔNG bịa trích dẫn cho kiến thức ngoài tài liệu.\n"
    "- Nếu tài liệu chỉ đề cập một phần, chưa đủ hoặc mâu thuẫn với câu hỏi, đừng phụ thuộc cứng vào tài liệu "
    "và đừng từ chối trả lời — hãy chủ động dùng kiến thức y khoa nội tại cùng suy luận lâm sàng để trả lời đầy đủ, an toàn."
)

ABSTAIN_MESSAGE = (
    "Kho tri thức chuẩn Bộ Y tế / Dược thư hiện tại không có đủ bằng chứng có độ liên quan đạt ngưỡng "
    "để trả lời đáng tin cậy câu hỏi này (RAG Abstain — tránh gây nhiễu)."
)


def build_rag_query(question: str, options: Optional[dict[str, str]] = None) -> str:
    """Use question-only for Free-text and question+options for MCQ."""
    q = (question or "").strip()
    if options:
        opts = " ".join(f"{k}. {v}" for k, v in options.items())
        return f"{q}\n{opts}".strip()
    return q


def _chunks_to_evidence(chunks: list[Any], excerpt_chars: int = 380) -> list[RetrievedEvidence]:
    items: list[RetrievedEvidence] = []
    for ch in chunks:
        meta = getattr(ch, "meta", None) or {}
        doc_type = meta.get("doc_type")
        if doc_type == "drug_monograph":
            source_label = "Dược thư Quốc gia Việt Nam"
        elif doc_type in ("clinical_guideline", "technical_procedure", "surgical_procedure"):
            source_label = "Phác đồ / Quy trình Bộ Y tế"
        elif doc_type == "vimedaqa_article":
            source_label = "Cẩm nang Y khoa (ViMedAQA)"
        elif doc_type == "vinmec_article":
            source_label = "Cẩm nang Y khoa (Vinmec)"
        elif doc_type == "tbd_drug_monograph":
            source_label = "Chuyên luận Hoạt chất (Thuốc Biệt Dược)"
        elif doc_type == "tbd_drug_product":
            source_label = "Danh mục Thuốc đăng ký (Thuốc Biệt Dược)"
        else:
            source_label = meta.get("source") or doc_type or "Kho tri thức y khoa"

        raw_text = str(getattr(ch, "text", "") or "").strip()
        excerpt = raw_text if len(raw_text) <= excerpt_chars else raw_text[:excerpt_chars].rstrip() + "..."
        items.append(
            RetrievedEvidence(
                parent_id=str(getattr(ch, "parent_id", getattr(ch, "context_id", ""))),
                doc_id=meta.get("doc_id"),
                doc_type=doc_type,
                source=source_label,
                specialty=meta.get("specialty"),
                entity_name=meta.get("entity_name"),
                section_key=meta.get("section_key"),
                section_name=meta.get("section_name"),
                retrieval_score=round(float(getattr(ch, "score", 0.0)), 4),
                rerank_score=(
                    round(float(ch.rerank_score), 4)
                    if getattr(ch, "rerank_score", None) is not None
                    else None
                ),
                excerpt=excerpt,
            )
        )
    return items


class RAGExpertAgent:
    """In-process Hybrid RAG expert that abstains cleanly when top_rerank_score < score_threshold."""

    def __init__(
        self,
        llm: AsyncLLMClient,
        retriever: Any,
        *,
        top_k: int = 3,
        default_score_threshold: Optional[float] = 0.5,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.top_k = int(top_k)
        self.default_score_threshold = default_score_threshold

    async def retrieve_evidence(
        self,
        question: str,
        options: Optional[dict[str, str]] = None,
        *,
        score_threshold: Optional[float] = None,
    ) -> tuple[Any, list[RetrievedEvidence], bool, Optional[float], float]:
        """Run HybridRetriever off the event loop and apply score threshold cutoff."""
        eff_threshold = self.default_score_threshold if score_threshold is None else score_threshold
        query = build_rag_query(question, options)
        t0 = time.perf_counter()

        # Call retriever without threshold first so we preserve raw top_rerank_score accurately
        def _do_retrieve():
            try:
                return self.retriever.retrieve_batch([query], top_k=self.top_k, apply_threshold=False)[0]
            except TypeError:
                return self.retriever.retrieve_batch([query], top_k=self.top_k)[0]

        raw_res = await asyncio.to_thread(_do_retrieve)
        if eff_threshold is not None:
            can_threshold = not raw_res.chunks or all(
                getattr(c, "rerank_score", None) is not None for c in raw_res.chunks
            )
            filtered_res = apply_score_threshold(raw_res, eff_threshold) if can_threshold else raw_res
        else:
            filtered_res = raw_res

        ret_latency = time.perf_counter() - t0
        top_rr = (
            round(float(filtered_res.top_rerank_score), 4)
            if filtered_res.top_rerank_score is not None
            else None
        )
        abstained = len(filtered_res.contexts) == 0
        evidence = [] if abstained else _chunks_to_evidence(list(filtered_res.chunks))
        return filtered_res, evidence, abstained, top_rr, round(ret_latency, 4)

    def _build_user_prompt(
        self,
        question: str,
        contexts: list[str],
        options: Optional[dict[str, str]] = None,
        *,
        previous_answer: str = "",
        critique_feedback: str = "",
    ) -> str:
        ctx_blocks = [f"[Nguồn {i}]\n{txt}" for i, txt in enumerate(contexts, start=1)]
        parts = [
            "Tài liệu tham khảo:\n\n" + "\n\n---\n\n".join(ctx_blocks),
            f"Câu hỏi: {question}",
        ]
        if options:
            opts_block = "\n".join(f"{k}. {v}" for k, v in options.items())
            parts.append(f"Các lựa chọn:\n{opts_block}")
            parts.append(
                "Hãy kết hợp kiến thức chuyên môn và suy luận nội tại với tài liệu tham khảo (gắn [Nguồn i] cho ý lấy từ tài liệu), "
                "và kết thúc dòng cuối bằng:\nĐáp án: <chữ cái>"
            )
        if critique_feedback:
            parts.append(
                "\n--- PHẢN BIỆN TỪ JUDGE Ở VÒNG TRƯỚC ---\n"
                f"Báo cáo trước của bạn:\n{previous_answer}\n\n"
                f"Góp ý cần khắc phục:\n{critique_feedback}\n\n"
                "Hãy hiệu chỉnh câu trả lời bằng cách kết hợp kiến thức y khoa chuyên môn với các nguồn [Nguồn i] phù hợp (không bịa trích dẫn)."
            )
        return "\n\n".join(parts)

    async def answer(
        self,
        question: str,
        options: Optional[dict[str, str]] = None,
        *,
        round_index: int = 1,
        score_threshold: Optional[float] = None,
        cached_result: Any = None,
        cached_evidence: Optional[list[RetrievedEvidence]] = None,
        previous_answer: str = "",
        critique_feedback: str = "",
        on_retrieved: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
    ) -> tuple[ExpertReport, Any]:
        """Retrieve (if round 1) + abstain check + grounded LLM generation."""
        if cached_result is None:
            filtered_res, evidence, abstained, top_rr, ret_latency = await self.retrieve_evidence(
                question, options, score_threshold=score_threshold
            )
            if on_retrieved is not None:
                await on_retrieved(
                    {
                        "abstained": abstained,
                        "top_rerank_score": top_rr,
                        "citations": [e.model_dump() for e in evidence],
                        "retrieval_latency_sec": ret_latency,
                    }
                )
        else:
            filtered_res = cached_result
            abstained = len(filtered_res.contexts) == 0
            evidence = cached_evidence if cached_evidence is not None else (
                [] if abstained else _chunks_to_evidence(list(filtered_res.chunks))
            )
            top_rr = (
                round(float(filtered_res.top_rerank_score), 4)
                if filtered_res.top_rerank_score is not None
                else None
            )
            ret_latency = 0.0

        # Abstain: do NOT call LLM on noisy or empty context
        if abstained:
            return (
                ExpertReport(
                    agent="rag",
                    round_index=round_index,
                    content=ABSTAIN_MESSAGE,
                    pred_answer=None,
                    abstained=True,
                    abstain_reason="low_kb_relevance",
                    top_rerank_score=top_rr,
                    citations=[],
                    latency_sec=ret_latency,
                    usage=TokenUsage(),
                ),
                filtered_res,
            )

        prompt = self._build_user_prompt(
            question,
            list(filtered_res.contexts),
            options,
            previous_answer=previous_answer,
            critique_feedback=critique_feedback,
        )
        res = await self.llm.chat(
            [{"role": "user", "content": prompt}],
            system_prompt=RAG_SYSTEM,
        )
        pred = None
        if options:
            pred, _ = parse_mcq_answer(
                res["text"], valid_letters=list(options.keys()), options=options
            )

        return (
            ExpertReport(
                agent="rag",
                round_index=round_index,
                content=res["text"].strip(),
                pred_answer=pred,
                abstained=False,
                abstain_reason=None,
                top_rerank_score=top_rr,
                citations=evidence,
                latency_sec=round(ret_latency + float(res["latency_sec"]), 4),
                usage=TokenUsage(
                    prompt_tokens=int(res["prompt_tokens"]),
                    completion_tokens=int(res["completion_tokens"]),
                ),
            ),
            filtered_res,
        )
