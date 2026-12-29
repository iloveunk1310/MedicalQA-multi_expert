"""Fast-path Zero-shot agent supporting both Free-text clinical QA and MCQ (2-8 options)."""

from __future__ import annotations

from typing import Optional

from parse_utils import parse_mcq_answer
from prompts import format_mcq_prompt

from app.core.async_llm import AsyncLLMClient
from app.schemas import ExpertReport, TokenUsage

ZEROSHOT_FREETEXT_SYSTEM = (
    "Bạn là một bác sĩ chuyên khoa tận tâm. Hãy trả lời câu hỏi y khoa một cách rõ ràng, "
    "ngắn gọn, chính xác và an toàn bằng tiếng Việt. Nếu câu hỏi liên quan dấu hiệu cấp cứu "
    "nguy hiểm, hãy nhắc người bệnh đi khám kịp thời."
)


class ZeroShotAgent:
    """Fast-path direct answering agent (used when ComplexityRouter classifies LOW)."""

    def __init__(self, llm: AsyncLLMClient) -> None:
        self.llm = llm

    async def answer(
        self,
        question: str,
        options: Optional[dict[str, str]] = None,
    ) -> ExpertReport:
        if options:
            prompt = format_mcq_prompt(question, options, "zeroshot")
            system_prompt = "Bạn là một bác sĩ chuyên khoa. Luôn tuân thủ định dạng trả lời trắc nghiệm."
            res = await self.llm.chat(
                [{"role": "user", "content": prompt}],
                system_prompt=system_prompt,
            )
            valid_letters = list(options.keys())
            pred, _ = parse_mcq_answer(
                res["text"], valid_letters=valid_letters, options=options
            )
        else:
            res = await self.llm.chat(
                [{"role": "user", "content": question}],
                system_prompt=ZEROSHOT_FREETEXT_SYSTEM,
            )
            pred = None

        return ExpertReport(
            agent="zeroshot",
            round_index=1,
            content=res["text"].strip(),
            pred_answer=pred,
            latency_sec=round(float(res["latency_sec"]), 4),
            usage=TokenUsage(
                prompt_tokens=int(res["prompt_tokens"]),
                completion_tokens=int(res["completion_tokens"]),
            ),
        )
