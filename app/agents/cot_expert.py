"""Clinical Reasoning (Chain-of-Thought) Expert Agent."""

from __future__ import annotations

from typing import Optional

from parse_utils import parse_mcq_answer

from app.core.async_llm import AsyncLLMClient
from app.schemas import ExpertReport, TokenUsage

COT_SYSTEM = (
    "Bạn là chuyên gia suy luận lâm sàng (CoT Expert). Hãy phân tích vấn đề y khoa từng bước, "
    "rõ ràng, khách quan và an toàn bằng tiếng Việt:\n"
    "1. Xác định dữ kiện cốt lõi và yêu cầu câu hỏi (đặc biệt lưu ý từ phủ định nếu có).\n"
    "2. Trình bày cơ chế bệnh sinh, giả thuyết chẩn đoán phân biệt hoặc nguyên tắc dược lý liên quan.\n"
    "3. Lập luận loại trừ và kết luận ngắn gọn, rõ ràng."
)


class CoTExpertAgent:
    """Step-by-step clinical reasoning specialist supporting Judge critique revision rounds."""

    def __init__(self, llm: AsyncLLMClient) -> None:
        self.llm = llm

    def _build_user_prompt(
        self,
        question: str,
        options: Optional[dict[str, str]] = None,
        *,
        previous_answer: str = "",
        critique_feedback: str = "",
    ) -> str:
        parts = [f"Câu hỏi: {question}"]
        if options:
            opts_block = "\n".join(f"{k}. {v}" for k, v in options.items())
            parts.append(f"Các lựa chọn:\n{opts_block}")
            parts.append(
                "Hãy suy luận từng bước rồi kết thúc dòng cuối cùng bằng đúng định dạng:\n"
                "Đáp án: <chữ cái>"
            )
        if critique_feedback:
            parts.append(
                "\n--- PHẢN BIỆN TỪ JUDGE Ở VÒNG TRƯỚC ---\n"
                f"Câu trả lời trước của bạn:\n{previous_answer}\n\n"
                f"Góp ý cần khắc phục:\n{critique_feedback}\n\n"
                "Hãy rà soát lại lập luận, sửa các thiếu sót hoặc rủi ro an toàn và đưa ra bản cập nhật."
            )
        return "\n\n".join(parts)

    async def answer(
        self,
        question: str,
        options: Optional[dict[str, str]] = None,
        *,
        round_index: int = 1,
        previous_answer: str = "",
        critique_feedback: str = "",
    ) -> ExpertReport:
        prompt = self._build_user_prompt(
            question,
            options,
            previous_answer=previous_answer,
            critique_feedback=critique_feedback,
        )
        res = await self.llm.chat(
            [{"role": "user", "content": prompt}],
            system_prompt=COT_SYSTEM,
        )
        pred = None
        if options:
            pred, _ = parse_mcq_answer(
                res["text"], valid_letters=list(options.keys()), options=options
            )

        return ExpertReport(
            agent="cot",
            round_index=round_index,
            content=res["text"].strip(),
            pred_answer=pred,
            latency_sec=round(float(res["latency_sec"]), 4),
            usage=TokenUsage(
                prompt_tokens=int(res["prompt_tokens"]),
                completion_tokens=int(res["completion_tokens"]),
            ),
        )
