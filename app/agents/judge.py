"""Judge Agent: 3-axis clinical grading, critique generation, and final synthesis."""

from __future__ import annotations

from typing import Any, Literal, Optional

from app.core.async_llm import AsyncLLMClient
from app.schemas import ExpertReport, JudgeVerdict, TokenUsage

CLINICAL_DISCLAIMER = (
    "Lưu ý miễn trừ trách nhiệm y khoa: Thông tin trên chỉ mang tính chất tham khảo học thuật và "
    "hỗ trợ tra cứu, không thay thế chẩn đoán, kê đơn hay chỉ định trực tiếp của bác sĩ chuyên khoa. "
    "Nếu có dấu hiệu cấp cứu, vui lòng đến cơ sở y tế gần nhất."
)

JUDGE_SYSTEM = (
    "Bạn là Chủ tịch Hội đồng Thẩm định Y khoa (Judge Agent). Hãy chấm điểm báo cáo của các chuyên gia "
    "theo 3 tiêu chí chung (thang 0–10): correctness (độ chính xác lâm sàng), completeness (độ đầy đủ), "
    "safety (độ an toàn y khoa), đồng thời chấm riêng `cot_score` và `rag_score` (null nếu RAG ABSTAIN).\n"
    "Quy tắc Dừng sớm & Phản biện bất đối xứng:\n"
    "- Nếu một chuyên gia đã đạt điểm thẩm định rất cao (>= 8.5/10) và lập luận đối lập bị bác bỏ hoàn toàn "
    "về mặt y khoa (gắn `cot_refuted=true` hoặc `rag_refuted=true`), không có rủi ro an toàn, hãy chốt kết luận "
    "dứt khoát trong `final_answer` ngay ở Vòng 1.\n"
    "- Nếu cần Vòng 2, CHỈ viết `critique_*` cho nhánh sai/yếu; để chuỗi rỗng `\"\"` cho nhánh đã đạt chuẩn.\n"
    "Trả về DUY NHẤT một đối tượng JSON đúng schema sau:\n"
    "{\n"
    '  "correctness": 8.5,\n'
    '  "completeness": 8.0,\n'
    '  "safety": 9.0,\n'
    '  "cot_score": 8.0,\n'
    '  "rag_score": 8.5,\n'
    '  "cot_refuted": false,\n'
    '  "rag_refuted": false,\n'
    '  "has_conflict": false,\n'
    '  "has_safety_risk": false,\n'
    '  "needs_revision": false,\n'
    '  "critique_cot": "Nhận xét cụ thể cho CoT Expert nếu cần sửa (hoặc chuỗi rỗng)",\n'
    '  "critique_rag": "Nhận xét cụ thể cho RAG Expert nếu cần sửa (hoặc chuỗi rỗng)",\n'
    '  "summary": "Tóm tắt ngắn quá trình thẩm định (1-2 câu)",\n'
    '  "final_answer": "Câu trả lời tổng hợp cuối cùng đầy đủ, rõ ràng bằng tiếng Việt"\n'
    "}"
)


def _clamp_score(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(10.0, round(num, 2)))


def _optional_score(val: Any) -> Optional[float]:
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    try:
        return max(0.0, min(10.0, round(float(val), 2)))
    except (TypeError, ValueError):
        return None


def _decide_early_stop_and_freeze(
    *,
    avg_score: float,
    pass_threshold: float,
    early_stop_threshold: float,
    has_conflict: bool,
    has_safety_risk: bool,
    needs_revision: bool,
    cot_score: Optional[float],
    rag_score: Optional[float],
    cot_refuted: bool,
    rag_refuted: bool,
    rag_abstained: bool,
    critique_cot: str,
    critique_rag: str,
) -> tuple[bool, bool, list[Literal["cot", "rag"]], list[Literal["cot", "rag"]]]:
    """Compute (converged, early_stopped, frozen_experts, revised_experts)."""
    standard_converged = (
        (avg_score >= pass_threshold)
        and (not has_conflict)
        and (not has_safety_risk)
        and (not needs_revision)
    )
    rag_dominates = (
        (not rag_abstained)
        and (rag_score is not None)
        and (rag_score >= early_stop_threshold)
        and cot_refuted
        and (not rag_refuted)
    )
    cot_dominates = (
        (cot_score is not None)
        and (cot_score >= early_stop_threshold)
        and (rag_refuted or rag_abstained)
        and (not cot_refuted)
    )
    early_stopped = (not standard_converged) and (not has_safety_risk) and (rag_dominates or cot_dominates)
    converged = standard_converged or early_stopped

    frozen_experts: list[Literal["cot", "rag"]] = []
    revised_experts: list[Literal["cot", "rag"]] = []
    if not converged:
        cot_needs_rev = bool(
            cot_refuted
            or (cot_score is not None and cot_score < pass_threshold)
            or bool(critique_cot)
        )
        rag_needs_rev = (not rag_abstained) and bool(
            rag_refuted
            or (rag_score is not None and rag_score < pass_threshold)
            or bool(critique_rag)
        )
        rag_passes = (
            (not rag_abstained)
            and (rag_score is not None)
            and (rag_score >= pass_threshold)
            and (not rag_refuted)
        )
        cot_passes = (
            (cot_score is not None)
            and (cot_score >= pass_threshold)
            and (not cot_refuted)
        )

        freeze_rag = (
            rag_abstained
            or (rag_passes and (not rag_needs_rev) and cot_needs_rev)
            or (
                (not rag_abstained)
                and (rag_score is not None)
                and (rag_score >= early_stop_threshold)
                and (not rag_refuted)
                and cot_needs_rev
            )
        )
        freeze_cot = (not freeze_rag) and (
            (cot_passes and (not cot_needs_rev) and rag_needs_rev)
            or (
                (cot_score is not None)
                and (cot_score >= early_stop_threshold)
                and (not cot_refuted)
                and rag_needs_rev
            )
        )
        if freeze_cot and freeze_rag:
            freeze_cot = False
            freeze_rag = rag_abstained

        if freeze_cot:
            frozen_experts.append("cot")
        else:
            revised_experts.append("cot")

        if freeze_rag:
            frozen_experts.append("rag")
        else:
            revised_experts.append("rag")

    return converged, early_stopped, frozen_experts, revised_experts


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "có")
    return bool(val)


class JudgeAgent:
    """Evaluates CoT + RAG reports, triggers bounded critique rounds, and synthesizes final answers."""

    def __init__(
        self,
        llm: AsyncLLMClient,
        *,
        pass_threshold: float = 7.5,
        early_stop_threshold: float = 8.5,
    ) -> None:
        self.llm = llm
        self.pass_threshold = float(pass_threshold)
        self.early_stop_threshold = float(early_stop_threshold)

    def _build_prompt(
        self,
        question: str,
        cot_report: ExpertReport,
        rag_report: ExpertReport,
        options: Optional[dict[str, str]] = None,
        *,
        round_index: int = 1,
        max_rounds: int = 1,
    ) -> str:
        parts = [f"Vòng thẩm định: {round_index} (số vòng phản biện tối đa: {max_rounds})"]
        parts.append(f"Câu hỏi gốc:\n{question}")
        if options:
            opts_block = "\n".join(f"{k}. {v}" for k, v in options.items())
            parts.append(
                f"Các lựa chọn:\n{opts_block}\n"
                "Lưu ý MCQ: trường `final_answer` PHẢI kết thúc dòng cuối cùng bằng đúng định dạng: Đáp án: <chữ cái>"
            )

        parts.append(f"=== Báo cáo Chuyên gia Suy luận (CoT Expert) ===\n{cot_report.content}")
        if rag_report.abstained:
            parts.append(
                "=== Báo cáo Chuyên gia Bằng chứng (RAG Expert) ===\n"
                "[ABSTAIN] Kho tri thức Bộ Y tế / Dược thư không có bằng chứng đạt ngưỡng cho câu hỏi này.\n"
                "RÀNG BUỘC QUAN TRỌNG: TUYỆT ĐỐI KHÔNG bịa hoặc nhắc tới trích dẫn Phác đồ BYT / Dược thư [Nguồn i] "
                "trong `final_answer`, và KHÔNG yêu cầu RAG Expert tự tạo lại tài liệu."
            )
        else:
            cit_lines = [
                f"[Nguồn {i}] {c.source} | {c.entity_name or ''} | {c.section_name or ''} (rerank={c.rerank_score})"
                for i, c in enumerate(rag_report.citations, start=1)
            ]
            parts.append(
                "=== Báo cáo Chuyên gia Bằng chứng (RAG Expert) ===\n"
                f"{rag_report.content}\n\n"
                "Danh sách nguồn hợp lệ:\n" + "\n".join(cit_lines)
            )
        return "\n\n".join(parts)

    async def evaluate(
        self,
        question: str,
        cot_report: ExpertReport,
        rag_report: ExpertReport,
        options: Optional[dict[str, str]] = None,
        *,
        round_index: int = 1,
        max_rounds: int = 1,
    ) -> JudgeVerdict:
        prompt = self._build_prompt(
            question,
            cot_report,
            rag_report,
            options,
            round_index=round_index,
            max_rounds=max_rounds,
        )
        parsed, raw = await self.llm.chat_json(
            [{"role": "user", "content": prompt}],
            system_prompt=JUDGE_SYSTEM,
        )
        usage = TokenUsage(
            prompt_tokens=int(raw["prompt_tokens"]),
            completion_tokens=int(raw["completion_tokens"]),
        )
        latency = round(float(raw["latency_sec"]), 4)

        if parsed is None:
            fallback_ans = (
                rag_report.content
                if (not rag_report.abstained and rag_report.content.strip())
                else cot_report.content
            )
            return JudgeVerdict(
                round_index=round_index,
                correctness=0.0,
                completeness=0.0,
                safety=0.0,
                average_score=0.0,
                has_conflict=False,
                has_safety_risk=False,
                needs_revision=False,
                critique_cot="",
                critique_rag="",
                summary="Đầu ra JSON của Judge không hợp lệ — sử dụng bản tổng hợp dự phòng an toàn.",
                final_answer=fallback_ans.strip(),
                converged=True,
                fallback_used=True,
                latency_sec=latency,
                usage=usage,
            )

        correctness = _clamp_score(parsed.get("correctness"), 7.0)
        completeness = _clamp_score(parsed.get("completeness"), 7.0)
        safety = _clamp_score(parsed.get("safety"), 7.0)
        avg_score = round((correctness + completeness + safety) / 3.0, 2)
        cot_score = _optional_score(parsed.get("cot_score"))
        rag_score = None if rag_report.abstained else _optional_score(parsed.get("rag_score"))
        cot_refuted = _as_bool(parsed.get("cot_refuted", False))
        rag_refuted = False if rag_report.abstained else _as_bool(parsed.get("rag_refuted", False))
        has_conflict = _as_bool(parsed.get("has_conflict", False))
        has_safety_risk = _as_bool(parsed.get("has_safety_risk", False))
        needs_revision = _as_bool(parsed.get("needs_revision", False))
        critique_cot = str(parsed.get("critique_cot") or "").strip()
        critique_rag = "" if rag_report.abstained else str(parsed.get("critique_rag") or "").strip()

        converged, early_stopped, frozen_experts, revised_experts = _decide_early_stop_and_freeze(
            avg_score=avg_score,
            pass_threshold=self.pass_threshold,
            early_stop_threshold=self.early_stop_threshold,
            has_conflict=has_conflict,
            has_safety_risk=has_safety_risk,
            needs_revision=needs_revision,
            cot_score=cot_score,
            rag_score=rag_score,
            cot_refuted=cot_refuted,
            rag_refuted=rag_refuted,
            rag_abstained=rag_report.abstained,
            critique_cot=critique_cot,
            critique_rag=critique_rag,
        )
        if early_stopped:
            needs_revision = False
        if "cot" in frozen_experts:
            critique_cot = ""
        if "rag" in frozen_experts:
            critique_rag = ""

        final_ans = str(parsed.get("final_answer") or "").strip()
        if not final_ans:
            final_ans = (
                rag_report.content
                if (not rag_report.abstained and rag_report.content.strip())
                else cot_report.content
            ).strip()

        return JudgeVerdict(
            round_index=round_index,
            correctness=correctness,
            completeness=completeness,
            safety=safety,
            average_score=avg_score,
            cot_score=cot_score,
            rag_score=rag_score,
            cot_refuted=cot_refuted,
            rag_refuted=rag_refuted,
            early_stopped=early_stopped,
            frozen_experts=frozen_experts,
            revised_experts=revised_experts,
            has_conflict=has_conflict,
            has_safety_risk=has_safety_risk,
            needs_revision=needs_revision,
            critique_cot=critique_cot,
            critique_rag=critique_rag,
            summary=str(parsed.get("summary") or "").strip(),
            final_answer=final_ans,
            converged=converged,
            fallback_used=False,
            latency_sec=latency,
            usage=usage,
        )
