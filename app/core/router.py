"""ComplexityRouter wrapping Quyet-1.0-Medium decision model (local GGUF <-> API)."""

from __future__ import annotations

import math
import re
import time
from typing import Any, Literal, Optional

from chunking.normalize import normalize_unicode

from app.core.async_llm import AsyncLLMClient
from app.schemas import RouteDecision, RouteLabel, RouterMode, TokenUsage

# Prompt version 1 verbatim semantics from chinhnc/Quyet-1.0-Medium
QUYET_SYSTEM = (
    "You are a decision model. Read the state and the question, then choose exactly one option. "
    "Base the decision only on the state and the option descriptions. Reply with the option letter only."
)
QUYET_KIND_CHOICE = "Choose the option that fits best."
QUYET_CLOSING = "Answer with one letter."

LETTER_TO_LABEL: dict[str, RouteLabel] = {
    "A": "LOW",
    "B": "MEDIUM",
    "C": "HIGH",
}

OPTION_DESCRIPTIONS: dict[str, str] = {
    "A": (
        "LOW: Câu hỏi định nghĩa, thuật ngữ, kiến thức cơ bản hoặc tra cứu sự kiện đơn lẻ "
        "trực diện; không yêu cầu chẩn đoán phân biệt hay kiểm tra liều/chống chỉ định."
    ),
    "B": (
        "MEDIUM: Câu hỏi lâm sàng mức trung bình có bối cảnh triệu chứng, lựa chọn điều trị "
        "thông thường, so sánh phác đồ hoặc cần đối chiếu bằng chứng từ tài liệu."
    ),
    "C": (
        "HIGH: Câu hỏi phức tạp cần suy luận đa bước, chẩn đoán phân biệt nhiều bệnh lý, "
        "liên quan liều lượng thuốc, tương tác thuốc, chống chỉ định hoặc rủi ro an toàn cao."
    ),
}

LABEL_REASONS: dict[RouteLabel, str] = {
    "LOW": "Câu hỏi tra cứu trực diện — định tuyến nhánh nhanh Fast-path (0-shot).",
    "MEDIUM": "Câu hỏi lâm sàng cần phối hợp suy luận và bằng chứng — kích hoạt hội đồng CoT + RAG.",
    "HIGH": "Ca lâm sàng phức tạp/an toàn cao — kích hoạt hội đồng CoT + RAG và thẩm định Judge chặt chẽ.",
}


def build_quyet_messages(
    question: str,
    options: Optional[dict[str, str]] = None,
) -> tuple[str, list[dict[str, str]]]:
    """Build prompt_version=1 messages for Quyet-1.0-Medium letter-readout decision."""
    norm_q = normalize_unicode(question).strip()
    state_lines = [f"question: {norm_q}"]
    if options:
        opts_text = "\n".join(f"  {k}. {normalize_unicode(v).strip()}" for k, v in options.items())
        state_lines.append(f"options:\n{opts_text}")
    state_block = "\n".join(state_lines)

    opts_block = "\n".join(f"{letter}. {desc}" for letter, desc in OPTION_DESCRIPTIONS.items())
    user_content = (
        f"State:\n{state_block}\n\n"
        f"Question: Phân loại độ phức tạp lâm sàng của câu hỏi y khoa trên để chọn chiến lược xử lý.\n"
        f"{QUYET_KIND_CHOICE}\n\n"
        f"Options:\n{opts_block}\n\n"
        f"{QUYET_CLOSING}"
    )
    return QUYET_SYSTEM, [{"role": "user", "content": user_content}]


def calibrated_choice_probs(
    top_logprobs: Optional[dict[str, float]],
    temperature: float = 1.3313,
) -> Optional[tuple[RouteLabel, float, dict[str, float]]]:
    """Apply Quyet temperature-scaled softmax over A/B/C token logprobs."""
    if not top_logprobs:
        return None
    temp = max(float(temperature), 1e-4)

    letter_lps: dict[str, float] = {}
    for tok, lp in top_logprobs.items():
        clean = tok.strip().upper()
        if clean in LETTER_TO_LABEL:
            if clean not in letter_lps or float(lp) > letter_lps[clean]:
                letter_lps[clean] = float(lp)

    if not letter_lps:
        return None

    # Fill missing choice letters with a conservative floor relative to min observed logprob
    min_obs = min(letter_lps.values())
    floor_lp = min_obs - 10.0
    scaled: dict[str, float] = {
        letter: letter_lps.get(letter, floor_lp) / temp for letter in ("A", "B", "C")
    }
    max_s = max(scaled.values())
    exps = {letter: math.exp(val - max_s) for letter, val in scaled.items()}
    denom = sum(exps.values()) or 1.0

    probs_by_label: dict[str, float] = {
        LETTER_TO_LABEL[letter]: round(exps[letter] / denom, 4)
        for letter in ("A", "B", "C")
    }
    best_letter = max(("A", "B", "C"), key=lambda l: exps[l])
    best_label = LETTER_TO_LABEL[best_letter]
    confidence = probs_by_label[best_label]
    return best_label, confidence, probs_by_label


def parse_direct_letter(raw_text: str) -> Optional[RouteLabel]:
    """Read a direct A/B/C decision letter (or explicit LOW/MEDIUM/HIGH label) from model output."""
    if not raw_text:
        return None
    text = normalize_unicode(raw_text).strip().upper()
    if text in LETTER_TO_LABEL:
        return LETTER_TO_LABEL[text]
    if text in ("LOW", "MEDIUM", "HIGH"):
        return text  # type: ignore[return-value]

    m = re.match(r"^\s*[\(\[\*\"']*\s*([ABC])\b", text)
    if m:
        return LETTER_TO_LABEL[m.group(1)]

    m_label = re.search(r"\b(LOW|MEDIUM|HIGH)\b", text)
    if m_label:
        return m_label.group(1)  # type: ignore[return-value]
    return None


class ComplexityRouter:
    """Dual-mode (local GGUF llama-server <-> API) calibrated decision router."""

    def __init__(
        self,
        *,
        local_client: Optional[AsyncLLMClient] = None,
        api_client: Optional[AsyncLLMClient] = None,
        default_mode: RouterMode = "local",
        choice_temperature: float = 1.3313,
        timeout_sec: float = 15.0,
    ) -> None:
        self.local_client = local_client
        self.api_client = api_client
        self.default_mode: RouterMode = default_mode
        self.choice_temperature = float(choice_temperature)
        self.timeout_sec = float(timeout_sec)

    def _select_client(self, mode: RouterMode) -> Optional[AsyncLLMClient]:
        return self.local_client if mode == "local" else self.api_client

    async def classify(
        self,
        question: str,
        options: Optional[dict[str, str]] = None,
        *,
        mode_override: Optional[Literal["local", "api"]] = None,
    ) -> RouteDecision:
        mode: RouterMode = mode_override or self.default_mode
        client = self._select_client(mode)
        if client is None:
            return RouteDecision(
                label="MEDIUM",
                confidence=None,
                probabilities={},
                router_mode=mode,
                fallback_used=True,
                raw_output="",
                reason=f"Chưa cấu hình client Router cho chế độ '{mode}' — fallback an toàn về MEDIUM.",
            )

        sys_prompt, msgs = build_quyet_messages(question, options)
        max_tok = 1 if mode == "local" else 4
        t0 = time.perf_counter()
        try:
            res = await client.chat(
                msgs,
                system_prompt=sys_prompt,
                max_tokens=max_tok,
                temperature=0.0,
                logprobs=True,
                top_logprobs=10,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                timeout=self.timeout_sec,
                retry_attempts=1,
            )
        except Exception as exc:
            return RouteDecision(
                label="MEDIUM",
                confidence=None,
                probabilities={},
                router_mode=mode,
                fallback_used=True,
                raw_output=f"[ERROR] {exc}",
                reason=f"Lỗi kết nối Router ({mode}) — fallback an toàn về MEDIUM.",
                latency_sec=round(time.perf_counter() - t0, 4),
            )

        raw_text = (res.get("text") or "").strip()
        usage = TokenUsage(
            prompt_tokens=int(res.get("prompt_tokens") or 0),
            completion_tokens=int(res.get("completion_tokens") or 0),
        )
        latency = round(float(res.get("latency_sec") or (time.perf_counter() - t0)), 4)

        cal = calibrated_choice_probs(
            res.get("top_logprobs"),
            temperature=self.choice_temperature,
        )
        if cal is not None:
            label, confidence, probs = cal
            return RouteDecision(
                label=label,
                confidence=confidence,
                probabilities=probs,
                router_mode=mode,
                fallback_used=False,
                raw_output=raw_text or next(k for k, v in LETTER_TO_LABEL.items() if v == label),
                reason=LABEL_REASONS[label],
                latency_sec=latency,
                usage=usage,
            )

        direct_label = parse_direct_letter(raw_text)
        if direct_label is not None:
            return RouteDecision(
                label=direct_label,
                confidence=None,
                probabilities={},
                router_mode=mode,
                fallback_used=False,
                raw_output=raw_text,
                reason=LABEL_REASONS[direct_label],
                latency_sec=latency,
                usage=usage,
            )

        return RouteDecision(
            label="MEDIUM",
            confidence=None,
            probabilities={},
            router_mode=mode,
            fallback_used=True,
            raw_output=raw_text,
            reason=f"Đầu ra Router không hợp lệ ({raw_text!r}) — fallback an toàn về MEDIUM.",
            latency_sec=latency,
            usage=usage,
        )

    async def aclose(self) -> None:
        if self.local_client is not None:
            await self.local_client.aclose()
        if self.api_client is not None:
            await self.api_client.aclose()
