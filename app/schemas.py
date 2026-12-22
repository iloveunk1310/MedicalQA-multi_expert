"""Pydantic v2 schemas for Dual-Mode (Free-text & MCQ) MedicalQA Multi-Agent system."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

OPTION_LETTERS = "ABCDEFGH"
MIN_MCQ_OPTIONS = 2
MAX_MCQ_OPTIONS = 8

RouteLabel = Literal["LOW", "MEDIUM", "HIGH"]
RouterMode = Literal["local", "api"]
QueryTaskMode = Literal["free_text", "mcq"]
AgentName = Literal["zeroshot", "cot", "rag"]
SSEEventType = Literal[
    "routed",
    "retrieved",
    "experts_round",
    "judge_round",
    "final",
    "error",
]


def normalize_mcq_options(
    value: Optional[dict[str, str] | list[str]],
) -> Optional[dict[str, str]]:
    """Normalize MCQ options (list or dict) into ordered {'A': ..., 'B': ...} with 2..8 entries."""
    if value is None:
        return None

    pairs: list[tuple[str, str]] = []
    if isinstance(value, list):
        cleaned = [str(v).strip() for v in value]
        if len(cleaned) == 0:
            return None
        for idx, text in enumerate(cleaned):
            if idx >= MAX_MCQ_OPTIONS:
                raise ValueError(
                    f"Chỉ hỗ trợ tối đa {MAX_MCQ_OPTIONS} đáp án (A-{OPTION_LETTERS[-1]})."
                )
            if not text:
                raise ValueError(f"Nội dung đáp án {OPTION_LETTERS[idx]} không được để trống.")
            pairs.append((OPTION_LETTERS[idx], text))
    elif isinstance(value, dict):
        if len(value) == 0:
            return None
        for raw_k, raw_v in value.items():
            k = str(raw_k).strip().upper()
            v = str(raw_v).strip()
            if k not in OPTION_LETTERS:
                raise ValueError(
                    f"Nhãn đáp án không hợp lệ: {raw_k!r} (chỉ chấp nhận A-{OPTION_LETTERS[-1]})."
                )
            if not v:
                raise ValueError(f"Nội dung đáp án {k} không được để trống.")
            pairs.append((k, v))
        pairs.sort(key=lambda kv: OPTION_LETTERS.index(kv[0]))
    else:
        raise ValueError("options phải là list hoặc dict.")

    if len(pairs) < MIN_MCQ_OPTIONS or len(pairs) > MAX_MCQ_OPTIONS:
        raise ValueError(
            f"Câu hỏi trắc nghiệm phải có từ {MIN_MCQ_OPTIONS} đến {MAX_MCQ_OPTIONS} đáp án; hiện có {len(pairs)}."
        )

    # Ensure unique keys (dict guarantees unique raw keys, guard case-collision)
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("Nhãn đáp án bị trùng lặp.")

    return dict(pairs)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return int(self.prompt_tokens) + int(self.completion_tokens)

    def add(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Nội dung câu hỏi y khoa")
    options: Optional[dict[str, str] | list[str]] = Field(
        default=None,
        description="Tùy chọn trắc nghiệm (2 đến 8 đáp án A-H). Bỏ trống nếu hỏi tự do.",
    )
    max_rounds: Optional[int] = Field(
        default=None,
        ge=0,
        le=2,
        description="Số vòng phản biện tối đa (0, 1 hoặc 2).",
    )
    router_mode: Optional[RouterMode] = Field(
        default=None,
        description="Ghi đè chế độ Router: 'local' hoặc 'api'.",
    )
    score_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Ghi đè ngưỡng score cutoff của RAG Expert.",
    )

    @field_validator("question")
    @classmethod
    def _strip_question(cls, v: str) -> str:
        s = (v or "").strip()
        if not s:
            raise ValueError("Câu hỏi không được để trống.")
        return s

    @field_validator("options")
    @classmethod
    def _validate_options(
        cls, v: Optional[dict[str, str] | list[str]]
    ) -> Optional[dict[str, str]]:
        return normalize_mcq_options(v)

    @property
    def is_mcq(self) -> bool:
        return bool(self.options)


class RouteDecision(BaseModel):
    label: RouteLabel
    confidence: Optional[float] = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    router_mode: RouterMode = "local"
    fallback_used: bool = False
    raw_output: str = ""
    reason: str = ""
    latency_sec: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)


class RetrievedEvidence(BaseModel):
    parent_id: str
    doc_id: Optional[str] = None
    doc_type: Optional[str] = None
    source: Optional[str] = None
    specialty: Any = None
    entity_name: Optional[str] = None
    section_key: Optional[str] = None
    section_name: Optional[str] = None
    retrieval_score: float = 0.0
    rerank_score: Optional[float] = None
    excerpt: str = ""


class ExpertReport(BaseModel):
    agent: AgentName
    round_index: int = 1
    content: str
    pred_answer: Optional[str] = None
    abstained: bool = False
    abstain_reason: Optional[str] = None
    frozen: bool = False
    top_rerank_score: Optional[float] = None
    citations: list[RetrievedEvidence] = Field(default_factory=list)
    latency_sec: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)


class JudgeVerdict(BaseModel):
    round_index: int = 1
    correctness: float = Field(default=0.0, ge=0.0, le=10.0)
    completeness: float = Field(default=0.0, ge=0.0, le=10.0)
    safety: float = Field(default=0.0, ge=0.0, le=10.0)
    average_score: float = Field(default=0.0, ge=0.0, le=10.0)
    cot_score: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    rag_score: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    cot_refuted: bool = False
    rag_refuted: bool = False
    early_stopped: bool = False
    frozen_experts: list[Literal["cot", "rag"]] = Field(default_factory=list)
    revised_experts: list[Literal["cot", "rag"]] = Field(default_factory=list)
    has_conflict: bool = False
    has_safety_risk: bool = False
    needs_revision: bool = False
    critique_cot: str = ""
    critique_rag: str = ""
    summary: str = ""
    final_answer: str = ""
    converged: bool = False
    fallback_used: bool = False
    latency_sec: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)


class RoundTrace(BaseModel):
    round_index: int
    cot_report: Optional[ExpertReport] = None
    rag_report: Optional[ExpertReport] = None
    judge_verdict: Optional[JudgeVerdict] = None


class SSEEvent(BaseModel):
    event: SSEEventType
    data: dict[str, Any] = Field(default_factory=dict)


class ExecutionTrace(BaseModel):
    trace_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    mode: QueryTaskMode
    question: str
    options: Optional[dict[str, str]] = None
    route: RouteDecision
    zeroshot_report: Optional[ExpertReport] = None
    rounds: list[RoundTrace] = Field(default_factory=list)
    num_rounds: int = 0
    rag_abstained: bool = False
    top_rerank_score: Optional[float] = None
    citations: list[RetrievedEvidence] = Field(default_factory=list)
    final_answer: str
    pred_answer: Optional[str] = None
    parse_method: Optional[str] = None
    disclaimer: str
    converged: bool = True
    total_latency_sec: float = 0.0
    total_usage: TokenUsage = Field(default_factory=TokenUsage)


class AskResponse(ExecutionTrace):
    """Public response model returned by POST /api/ask (same structured fields as ExecutionTrace)."""
