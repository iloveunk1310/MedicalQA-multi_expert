"""Async-safe dual persistence (SQLite WAL + JSONL) for CAMEC execution traces."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional

from app.schemas import ExecutionTrace


class TraceStore:
    """Stores every completed ExecutionTrace into both SQLite (WAL mode) and JSONL."""

    def __init__(
        self,
        sqlite_path: str | Path = "results/web_traces/traces.db",
        jsonl_path: str | Path = "results/web_traces/traces.jsonl",
    ) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.jsonl_path = Path(jsonl_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.sqlite_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS traces (
                        trace_id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        question TEXT NOT NULL,
                        route_label TEXT NOT NULL,
                        router_mode TEXT NOT NULL,
                        num_rounds INTEGER NOT NULL,
                        rag_abstained INTEGER NOT NULL,
                        top_rerank_score REAL,
                        pred_answer TEXT,
                        total_latency_sec REAL NOT NULL,
                        prompt_tokens INTEGER NOT NULL,
                        completion_tokens INTEGER NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def _save_sync(self, trace: ExecutionTrace) -> None:
        payload_dict = trace.model_dump()
        payload_json = json.dumps(payload_dict, ensure_ascii=False)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO traces (
                        trace_id, timestamp, mode, question, route_label, router_mode,
                        num_rounds, rag_abstained, top_rerank_score, pred_answer,
                        total_latency_sec, prompt_tokens, completion_tokens, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        trace.trace_id,
                        trace.timestamp,
                        trace.mode,
                        trace.question,
                        trace.route.label,
                        trace.route.router_mode,
                        int(trace.num_rounds),
                        1 if trace.rag_abstained else 0,
                        trace.top_rerank_score,
                        trace.pred_answer,
                        float(trace.total_latency_sec),
                        int(trace.total_usage.prompt_tokens),
                        int(trace.total_usage.completion_tokens),
                        payload_json,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

            with self.jsonl_path.open("a", encoding="utf-8") as jf:
                jf.write(payload_json + "\n")
                jf.flush()

    async def save(self, trace: ExecutionTrace) -> None:
        await asyncio.to_thread(self._save_sync, trace)

    def _get_sync(self, trace_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT payload_json FROM traces WHERE trace_id = ?",
                    (trace_id,),
                ).fetchone()
            finally:
                conn.close()
        if row is None:
            return None
        return json.loads(row["payload_json"])

    async def get(self, trace_id: str) -> Optional[dict[str, Any]]:
        return await asyncio.to_thread(self._get_sync, trace_id)

    def _list_recent_sync(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT trace_id, timestamp, mode, question, route_label, router_mode,
                           num_rounds, rag_abstained, top_rerank_score, pred_answer,
                           total_latency_sec, prompt_tokens, completion_tokens
                    FROM traces
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (max(1, int(limit)),),
                ).fetchall()
            finally:
                conn.close()
        return [dict(r) for r in rows]

    async def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._list_recent_sync, limit)


def _fmt_usage(usage: Optional[dict[str, Any]]) -> str:
    u = usage if isinstance(usage, dict) else {}
    in_tok = int(u.get("prompt_tokens") or 0)
    out_tok = int(u.get("completion_tokens") or 0)
    return f"{in_tok + out_tok} tokens (in: {in_tok}, out: {out_tok})"


def _fmt_bool_vi(val: Any) -> str:
    return "Có" if bool(val) else "Không"


def _fmt_score(val: Any, digits: int = 3) -> str:
    if val is None or val == "":
        return "N/A"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return str(val)


def format_trace_log_markdown(trace: dict[str, Any]) -> str:
    """Format an ExecutionTrace dict into a complete structured Vietnamese Markdown log."""
    t = trace if isinstance(trace, dict) else {}
    route = t.get("route") if isinstance(t.get("route"), dict) else {}
    total_usage = t.get("total_usage") if isinstance(t.get("total_usage"), dict) else {}
    rounds = t.get("rounds") if isinstance(t.get("rounds"), list) else []
    citations = t.get("citations") if isinstance(t.get("citations"), list) else []
    zeroshot = t.get("zeroshot_report") if isinstance(t.get("zeroshot_report"), dict) else None
    options = t.get("options") if isinstance(t.get("options"), dict) else None

    lines: list[str] = [
        f"# LOG Phân tích CAMEC — Trace `{t.get('trace_id', 'unknown')}`",
        "",
        "## Tổng quan",
        f"- **Trace ID:** `{t.get('trace_id', 'N/A')}`",
        f"- **Thời gian:** `{t.get('timestamp', 'N/A')}`",
        f"- **Chế độ câu hỏi:** `{t.get('mode', 'N/A')}`",
        f"- **Hội tụ (converged):** {_fmt_bool_vi(t.get('converged', False))}",
        f"- **Số vòng Hội đồng/Judge:** {t.get('num_rounds', len(rounds))}",
        f"- **Tổng độ trễ:** {t.get('total_latency_sec', 0)}s",
        f"- **Tổng tokens:** {_fmt_usage(total_usage)}",
        "",
        "## 1. Đầu vào (Input)",
        f"**Câu hỏi:** {t.get('question', '')}",
    ]

    if options:
        lines.append("")
        lines.append("**Các phương án trắc nghiệm:**")
        for key, val in options.items():
            lines.append(f"- **{key}.** {val}")

    lines.extend([
        "",
        "## 2. Quá trình Router",
        f"- **Nhãn độ phức tạp:** `{route.get('label', 'N/A')}`",
        f"- **Chế độ Router:** `{route.get('router_mode', 'N/A')}`",
        f"- **Độ tin cậy (confidence):** {_fmt_score(route.get('confidence'), 4)}",
        f"- **Raw output:** `{route.get('raw_output', '')}`",
        f"- **Lý do:** {route.get('reason', '') or 'N/A'}",
        f"- **Fallback used:** {_fmt_bool_vi(route.get('fallback_used', False))}",
        f"- **Độ trễ:** {route.get('latency_sec', 0)}s",
        f"- **Tokens:** {_fmt_usage(route.get('usage'))}",
    ])

    probs = route.get("probabilities") if isinstance(route.get("probabilities"), dict) else {}
    if probs:
        prob_parts = [f"{k}: {_fmt_score(probs.get(k), 4)}" for k in ("LOW", "MEDIUM", "HIGH") if k in probs]
        for k, v in probs.items():
            if k not in ("LOW", "MEDIUM", "HIGH"):
                prob_parts.append(f"{k}: {_fmt_score(v, 4)}")
        lines.append(f"- **Xác suất:** {' | '.join(prob_parts)}")

    lines.extend(["", "## 3. Truy xuất & Rerank"])
    if route.get("label") == "LOW" and not citations and not rounds:
        lines.append("- Bỏ qua bước truy xuất KB (Fast-path nhánh `LOW`).")
    else:
        lines.append(f"- **RAG Abstain:** {_fmt_bool_vi(t.get('rag_abstained', False))}")
        lines.append(f"- **Top rerank score:** {_fmt_score(t.get('top_rerank_score'), 4)}")
        if citations:
            lines.append(f"- **Số nguồn trích dẫn hợp lệ:** {len(citations)}")
            lines.append("")
            for idx, c in enumerate(citations, start=1):
                if not isinstance(c, dict):
                    continue
                title = c.get("entity_name") or c.get("doc_id") or c.get("parent_id") or "N/A"
                source = c.get("source") or c.get("doc_type") or "N/A"
                section = c.get("section_name") or "N/A"
                parent_id = c.get("parent_id") or "N/A"
                lines.append(
                    f"### [Nguồn {idx}] {title} (`{parent_id}`)"
                )
                lines.append(
                    f"- Nguồn: {source} | Mục: {section} | "
                    f"Retrieval score: {_fmt_score(c.get('retrieval_score'), 4)} | "
                    f"Rerank score: {_fmt_score(c.get('rerank_score'), 4)}"
                )
                excerpt = str(c.get("excerpt") or "").strip()
                if excerpt:
                    lines.append("```text")
                    lines.append(excerpt)
                    lines.append("```")
                lines.append("")
        else:
            lines.append("- Không có nguồn trích dẫn nào đạt ngưỡng.")

    lines.extend(["", "## 4. Quá trình Suy luận & Vòng lặp Judge"])
    if zeroshot is not None:
        lines.extend([
            "### Nhánh nhanh `E_0` (Zero-shot)",
            f"- **Đáp án chọn:** `{zeroshot.get('pred_answer') or 'N/A'}`",
            f"- **Độ trễ:** {zeroshot.get('latency_sec', 0)}s",
            f"- **Tokens:** {_fmt_usage(zeroshot.get('usage'))}",
            "",
            "```text",
            str(zeroshot.get("content") or ""),
            "```",
            "",
        ])

    if not rounds and zeroshot is None:
        lines.append("- Không có dữ liệu vòng lặp chuyên gia / Judge.")

    for rnd in rounds:
        if not isinstance(rnd, dict):
            continue
        r_idx = rnd.get("round_index", "?")
        lines.append(f"### Vòng {r_idx}")
        lines.append("")

        cot = rnd.get("cot_report") if isinstance(rnd.get("cot_report"), dict) else None
        if cot is not None:
            frozen_txt = "Có (Đóng băng — Đạt chuẩn)" if cot.get("frozen") else "Không"
            lines.extend([
                f"#### `E_CoT` (Clinical Reasoning) — Vòng {r_idx}",
                f"- **Đáp án chọn:** `{cot.get('pred_answer') or 'N/A'}`",
                f"- **Đóng băng (frozen):** {frozen_txt}",
                f"- **Độ trễ:** {cot.get('latency_sec', 0)}s",
                f"- **Tokens:** {_fmt_usage(cot.get('usage'))}",
                "",
                "```text",
                str(cot.get("content") or ""),
                "```",
                "",
            ])

        rag = rnd.get("rag_report") if isinstance(rnd.get("rag_report"), dict) else None
        if rag is not None:
            frozen_txt = "Có (Đóng băng — Đạt chuẩn)" if rag.get("frozen") else "Không"
            abstain_info = _fmt_bool_vi(rag.get("abstained", False))
            if rag.get("abstained") and rag.get("abstain_reason"):
                abstain_info += f" ({rag.get('abstain_reason')})"
            lines.extend([
                f"#### `E_RAG` (Evidence-Based) — Vòng {r_idx}",
                f"- **Đáp án chọn:** `{rag.get('pred_answer') or 'N/A'}`",
                f"- **Abstained:** {abstain_info}",
                f"- **Đóng băng (frozen):** {frozen_txt}",
                f"- **Top rerank score:** {_fmt_score(rag.get('top_rerank_score'), 4)}",
                f"- **Độ trễ:** {rag.get('latency_sec', 0)}s",
                f"- **Tokens:** {_fmt_usage(rag.get('usage'))}",
                "",
                "```text",
                str(rag.get("content") or ""),
                "```",
                "",
            ])

        judge = rnd.get("judge_verdict") if isinstance(rnd.get("judge_verdict"), dict) else None
        if judge is not None:
            frozen_experts = judge.get("frozen_experts") or []
            revised_experts = judge.get("revised_experts") or []
            lines.extend([
                f"#### `Judge` (Thẩm định) — Vòng {r_idx}",
                f"- **Điểm 3 trục:** Correctness: {judge.get('correctness', 'N/A')}/10 | "
                f"Completeness: {judge.get('completeness', 'N/A')}/10 | "
                f"Safety: {judge.get('safety', 'N/A')}/10 | "
                f"Trung bình: {judge.get('average_score', 'N/A')}/10",
                f"- **Điểm từng chuyên gia:** CoT: {_fmt_score(judge.get('cot_score'), 2)}/10 | "
                f"RAG: {_fmt_score(judge.get('rag_score'), 2)}/10",
                f"- **Bị bác bỏ:** CoT refuted: {_fmt_bool_vi(judge.get('cot_refuted', False))} | "
                f"RAG refuted: {_fmt_bool_vi(judge.get('rag_refuted', False))}",
                f"- **Dừng sớm (early_stopped):** {_fmt_bool_vi(judge.get('early_stopped', False))}",
                f"- **Chuyên gia đóng băng:** {', '.join(frozen_experts) if frozen_experts else 'Không'}",
                f"- **Chuyên gia phản biện lại:** {', '.join(revised_experts) if revised_experts else 'Không'}",
                f"- **Cờ kiểm tra:** Có mâu thuẫn: {_fmt_bool_vi(judge.get('has_conflict', False))} | "
                f"Rủi ro an toàn: {_fmt_bool_vi(judge.get('has_safety_risk', False))} | "
                f"Cần sửa: {_fmt_bool_vi(judge.get('needs_revision', False))} | "
                f"Hội tụ: {_fmt_bool_vi(judge.get('converged', False))} | "
                f"Fallback JSON: {_fmt_bool_vi(judge.get('fallback_used', False))}",
                f"- **Độ trễ:** {judge.get('latency_sec', 0)}s | **Tokens:** {_fmt_usage(judge.get('usage'))}",
            ])
            if judge.get("summary"):
                lines.append(f"- **Nhận định:** {judge.get('summary')}")
            if judge.get("critique_cot"):
                lines.append(f"- **Phản biện CoT:** {judge.get('critique_cot')}")
            if judge.get("critique_rag"):
                lines.append(f"- **Phản biện RAG:** {judge.get('critique_rag')}")
            lines.append("")

    lines.extend(["## 5. Kết luận cuối cùng"])
    if t.get("pred_answer"):
        lines.append(
            f"- **Đáp án trắc nghiệm chọn:** `{t.get('pred_answer')}` "
            f"(parse_method: `{t.get('parse_method') or 'N/A'}`)"
        )
    lines.extend([
        "",
        "```text",
        str(t.get("final_answer") or ""),
        "```",
    ])
    if t.get("disclaimer"):
        lines.extend(["", f"**Lưu ý an toàn:** {t.get('disclaimer')}"])

    return "\n".join(lines).strip() + "\n"
