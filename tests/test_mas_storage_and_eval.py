"""Unit tests for TraceStore (SQLite WAL + JSONL) and run_mas_eval compatibility with evaluate.py."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from app.schemas import (
    ExecutionTrace,
    ExpertReport,
    JudgeVerdict,
    RetrievedEvidence,
    RouteDecision,
    RoundTrace,
    TokenUsage,
)
from app.storage.trace_store import TraceStore, format_trace_log_markdown
from evaluate import evaluate_mcq, evaluate_router_oracle
from scripts.run_mas_eval import build_eval_output_path, run_batch_eval


def _make_trace(trace_id: str, question: str = "Q?", pred: str | None = "B") -> ExecutionTrace:
    return ExecutionTrace(
        trace_id=trace_id,
        mode="mcq" if pred else "free_text",
        question=question,
        options={"A": "1", "B": "2", "C": "3", "D": "4"} if pred else None,
        route=RouteDecision(label="MEDIUM", confidence=0.81, router_mode="local"),
        num_rounds=1,
        rag_abstained=False,
        top_rerank_score=0.77,
        final_answer=f"Kết luận\nĐáp án: {pred}" if pred else "Kết luận tự do",
        pred_answer=pred,
        parse_method="loose" if pred else None,
        disclaimer="Disclaimer.",
        total_latency_sec=1.25,
        total_usage=TokenUsage(prompt_tokens=100, completion_tokens=40),
    )


class _FakeEvalOrchestrator:
    def __init__(self, answers: dict[str, str]):
        self.answers = answers
        self.calls = 0

    async def run(self, req):
        self.calls += 1
        pred = self.answers.get(req.question, "A")
        return _make_trace(f"t_{self.calls}", question=req.question, pred=pred)


class TestTraceStoreAndEval(unittest.TestCase):
    def test_sqlite_wal_and_jsonl_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "traces.db"
            jl = Path(tmp) / "traces.jsonl"
            store = TraceStore(sqlite_path=db, jsonl_path=jl)

            t1 = _make_trace("abc123", question="Câu 1", pred="B")
            asyncio.run(store.save(t1))

            loaded = asyncio.run(store.get("abc123"))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["trace_id"], "abc123")
            self.assertEqual(loaded["route"]["label"], "MEDIUM")

            recent = asyncio.run(store.list_recent(limit=5))
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["trace_id"], "abc123")

            lines = jl.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["trace_id"], "abc123")

    def test_batch_eval_resume_and_evaluate_py_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp)
            items = [
                {
                    "id": "q1",
                    "difficulty_level": "Easy",
                    "medical_topic": ["Cardiology"],
                    "question": "Q1",
                    "options": ["a", "b", "c", "d"],
                    "answer": "B",
                },
                {
                    "id": "q2",
                    "difficulty_level": "Hard",
                    "medical_topic": ["Nephrology"],
                    "question": "Q2",
                    "options": ["a", "b", "c", "d"],
                    "answer": "C",
                },
            ]
            # Write matching zeroshot baseline so Oracle Router evaluates pairs too
            zs_path = res_dir / "vm14k_zeroshot_m1.jsonl"
            with zs_path.open("w", encoding="utf-8") as f:
                for it, pred in zip(items, ["B", "A"]):
                    f.write(
                        json.dumps(
                            {
                                "id": it["id"],
                                "difficulty": it["difficulty_level"],
                                "gold_answer": it["answer"],
                                "pred_answer": pred,
                                "raw_output": f"Đáp án: {pred}",
                                "latency_sec": 0.5,
                                "prompt_tokens": 50,
                                "completion_tokens": 5,
                                "model": "m1",
                                "strategy": "zeroshot",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            out_path = build_eval_output_path(res_dir, "m1", run_tag="t1")
            orch = _FakeEvalOrchestrator({"Q1": "B", "Q2": "C"})
            stats1 = asyncio.run(run_batch_eval(items, orch, out_path, model_label="m1", run_tag="t1"))
            self.assertEqual(stats1["succeeded"], 2)
            self.assertEqual(orch.calls, 2)

            # Resume run skips already completed IDs
            stats2 = asyncio.run(run_batch_eval(items, orch, out_path, model_label="m1", run_tag="t1"))
            self.assertEqual(stats2["skipped"], 2)
            self.assertEqual(stats2["succeeded"], 0)
            self.assertEqual(orch.calls, 2)

            df_mcq = evaluate_mcq(res_dir)
            self.assertIsNotNone(df_mcq)
            self.assertIn("camec:t1", set(df_mcq["strategy"].tolist()))
            self.assertTrue((res_dir / "summary_mcq.csv").exists())

            df_oracle = evaluate_router_oracle(res_dir)
            self.assertIsNotNone(df_oracle)
            self.assertTrue((res_dir / "summary_router_oracle.csv").exists())

    def test_format_trace_log_markdown_multi_round_and_fastpath(self) -> None:
        multi = ExecutionTrace(
            trace_id="mr001",
            mode="mcq",
            question="Câu hỏi lâm sàng nhiều vòng?",
            options={"A": "Lựa chọn A", "B": "Lựa chọn B", "C": "Lựa chọn C", "D": "Lựa chọn D"},
            route=RouteDecision(
                label="HIGH",
                confidence=0.92,
                probabilities={"LOW": 0.03, "MEDIUM": 0.05, "HIGH": 0.92},
                router_mode="local",
                raw_output="HIGH",
                reason="Phức tạp đa cơ quan",
                latency_sec=0.45,
                usage=TokenUsage(prompt_tokens=30, completion_tokens=1),
            ),
            citations=[
                RetrievedEvidence(
                    parent_id="p_1",
                    entity_name="Suy tim cấp",
                    source="BYT",
                    section_name="Điều trị",
                    retrieval_score=0.61,
                    rerank_score=0.84,
                    excerpt="Nội dung hướng dẫn điều trị suy tim cấp.",
                )
            ],
            rounds=[
                RoundTrace(
                    round_index=1,
                    cot_report=ExpertReport(
                        agent="cot",
                        round_index=1,
                        content="Phân tích CoT vòng 1.",
                        pred_answer="A",
                        frozen=False,
                        latency_sec=1.1,
                        usage=TokenUsage(prompt_tokens=100, completion_tokens=40),
                    ),
                    rag_report=ExpertReport(
                        agent="rag",
                        round_index=1,
                        content="Phân tích RAG vòng 1 theo [Nguồn 1].",
                        pred_answer="B",
                        frozen=False,
                        top_rerank_score=0.84,
                        latency_sec=1.2,
                        usage=TokenUsage(prompt_tokens=200, completion_tokens=50),
                    ),
                    judge_verdict=JudgeVerdict(
                        round_index=1,
                        correctness=8.0,
                        completeness=7.5,
                        safety=8.5,
                        average_score=8.0,
                        cot_score=6.0,
                        rag_score=8.7,
                        cot_refuted=True,
                        rag_refuted=False,
                        early_stopped=False,
                        frozen_experts=["rag"],
                        revised_experts=["cot"],
                        has_conflict=True,
                        has_safety_risk=False,
                        needs_revision=True,
                        critique_cot="Cần xem lại chống chỉ định.",
                        critique_rag="",
                        summary="Giữ RAG, yêu cầu CoT phản biện lại.",
                        converged=False,
                    ),
                ),
                RoundTrace(
                    round_index=2,
                    cot_report=ExpertReport(
                        agent="cot",
                        round_index=2,
                        content="Phân tích CoT vòng 2 sau sửa.",
                        pred_answer="B",
                        frozen=False,
                        latency_sec=0.9,
                        usage=TokenUsage(prompt_tokens=140, completion_tokens=45),
                    ),
                    rag_report=ExpertReport(
                        agent="rag",
                        round_index=2,
                        content="Phân tích RAG vòng 1 theo [Nguồn 1].",
                        pred_answer="B",
                        frozen=True,
                        top_rerank_score=0.84,
                        latency_sec=0.0,
                        usage=TokenUsage(),
                    ),
                    judge_verdict=JudgeVerdict(
                        round_index=2,
                        correctness=9.0,
                        completeness=9.0,
                        safety=9.5,
                        average_score=9.17,
                        cot_score=8.8,
                        rag_score=9.0,
                        early_stopped=True,
                        frozen_experts=["rag"],
                        revised_experts=["cot"],
                        has_conflict=False,
                        has_safety_risk=False,
                        needs_revision=False,
                        summary="Đã thống nhất đáp án B.",
                        converged=True,
                    ),
                ),
            ],
            num_rounds=2,
            rag_abstained=False,
            top_rerank_score=0.84,
            final_answer="Chọn B vì an toàn và phù hợp phác đồ.\nĐáp án: B",
            pred_answer="B",
            parse_method="strict",
            disclaimer="Chỉ tham khảo.",
            converged=True,
            total_latency_sec=4.2,
            total_usage=TokenUsage(prompt_tokens=470, completion_tokens=136),
        )
        md = format_trace_log_markdown(multi.model_dump())
        for token in (
            "## 1. Đầu vào (Input)",
            "## 2. Quá trình Router",
            "## 3. Truy xuất & Rerank",
            "Suy tim cấp",
            "### Vòng 1",
            "### Vòng 2",
            "E_CoT",
            "E_RAG",
            "Judge",
            "Đóng băng — Đạt chuẩn",
            "Dừng sớm (early_stopped):** Có",
            "Cần xem lại chống chỉ định.",
            "## 5. Kết luận cuối cùng",
            "Đáp án: B",
        ):
            self.assertIn(token, md)

        fast = ExecutionTrace(
            trace_id="fp001",
            mode="free_text",
            question="Huyết áp bình thường là bao nhiêu?",
            route=RouteDecision(label="LOW", confidence=0.95, router_mode="local"),
            zeroshot_report=ExpertReport(
                agent="zeroshot",
                round_index=1,
                content="Khoảng 120/80 mmHg.",
                latency_sec=0.3,
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10),
            ),
            num_rounds=0,
            final_answer="Khoảng 120/80 mmHg.",
            disclaimer="Chỉ tham khảo.",
            converged=True,
            total_latency_sec=0.5,
            total_usage=TokenUsage(prompt_tokens=20, completion_tokens=10),
        )
        fast_md = format_trace_log_markdown(fast.model_dump())
        self.assertIn("Nhánh nhanh `E_0` (Zero-shot)", fast_md)
        self.assertIn("Bỏ qua bước truy xuất KB", fast_md)
        self.assertIn("Khoảng 120/80 mmHg.", fast_md)


if __name__ == "__main__":
    unittest.main()
