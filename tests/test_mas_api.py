"""API tests for FastAPI backend (/, /api/health, /api/samples, /api/ask, /api/ask/stream, Semaphore)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient

from app.agents.cot_expert import CoTExpertAgent
from app.agents.judge import JudgeAgent
from app.agents.rag_expert import RAGExpertAgent
from app.agents.zeroshot import ZeroShotAgent
from app.core.async_llm import load_mas_config
from app.core.orchestrator import MASOrchestrator
from app.core.router import ComplexityRouter
from app.main import create_app
from app.schemas import RouteDecision
from app.storage.trace_store import TraceStore
from rag.config import RetrievalResult, RetrievedChunk


class _DelayedMockLLM:
    def __init__(self, reply: str, delay: float = 0.0):
        self.reply = reply
        self.delay = delay

    async def chat(self, messages, **kwargs):
        if self.delay:
            await asyncio.sleep(self.delay)
        return {
            "text": self.reply,
            "latency_sec": self.delay,
            "prompt_tokens": 12,
            "completion_tokens": 6,
            "top_logprobs": None,
        }

    async def chat_json(self, messages, **kwargs):
        raw = await self.chat(messages, **kwargs)
        return json.loads(raw["text"]), raw


class _MockRouter(ComplexityRouter):
    def __init__(self, delay: float = 0.0):
        super().__init__(default_mode="local")
        self.delay = delay
        self.active = 0
        self.max_active = 0

    async def classify(self, question, options=None, *, mode_override=None):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            return RouteDecision(
                label="MEDIUM",
                confidence=0.85,
                probabilities={"LOW": 0.05, "MEDIUM": 0.85, "HIGH": 0.10},
                router_mode=mode_override or "local",
                raw_output="B",
                reason="mock route",
                latency_sec=self.delay,
            )
        finally:
            self.active -= 1


class _MockRetriever:
    def retrieve_batch(self, queries, top_k=3, apply_threshold=True):
        ch = RetrievedChunk(
            context_id="p_api",
            parent_id="p_api",
            child_ids=["c_api"],
            score=0.7,
            rerank_score=0.82,
            text="Bằng chứng API test.",
            meta={"doc_type": "clinical_guideline", "entity_name": "TĂNG HUYẾT ÁP", "section_name": "Điều trị"},
        )
        return [
            RetrievalResult(
                query=queries[0],
                contexts=[ch.text],
                chunks=[ch],
                retrieved_ids=[ch.context_id],
                retrieved_child_ids=ch.child_ids,
                top_retrieval_score=0.7,
                top_rerank_score=0.82,
            )
        ]


def _make_test_app(tmp_dir: str, delay: float = 0.0):
    cfg = load_mas_config("configs/mas_web.yaml", profile="local_4gb", load_env=False)
    cfg.max_concurrency = 1
    router = _MockRouter(delay=delay)
    orch = MASOrchestrator(
        router=router,
        zeroshot_agent=ZeroShotAgent(_DelayedMockLLM("ZS")),
        cot_agent=CoTExpertAgent(_DelayedMockLLM("CoT phân tích.\nĐáp án: C")),
        rag_agent=RAGExpertAgent(_DelayedMockLLM("RAG [Nguồn 1].\nĐáp án: C"), _MockRetriever()),
        judge_agent=JudgeAgent(
            _DelayedMockLLM(
                json.dumps(
                    {
                        "correctness": 9,
                        "completeness": 8,
                        "safety": 9,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "Tốt.",
                        "final_answer": "Kết luận.\nĐáp án: C",
                    }
                )
            )
        ),
    )
    store = TraceStore(Path(tmp_dir) / "t.db", Path(tmp_dir) / "t.jsonl")
    return create_app(config=cfg, orchestrator=orch, trace_store=store), router


class TestMASWebAPI(unittest.TestCase):
    def test_index_health_samples_ask_and_trace_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, _ = _make_test_app(tmp)
            with TestClient(app) as client:
                r_idx = client.get("/")
                self.assertEqual(r_idx.status_code, 200)
                self.assertEqual(client.get("/favicon.ico").status_code, 204)
                self.assertIn("Tạo câu hỏi Trắc nghiệm Tự do", r_idx.text)
                self.assertIn("Ẩn quá trình suy luận Multi-Agent", r_idx.text)
                self.assertIn("routerModeSelect", r_idx.text)

                r_h = client.get("/api/health")
                self.assertEqual(r_h.status_code, 200)
                self.assertEqual(r_h.json()["profile"], "local_4gb")
                self.assertEqual(r_h.json()["router"]["default_mode"], "local")

                r_s = client.get("/api/samples?limit=8")
                self.assertEqual(r_s.status_code, 200)
                self.assertIn("free_text", r_s.json())
                self.assertIn("vm14k", r_s.json())

                # Custom 5-option MCQ + router_mode override
                r_ask = client.post(
                    "/api/ask",
                    json={
                        "question": "Câu hỏi tự tạo?",
                        "options": ["A1", "B2", "C3", "D4", "E5"],
                        "router_mode": "api",
                    },
                )
                self.assertEqual(r_ask.status_code, 200)
                body = r_ask.json()
                self.assertEqual(body["mode"], "mcq")
                self.assertEqual(body["pred_answer"], "C")
                self.assertEqual(body["route"]["router_mode"], "api")

                r_tr = client.get(f"/api/traces/{body['trace_id']}")
                self.assertEqual(r_tr.status_code, 200)
                self.assertEqual(r_tr.json()["trace_id"], body["trace_id"])

    def test_sse_stream_event_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, _ = _make_test_app(tmp)
            with TestClient(app) as client:
                with client.stream(
                    "POST",
                    "/api/ask/stream",
                    json={"question": "Câu hỏi SSE test"},
                ) as resp:
                    self.assertEqual(resp.status_code, 200)
                    self.assertIn("text/event-stream", resp.headers.get("content-type", ""))
                    raw = "".join(resp.iter_text())

            events = [
                line.split(":", 1)[1].strip()
                for line in raw.splitlines()
                if line.startswith("event:")
            ]
            self.assertEqual(
                events,
                ["routed", "retrieved", "experts_round", "judge_round", "final"],
            )

    def test_semaphore_serializes_concurrent_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, router = _make_test_app(tmp, delay=0.12)
            with TestClient(app) as client:
                results = []

                def _call():
                    r = client.post("/api/ask", json={"question": "Song song?"})
                    results.append(r.status_code)

                t1 = threading.Thread(target=_call)
                t2 = threading.Thread(target=_call)
                t1.start()
                t2.start()
                time.sleep(0.03)
                r_health = client.get("/api/health")
                self.assertEqual(r_health.status_code, 200)
                t1.join()
                t2.join()

                self.assertEqual(results, [200, 200])
                self.assertEqual(router.max_active, 1)

    def test_trace_log_endpoint_and_ui_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app, _ = _make_test_app(tmp)
            with TestClient(app) as client:
                r_index = client.get("/")
                self.assertEqual(r_index.status_code, 200)
                for marker in (
                    "printLogBtn",
                    "viewLogBtn",
                    "copyLogBtn",
                    "downloadLogMdBtn",
                    "downloadLogJsonBtn",
                    "buildTraceLogMarkdown",
                ):
                    self.assertIn(marker, r_index.text)

                r_ask = client.post(
                    "/api/ask",
                    json={"question": "Câu hỏi kiểm tra xuất LOG?"},
                )
                self.assertEqual(r_ask.status_code, 200)
                trace_id = r_ask.json()["trace_id"]

                r_log = client.get(f"/api/traces/{trace_id}/log")
                self.assertEqual(r_log.status_code, 200)
                self.assertIn("text/markdown", r_log.headers.get("content-type", ""))
                body = r_log.text
                for snippet in (
                    "Câu hỏi kiểm tra xuất LOG?",
                    "## 2. Quá trình Router",
                    "MEDIUM",
                    "## 3. Truy xuất & Rerank",
                    "## 4. Quá trình Suy luận & Vòng lặp Judge",
                    "## 5. Kết luận cuối cùng",
                ):
                    self.assertIn(snippet, body)

                r_404 = client.get("/api/traces/does_not_exist/log")
                self.assertEqual(r_404.status_code, 404)


if __name__ == "__main__":
    unittest.main()
