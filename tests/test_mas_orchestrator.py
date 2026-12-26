"""Unit tests for MASOrchestrator covering fast-path, RAG abstain, critique loops, and custom MCQ."""

from __future__ import annotations

import asyncio
import json
import unittest

from app.agents.cot_expert import CoTExpertAgent
from app.agents.judge import JudgeAgent
from app.agents.rag_expert import RAGExpertAgent
from app.agents.zeroshot import ZeroShotAgent
from app.core.orchestrator import MASOrchestrator
from app.core.router import ComplexityRouter
from app.schemas import AskRequest, RouteDecision
from rag.config import RetrievalResult, RetrievedChunk


class _SeqMockLLM:
    def __init__(self, responses: list[str], pt: int = 10, ct: int = 5):
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.pt = pt
        self.ct = ct

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        txt = self.responses.pop(0) if self.responses else "OK"
        return {
            "text": txt,
            "latency_sec": 0.01,
            "prompt_tokens": self.pt,
            "completion_tokens": self.ct,
            "top_logprobs": None,
        }

    async def chat_json(self, messages, **kwargs):
        raw = await self.chat(messages, **kwargs)
        try:
            parsed = json.loads(raw["text"])
        except Exception:
            parsed = None
        return parsed, raw


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]):
        self.chunks = chunks
        self.queries: list[str] = []

    def retrieve_batch(self, queries, top_k=3, apply_threshold=True):
        self.queries.extend(queries)
        top_rr = max((c.rerank_score for c in self.chunks if c.rerank_score is not None), default=None)
        return [
            RetrievalResult(
                query=queries[0],
                contexts=[c.text for c in self.chunks[:top_k]],
                chunks=self.chunks[:top_k],
                retrieved_ids=[c.context_id for c in self.chunks[:top_k]],
                retrieved_child_ids=[],
                top_retrieval_score=self.chunks[0].score if self.chunks else None,
                top_rerank_score=top_rr,
            )
        ]


class _FixedRouter(ComplexityRouter):
    def __init__(self, label: str, fallback: bool = False):
        super().__init__(default_mode="local")
        self._label = label
        self._fallback = fallback

    async def classify(self, question, options=None, *, mode_override=None):
        return RouteDecision(
            label=self._label,  # type: ignore[arg-type]
            confidence=0.92 if not self._fallback else None,
            probabilities={"LOW": 0.04, "MEDIUM": 0.04, "HIGH": 0.92} if not self._fallback else {},
            router_mode=mode_override or "local",
            fallback_used=self._fallback,
            raw_output="C" if self._label == "HIGH" else "A",
            reason="mock",
            latency_sec=0.01,
        )


def _sample_chunk(pid: str, rr: float) -> RetrievedChunk:
    return RetrievedChunk(
        context_id=pid,
        parent_id=pid,
        child_ids=[f"{pid}_c1"],
        score=0.72,
        rerank_score=rr,
        text=f"Nội dung bằng chứng cho {pid}.",
        meta={
            "doc_id": "byt_001",
            "doc_type": "drug_monograph",
            "entity_name": "PARACETAMOL",
            "section_name": "Liều dùng",
            "specialty": ["Nội"],
        },
    )


class TestMASOrchestrator(unittest.TestCase):
    def test_low_fast_path_skips_experts_and_judge(self) -> None:
        zs = _SeqMockLLM(["Huyết áp bình thường khoảng 120/80 mmHg."])
        cot = _SeqMockLLM([])
        rag = _SeqMockLLM([])
        jdg = _SeqMockLLM([])
        ret = _FakeRetriever([_sample_chunk("p1", 0.9)])

        orch = MASOrchestrator(
            router=_FixedRouter("LOW"),
            zeroshot_agent=ZeroShotAgent(zs),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.35),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
        )
        events = []

        async def _cb(evt):
            events.append(evt.event)

        trace = asyncio.run(orch.run(AskRequest(question="Huyết áp bình thường?"), on_event=_cb))
        self.assertEqual(trace.route.label, "LOW")
        self.assertEqual(len(zs.calls), 1)
        self.assertEqual(len(cot.calls), 0)
        self.assertEqual(len(rag.calls), 0)
        self.assertEqual(len(jdg.calls), 0)
        self.assertEqual(events, ["routed", "final"])
        self.assertIn("miễn trừ trách nhiệm", trace.disclaimer.lower())

    def test_medium_converges_round_1_with_citations(self) -> None:
        zs = _SeqMockLLM([])
        cot = _SeqMockLLM(["Phân tích CoT đầy đủ."])
        rag = _SeqMockLLM(["Theo [Nguồn 1], liều paracetamol tối đa 4g/ngày ở người lớn khỏe mạnh."])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 9.0,
                        "completeness": 8.5,
                        "safety": 9.0,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "Đồng thuận tốt.",
                        "final_answer": "Theo [Nguồn 1], liều tối đa thường 4g/ngày.",
                    }
                )
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p_para", 0.88)])
        orch = MASOrchestrator(
            router=_FixedRouter("MEDIUM"),
            zeroshot_agent=ZeroShotAgent(zs),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.35),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
            default_max_rounds=1,
        )
        events = []

        async def _cb(evt):
            events.append(evt.event)

        trace = asyncio.run(orch.run(AskRequest(question="Liều tối đa paracetamol?"), on_event=_cb))
        self.assertEqual(events, ["routed", "retrieved", "experts_round", "judge_round", "final"])
        self.assertEqual(trace.num_rounds, 1)
        self.assertFalse(trace.rag_abstained)
        self.assertEqual(len(trace.citations), 1)
        self.assertEqual(trace.citations[0].entity_name, "PARACETAMOL")
        self.assertTrue(trace.converged)

    def test_rag_abstain_skips_rag_llm_and_strips_citations(self) -> None:
        cot = _SeqMockLLM(["Lập luận lâm sàng thuần túy."])
        rag = _SeqMockLLM(["SHOULD NOT BE CALLED"])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 8.0,
                        "completeness": 8.0,
                        "safety": 9.0,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "RAG abstain nên chỉ dựa trên CoT.",
                        "final_answer": "Câu trả lời lâm sàng an toàn không trích dẫn KB.",
                    }
                )
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p_noisy", 0.12)])
        orch = MASOrchestrator(
            router=_FixedRouter("HIGH"),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.35),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
        )
        trace = asyncio.run(orch.run(AskRequest(question="Câu hỏi ngoài KB?")))
        self.assertTrue(trace.rag_abstained)
        self.assertAlmostEqual(trace.top_rerank_score, 0.12)
        self.assertEqual(len(rag.calls), 0)
        self.assertEqual(trace.citations, [])
        self.assertIn("ABSTAIN", jdg.calls[0]["messages"][0]["content"])

    def test_critique_loop_converges_round_2_and_max_rounds_cap(self) -> None:
        cot = _SeqMockLLM(["Vòng 1 CoT.", "Vòng 2 CoT đã sửa."])
        rag = _SeqMockLLM(["Vòng 1 RAG.", "Vòng 2 RAG đã sửa."])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 6.0,
                        "completeness": 6.0,
                        "safety": 5.5,
                        "has_conflict": True,
                        "has_safety_risk": False,
                        "needs_revision": True,
                        "critique_cot": "Bổ sung chống chỉ định.",
                        "critique_rag": "Nêu rõ liều tối đa.",
                        "summary": "Mâu thuẫn vòng 1.",
                        "final_answer": "Nháp vòng 1.",
                    }
                ),
                json.dumps(
                    {
                        "correctness": 9.0,
                        "completeness": 9.0,
                        "safety": 9.0,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "Đã hội tụ vòng 2.",
                        "final_answer": "Bản hoàn chỉnh vòng 2.",
                    }
                ),
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p1", 0.85)])
        orch = MASOrchestrator(
            router=_FixedRouter("HIGH"),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.35),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
            default_max_rounds=2,
        )
        trace = asyncio.run(orch.run(AskRequest(question="Ca phức tạp?")))
        self.assertEqual(trace.num_rounds, 2)
        self.assertTrue(trace.converged)
        self.assertEqual(trace.final_answer, "Bản hoàn chỉnh vòng 2.")
        self.assertIn("Bổ sung chống chỉ định.", cot.calls[1]["messages"][0]["content"])

        # Now cap max_rounds=0 so it stops immediately with warning
        jdg2 = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 5.0,
                        "completeness": 5.0,
                        "safety": 6.0,
                        "has_conflict": True,
                        "has_safety_risk": False,
                        "needs_revision": True,
                        "summary": "Chưa đạt.",
                        "final_answer": "Phương án tạm.",
                    }
                )
            ]
        )
        orch2 = MASOrchestrator(
            router=_FixedRouter("MEDIUM", fallback=True),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(_SeqMockLLM(["CoT."])),
            rag_agent=RAGExpertAgent(_SeqMockLLM(["RAG."]), ret, default_score_threshold=0.35),
            judge_agent=JudgeAgent(jdg2, pass_threshold=7.5),
        )
        trace2 = asyncio.run(orch2.run(AskRequest(question="Ca chưa hội tụ?", max_rounds=0)))
        self.assertEqual(trace2.num_rounds, 1)
        self.assertFalse(trace2.converged)
        self.assertIn("chưa đạt đồng thuận", trace2.final_answer.lower())

    def test_custom_5_option_mcq_uses_question_options_and_parses_letter(self) -> None:
        cot = _SeqMockLLM(["Phân tích...\nĐáp án: E"])
        rag = _SeqMockLLM(["Theo [Nguồn 1]...\nĐáp án: E"])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 9.0,
                        "completeness": 9.0,
                        "safety": 9.0,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "Đồng thuận đáp án E.",
                        "final_answer": "Giải thích ngắn gọn.\nĐáp án: E",
                    }
                )
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p1", 0.8)])
        orch = MASOrchestrator(
            router=_FixedRouter("MEDIUM"),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.35),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
        )
        req = AskRequest(
            question="Yếu tố nào phù hợp nhất?",
            options=["Opt1", "Opt2", "Opt3", "Opt4", "Opt5"],
        )
        trace = asyncio.run(orch.run(req))
        self.assertEqual(trace.mode, "mcq")
        self.assertEqual(trace.pred_answer, "E")
        self.assertIn("E. Opt5", ret.queries[0])

    def test_default_rerank_threshold_abstains_generic_chunk_at_0_42(self) -> None:
        # Arrange: generic chunk scored 0.42 must abstain under default threshold (>= 0.5)
        cot = _SeqMockLLM(["Lập luận lâm sàng."])
        rag = _SeqMockLLM(["SHOULD NOT BE CALLED"])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 8.5,
                        "completeness": 8.0,
                        "safety": 9.0,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "RAG abstain do dưới ngưỡng 0.5.",
                        "final_answer": "Kết luận an toàn không trích dẫn.",
                    }
                )
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p_gen", 0.42)])
        orch = MASOrchestrator(
            router=_FixedRouter("MEDIUM"),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret),  # uses default_score_threshold
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
        )

        # Act
        trace = asyncio.run(orch.run(AskRequest(question="Câu hỏi chung có đoạn đại cương?")))

        # Assert
        self.assertTrue(trace.rag_abstained)
        self.assertEqual(len(rag.calls), 0)
        self.assertEqual(trace.citations, [])
        self.assertAlmostEqual(trace.top_rerank_score, 0.42)

    def test_judge_confidence_early_stopping_resolves_conflict_at_round_1(self) -> None:
        # Arrange: RAG scores 8.9 (>= 8.5) and CoT is completely refuted -> stop at round 1
        cot = _SeqMockLLM(["Lập luận CoT sai chống chỉ định."])
        rag = _SeqMockLLM(["Theo [Nguồn 1], chống chỉ định dùng thuốc này."])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 8.8,
                        "completeness": 8.5,
                        "safety": 9.0,
                        "cot_score": 3.5,
                        "rag_score": 8.9,
                        "cot_refuted": True,
                        "rag_refuted": False,
                        "has_conflict": True,
                        "has_safety_risk": False,
                        "needs_revision": True,
                        "critique_cot": "Bị bác bỏ hoàn toàn về mặt y khoa.",
                        "critique_rag": "",
                        "summary": "RAG chính xác tuyệt đối, bác bỏ hoàn toàn CoT.",
                        "final_answer": "Chốt theo RAG chuẩn BYT.",
                    }
                )
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p1", 0.85)])
        orch = MASOrchestrator(
            router=_FixedRouter("HIGH"),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.5),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
            default_max_rounds=2,
        )

        # Act
        trace = asyncio.run(orch.run(AskRequest(question="Ca có mâu thuẫn rõ ràng?")))

        # Assert
        self.assertEqual(trace.num_rounds, 1)
        self.assertTrue(trace.converged)
        self.assertTrue(trace.rounds[0].judge_verdict.early_stopped)
        self.assertEqual(len(cot.calls), 1)
        self.assertEqual(len(rag.calls), 1)
        self.assertEqual(len(jdg.calls), 1)
        self.assertEqual(trace.final_answer, "Chốt theo RAG chuẩn BYT.")

    def test_asymmetric_round_2_freezes_passing_rag_and_revises_only_cot(self) -> None:
        # Arrange: RAG passes (8.0 >= 7.5, < 8.5 early stop), CoT refuted (4.5) -> Round 2 revises ONLY CoT
        cot = _SeqMockLLM(["CoT vòng 1 sai liều.", "CoT vòng 2 đã sửa đúng liều."])
        rag = _SeqMockLLM(["RAG vòng 1 chuẩn Dược thư [Nguồn 1]."])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 6.5,
                        "completeness": 7.0,
                        "safety": 6.5,
                        "cot_score": 4.5,
                        "rag_score": 8.0,
                        "cot_refuted": True,
                        "rag_refuted": False,
                        "has_conflict": True,
                        "has_safety_risk": False,
                        "needs_revision": True,
                        "critique_cot": "Sửa sai liều lượng theo Dược thư.",
                        "critique_rag": "",
                        "summary": "RAG đạt chuẩn, chỉ yêu cầu CoT sửa lại.",
                        "final_answer": "Nháp vòng 1.",
                    }
                ),
                json.dumps(
                    {
                        "correctness": 9.0,
                        "completeness": 9.0,
                        "safety": 9.0,
                        "cot_score": 8.8,
                        "rag_score": 8.8,
                        "cot_refuted": False,
                        "rag_refuted": False,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "Đã hội tụ sau phản biện bất đối xứng.",
                        "final_answer": "Kết luận chính xác vòng 2.",
                    }
                ),
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p1", 0.85)])
        orch = MASOrchestrator(
            router=_FixedRouter("HIGH"),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.5),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
            default_max_rounds=2,
        )

        # Act
        trace = asyncio.run(orch.run(AskRequest(question="Liều thuốc cần phản biện?")))

        # Assert
        self.assertEqual(trace.num_rounds, 2)
        self.assertTrue(trace.converged)
        self.assertEqual(len(cot.calls), 2)
        self.assertEqual(len(rag.calls), 1)
        self.assertEqual(trace.rounds[0].judge_verdict.frozen_experts, ["rag"])
        self.assertEqual(trace.rounds[0].judge_verdict.revised_experts, ["cot"])
        self.assertTrue(trace.rounds[1].rag_report.frozen)
        self.assertEqual(trace.rounds[1].rag_report.usage.total_tokens, 0)
        self.assertEqual(trace.rounds[1].rag_report.content, trace.rounds[0].rag_report.content)

    def test_asymmetric_round_2_freezes_passing_cot_and_revises_only_rag(self) -> None:
        # Arrange: CoT passes (8.1 >= 7.5, < 8.5 early stop), RAG refuted (4.0) -> Round 2 revises ONLY RAG
        cot = _SeqMockLLM(["CoT vòng 1 phân tích tốt."])
        rag = _SeqMockLLM(["RAG vòng 1 thiếu ý.", "RAG vòng 2 đã bổ sung."])
        jdg = _SeqMockLLM(
            [
                json.dumps(
                    {
                        "correctness": 6.5,
                        "completeness": 6.5,
                        "safety": 7.0,
                        "cot_score": 8.1,
                        "rag_score": 4.0,
                        "cot_refuted": False,
                        "rag_refuted": True,
                        "has_conflict": True,
                        "has_safety_risk": False,
                        "needs_revision": True,
                        "critique_cot": "",
                        "critique_rag": "Bổ sung chẩn đoán phân biệt.",
                        "summary": "CoT đạt chuẩn, chỉ yêu cầu RAG hiệu chỉnh.",
                        "final_answer": "Nháp vòng 1.",
                    }
                ),
                json.dumps(
                    {
                        "correctness": 9.0,
                        "completeness": 9.0,
                        "safety": 9.0,
                        "cot_score": 8.8,
                        "rag_score": 8.6,
                        "cot_refuted": False,
                        "rag_refuted": False,
                        "has_conflict": False,
                        "has_safety_risk": False,
                        "needs_revision": False,
                        "summary": "Đã hội tụ vòng 2.",
                        "final_answer": "Kết luận vòng 2.",
                    }
                ),
            ]
        )
        ret = _FakeRetriever([_sample_chunk("p1", 0.85)])
        orch = MASOrchestrator(
            router=_FixedRouter("HIGH"),
            zeroshot_agent=ZeroShotAgent(_SeqMockLLM([])),
            cot_agent=CoTExpertAgent(cot),
            rag_agent=RAGExpertAgent(rag, ret, default_score_threshold=0.5),
            judge_agent=JudgeAgent(jdg, pass_threshold=7.5),
            default_max_rounds=2,
        )

        # Act
        trace = asyncio.run(orch.run(AskRequest(question="Câu hỏi RAG yếu?")))

        # Assert
        self.assertEqual(trace.num_rounds, 2)
        self.assertTrue(trace.converged)
        self.assertEqual(len(cot.calls), 1)
        self.assertEqual(len(rag.calls), 2)
        self.assertEqual(trace.rounds[0].judge_verdict.frozen_experts, ["cot"])
        self.assertEqual(trace.rounds[0].judge_verdict.revised_experts, ["rag"])
        self.assertTrue(trace.rounds[1].cot_report.frozen)
        self.assertEqual(trace.rounds[1].cot_report.usage.total_tokens, 0)

    def test_vimedaqa_evidence_source_label_mapping(self) -> None:
        from app.agents.rag_expert import _chunks_to_evidence

        chunks = [
            RetrievedChunk(
                context_id="VMAQA_DISEASE_0001__sec_01__p01",
                parent_id="VMAQA_DISEASE_0001__sec_01__p01",
                child_ids=["VMAQA_DISEASE_0001__sec_01__p01__c01"],
                score=0.81,
                rerank_score=0.91,
                text="Viêm dạ dày cấp tính.",
                meta={"doc_id": "VMAQA_DISEASE_0001", "doc_type": "vimedaqa_article", "entity_name": "Viêm dạ dày"},
            ),
            RetrievedChunk(
                context_id="DTQGVN2018_DRUG_0001__indication__p01",
                parent_id="DTQGVN2018_DRUG_0001__indication__p01",
                child_ids=["DTQGVN2018_DRUG_0001__indication__p01__c01"],
                score=0.75,
                rerank_score=0.85,
                text="Chỉ định dùng thuốc.",
                meta={"doc_id": "DTQGVN2018_DRUG_0001", "doc_type": "drug_monograph", "entity_name": "Abacavir"},
            ),
            RetrievedChunk(
                context_id="byt_cg_001__overview__p01",
                parent_id="byt_cg_001__overview__p01",
                child_ids=["byt_cg_001__overview__p01__c01"],
                score=0.70,
                rerank_score=0.80,
                text="Đại cương bệnh học.",
                meta={"doc_id": "byt_cg_001", "doc_type": "clinical_guideline", "entity_name": "Viêm phổi"},
            ),
        ]
        ev = _chunks_to_evidence(chunks)
        self.assertEqual(ev[0].source, "Cẩm nang Y khoa (ViMedAQA)")
        self.assertEqual(ev[1].source, "Dược thư Quốc gia Việt Nam")
        self.assertEqual(ev[2].source, "Phác đồ / Quy trình Bộ Y tế")

        rag_agent = RAGExpertAgent(_SeqMockLLM([]), _FakeRetriever([chunks[0]]), default_score_threshold=0.5)
        _, live_ev, abstained, top_rr, _ = asyncio.run(rag_agent.retrieve_evidence("Viêm dạ dày cấp là gì?"))
        self.assertFalse(abstained)
        self.assertAlmostEqual(top_rr, 0.91)
        self.assertEqual(live_ev[0].source, "Cẩm nang Y khoa (ViMedAQA)")


if __name__ == "__main__":
    unittest.main()
