"""Unit and integration tests for scripts/run_router_quyet.py and scripts/evaluate_5way.py."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unicodedata
import unittest

import pandas as pd

from scripts import evaluate_5way as ev
from scripts import run_router_quyet as rq


class _MockQuyetManyModel:
    def __init__(self, responses: list[dict] | None = None, fail_many: bool = False):
        self.responses = responses or []
        self.fail_many = fail_many
        self.many_calls: list[list[dict]] = []
        self.predict_calls: list[dict] = []

    def predict_many(self, payload: list[dict]) -> list[dict]:
        self.many_calls.append(payload)
        if self.fail_many:
            raise RuntimeError("simulated predict_many failure")
        return self.responses[: len(payload)]

    def predict(self, state: dict, questions: dict) -> dict:
        self.predict_calls.append({"state": state, "questions": questions})
        if "FAIL_ME" in state.get("question", ""):
            raise RuntimeError("simulated single-item failure")
        return {
            "answers": {
                "complexity": {
                    "choice": "HIGH",
                    "probabilities": {"LOW": 0.1, "MEDIUM": 0.2, "HIGH": 0.7},
                }
            },
            "usage": {"prompt_tokens": 110, "completion_tokens": 1, "total_tokens": 111},
        }


class TestRunRouterQuyet(unittest.TestCase):
    def test_state_nfc_normalization_and_criteria_schema(self) -> None:
        q_nfd = unicodedata.normalize("NFD", "Điều trị tăng huyết áp ở người lớn?")
        opt_nfd = unicodedata.normalize("NFD", "Uống thuốc hàng ngày")
        st_list = rq.build_quyet_state({"question": q_nfd, "options": [opt_nfd, "Nghỉ ngơi"]})
        self.assertEqual(st_list["question"], unicodedata.normalize("NFC", q_nfd))
        self.assertEqual(st_list["options"]["A"], unicodedata.normalize("NFC", opt_nfd))
        self.assertEqual(st_list["options"]["B"], "Nghỉ ngơi")

        st_dict = rq.build_quyet_state({"question": q_nfd, "options": {"a": opt_nfd, "b": "Khác"}})
        self.assertEqual(st_dict["options"]["A"], unicodedata.normalize("NFC", opt_nfd))
        self.assertEqual(st_dict["options"]["B"], "Khác")

        spec = rq.QUYET_QUESTIONS["complexity"]
        self.assertEqual(spec["type"], "choice")
        self.assertEqual(set(spec["criteria"].keys()), {"LOW", "MEDIUM", "HIGH"})
        for desc in spec["criteria"].values():
            self.assertIsInstance(desc, str)
            self.assertTrue(len(desc.strip()) > 10)

    def test_extract_quyet_choice_normalization_and_variants(self) -> None:
        # Dict response with unnormalized probabilities
        resp_dict = {
            "answers": {
                "complexity": {
                    "choice": "medium",
                    "probabilities": {"low": 1.0, "medium": 3.0, "high": 1.0},
                }
            },
            "usage": {"prompt_tokens": 120, "completion_tokens": 0},
        }
        parsed = rq._extract_quyet_choice(resp_dict)
        self.assertEqual(parsed["route_label"], "MEDIUM")
        self.assertAlmostEqual(sum(parsed["probabilities"].values()), 1.0, places=5)
        self.assertAlmostEqual(parsed["probabilities"]["MEDIUM"], 0.6, places=5)
        self.assertAlmostEqual(parsed["confidence"], 0.6, places=5)
        self.assertEqual(parsed["prompt_tokens"], 120)
        self.assertEqual(parsed["completion_tokens"], 0)
        self.assertEqual(parsed["total_tokens"], 120)

        # Attribute-based object response without explicit choice (argmax fallback)
        resp_obj = SimpleNamespace(
            answers={
                "complexity": SimpleNamespace(
                    probs={"LOW": 0.05, "MEDIUM": 0.15, "HIGH": 0.80}
                )
            },
            usage=SimpleNamespace(input_tokens=95, output_tokens=2, total_tokens=97),
        )
        parsed_obj = rq._extract_quyet_choice(resp_obj)
        self.assertEqual(parsed_obj["route_label"], "HIGH")
        self.assertAlmostEqual(parsed_obj["confidence"], 0.8, places=5)
        self.assertEqual(parsed_obj["total_tokens"], 97)

        # All-zero probabilities with valid choice
        parsed_zero = rq._extract_quyet_choice(
            {"answers": {"complexity": {"choice": "LOW", "probabilities": {"LOW": 0, "MEDIUM": 0, "HIGH": 0}}}}
        )
        self.assertEqual(parsed_zero["probabilities"], {"LOW": 1.0, "MEDIUM": 0.0, "HIGH": 0.0})

    def test_run_router_batch_predict_many_resume_and_error_isolation(self) -> None:
        items = [
            {
                "id": "q1",
                "difficulty_level": "Easy",
                "medical_topic": ["Cardiology"],
                "question": "Câu 1",
                "options": ["A1", "B1"],
            },
            {
                "id": "q2",
                "difficulty_level": "Medium",
                "medical_topic": ["Gastroenterology"],
                "question": "Câu 2 FAIL_ME",
                "options": ["A2", "B2"],
            },
            {
                "id": "q3",
                "difficulty_level": "Hard",
                "medical_topic": ["Neurology"],
                "question": "Câu 3",
                "options": ["A3", "B3"],
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "vm14k_router_quyet1.2-small.jsonl"
            # Happy path with predict_many
            model_ok = _MockQuyetManyModel(
                responses=[
                    {
                        "answers": {
                            "complexity": {
                                "choice": "LOW",
                                "probabilities": {"LOW": 0.8, "MEDIUM": 0.1, "HIGH": 0.1},
                            }
                        },
                        "usage": {"prompt_tokens": 80, "completion_tokens": 0, "total_tokens": 80},
                    },
                    {
                        "answers": {
                            "complexity": {
                                "choice": "MEDIUM",
                                "probabilities": {"LOW": 0.2, "MEDIUM": 0.6, "HIGH": 0.2},
                            }
                        },
                        "usage": {"prompt_tokens": 90, "completion_tokens": 0, "total_tokens": 90},
                    },
                ]
            )
            stats = rq.run_router_batch(items[:2], model_ok, out_path, batch_size=2)
            self.assertEqual(stats, {"skipped": 0, "succeeded": 2, "failed": 0, "total": 2})
            recs = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in recs], ["q1", "q2"])
            self.assertEqual(recs[0]["specialty"], ["Cardiology"])
            self.assertAlmostEqual(sum(recs[0]["probabilities"].values()), 1.0, places=5)
            self.assertGreaterEqual(recs[0]["latency_sec"], 0.0)
            self.assertEqual(recs[0]["total_tokens"], 80)

            # Resume: keep q1 valid, inject [ERROR] for q2, run full items with failing predict_many
            out_resume = Path(tmpdir) / "resume.jsonl"
            out_resume.write_text(
                json.dumps(recs[0], ensure_ascii=False) + "\n"
                + json.dumps({"id": "q2", "route_label": "[ERROR] timeout"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            model_fallback = _MockQuyetManyModel(fail_many=True)
            stats2 = rq.run_router_batch(items, model_fallback, out_resume, batch_size=4)
            self.assertEqual(stats2, {"skipped": 1, "succeeded": 1, "failed": 1, "total": 3})
            self.assertEqual(len(model_fallback.predict_calls), 2)  # q2 and q3 only
            err_path = out_resume.with_suffix(".errors.jsonl")
            self.assertTrue(err_path.exists())
            err_recs = [json.loads(ln) for ln in err_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([e["id"] for e in err_recs], ["q2"])
            valid_done = rq._load_done_ids(out_resume)
            self.assertEqual(valid_done, {"q1", "q3"})

    def test_quyet_1_0_med_preset_and_knowledge_prompt(self) -> None:
        # 1) --preset quyet-1.0-med resolves model_id + dedicated complexity+knowledge prompt
        args = rq.parse_args(["--preset", "quyet-1.0-med", "--vm14k_path", "val.jsonl"])
        model_id, prompt_mode, questions = rq.resolve_router_settings(
            model_id=args.model_id,
            preset=args.preset,
            prompt_mode=args.prompt_mode,
        )
        self.assertEqual(model_id, "chinhnc/Quyet-1.0-Medium")
        self.assertEqual(prompt_mode, "quyet1_0_med_knowledge")
        self.assertIs(questions, rq.QUYET_1_0_MED_QUESTIONS)

        spec = questions["complexity"]
        self.assertEqual(spec["type"], "choice")
        self.assertEqual(set(spec["criteria"].keys()), {"LOW", "MEDIUM", "HIGH"})
        joined = (spec["instructions"] + " " + " ".join(spec["criteria"].values())).lower()
        self.assertIn("độ phức tạp", joined)
        self.assertIn("kiến thức", joined)

        # 2) Passing --model_id chinhnc/Quyet-1.0-Medium with default prompt_mode=auto selects it too
        m2, pm2, q2 = rq.resolve_router_settings(model_id="chinhnc/Quyet-1.0-Medium")
        self.assertEqual(m2, "chinhnc/Quyet-1.0-Medium")
        self.assertEqual(pm2, "quyet1_0_med_knowledge")
        self.assertIs(q2, rq.QUYET_1_0_MED_QUESTIONS)

        # 3) Default (Quyet-1.2-Small) keeps complexity prompt; explicit override works
        m3, pm3, q3 = rq.resolve_router_settings()
        self.assertEqual(m3, "chinhnc/Quyet-1.2-Small")
        self.assertEqual(pm3, "complexity")
        self.assertIs(q3, rq.QUYET_QUESTIONS)

        m4, pm4, q4 = rq.resolve_router_settings(
            preset="quyet-1.0-med", prompt_mode="complexity"
        )
        self.assertEqual(m4, "chinhnc/Quyet-1.0-Medium")
        self.assertEqual(pm4, "complexity")
        self.assertIs(q4, rq.QUYET_QUESTIONS)

        # 4) Output filename and batch execution pass QUYET_1_0_MED_QUESTIONS & record prompt_mode
        items = [
            {
                "id": "q1",
                "difficulty_level": "Medium",
                "medical_topic": ["Cardiology"],
                "question": "Liều tải clopidogrel trong nhồi máu cơ tim cấp?",
                "options": ["75 mg", "300-600 mg"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = rq.build_router_output_path(Path(tmpdir), model_id)
            self.assertEqual(out_path.name, "vm14k_router_quyet1.0-medium.jsonl")
            mock_model = _MockQuyetManyModel(fail_many=True)
            stats = rq.run_router_batch(
                items,
                mock_model,
                out_path,
                model_id=model_id,
                prompt_mode=prompt_mode,
                questions=questions,
            )
            self.assertEqual(stats["succeeded"], 1)
            self.assertIs(mock_model.predict_calls[0]["questions"], rq.QUYET_1_0_MED_QUESTIONS)
            rec = json.loads(out_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(rec["model"], "chinhnc/Quyet-1.0-Medium")
            self.assertEqual(rec["prompt_mode"], "quyet1_0_med_knowledge")


class TestEvaluate5Way(unittest.TestCase):
    def _build_fixture_maps(self):
        # 8 questions across Easy, Medium, Challenging, Hard
        specs = [
            # id, diff, kb, route, gold, zs, cot, rag, rr_score, ret_lat
            ("q1", "Easy", True, "LOW", "A", "A", "B", "B", 0.20, 0.5),
            ("q2", "Easy", False, "LOW", "A", "B", "A", "A", 0.90, 0.5),  # under-routing for both P1 & P2
            ("q3", "Medium", True, "MEDIUM", "A", "B", "A", "A", 0.70, 0.4),  # beneficial escalation for both
            ("q4", "Medium", False, "MEDIUM", "A", "A", "B", "B", 0.30, 0.4),  # P1 over-routing; P2 rescued by cutoff@0.5
            ("q5", "Medium", True, "MEDIUM", "A", "A", "A", "B", None, 0.4),  # null rerank score -> P2 fallback
            ("q6", "Challenging", False, "HIGH", "A", "A", None, "B", 0.25, 0.6),  # CoT parse_fail -> P1 fallback; P2 blocked
            ("q7", "Hard", True, "HIGH", "A", "B", "B", "A", 0.80, 0.6),  # P1 wrong, P2 right (complementarity)
            ("q8", "Hard", False, "HIGH", "A", "B", "A", "B", 0.60, 0.6),  # P1 right, P2 wrong (complementarity)
        ]
        router_map, zs_map, cot_map, rag_map, ret_map, man_map = {}, {}, {}, {}, {}, {}
        for qid, diff, kb, route, gold, zs, cot, rag, rr, ret_lat in specs:
            router_map[qid] = {
                "id": qid,
                "difficulty": diff,
                "route_label": route,
                "confidence": 0.75,
                "prompt_tokens": 50,
                "completion_tokens": 0,
                "total_tokens": 50,
                "latency_sec": 0.1,
            }
            zs_map[qid] = {
                "id": qid,
                "difficulty": diff,
                "gold_answer": gold,
                "pred_answer": zs,
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "latency_sec": 0.2,
            }
            cot_map[qid] = {
                "id": qid,
                "difficulty": diff,
                "gold_answer": gold,
                "pred_answer": cot,
                "prompt_tokens": 120,
                "completion_tokens": 200,
                "latency_sec": 1.5,
            }
            rag_map[qid] = {
                "id": qid,
                "difficulty": diff,
                "gold_answer": gold,
                "pred_answer": rag,
                "top_rerank_score": rr,
                "prompt_tokens": 400,
                "completion_tokens": 5,
                "latency_sec": 0.3,
            }
            ret_map[qid] = {"id": qid, "retrieval_latency_sec": ret_lat, "top_rerank_score": rr}
            man_map[qid] = {"is_kb_covered": kb, "primary_domain": "Internal"}
        return router_map, zs_map, cot_map, rag_map, ret_map, man_map

    def test_p1_and_p2_composition_and_cost_accounting(self) -> None:
        r_map, z_map, c_map, g_map, ret_map, man_map = self._build_fixture_maps()
        composed = ev.compose_5way(
            r_map, z_map, c_map, g_map,
            rag_score_threshold=0.5,
            retrieval_map=ret_map,
            manifest_map=man_map,
        )
        by_id = {r["id"]: r for r in composed["rows"]}

        # q1: LOW -> 0shot for both, no CoT/RAG/retrieval cost
        q1 = by_id["q1"]
        self.assertEqual(q1["p1_source"], "zeroshot")
        self.assertEqual(q1["p2_source"], "zeroshot")
        self.assertFalse(q1["p2_retrieval_called"])
        self.assertEqual(q1["total_tokens_router_cot"], 50 + 105)
        self.assertAlmostEqual(q1["latency_router_cot"], 0.1 + 0.2)
        self.assertEqual(q1["total_tokens_router_rag"], 50 + 105)
        self.assertAlmostEqual(q1["latency_router_rag"], 0.1 + 0.2)

        # q3: MEDIUM valid CoT & top_rerank=0.70 >= 0.5 -> cot & rag
        q3 = by_id["q3"]
        self.assertEqual(q3["p1_source"], "cot")
        self.assertEqual(q3["p2_source"], "rag")
        self.assertTrue(q3["p2_retrieval_called"])
        self.assertFalse(q3["p2_fallback"])
        self.assertEqual(q3["total_tokens_router_cot"], 50 + 320)
        self.assertAlmostEqual(q3["latency_router_cot"], 0.1 + 1.5)
        self.assertEqual(q3["total_tokens_router_rag"], 50 + 405)
        self.assertAlmostEqual(q3["latency_router_rag"], 0.1 + 0.4 + 0.3)

        # q6: HIGH with CoT parse_fail & top_rerank=0.25 < 0.5 -> both fall back to 0shot
        q6 = by_id["q6"]
        self.assertFalse(q6["correct_cot"])
        self.assertTrue(q6["parse_fail_cot"])
        self.assertEqual(q6["p1_source"], "zeroshot_fallback")
        self.assertTrue(q6["p1_fallback"])
        self.assertTrue(q6["correct_router_cot"])
        self.assertEqual(q6["total_tokens_router_cot"], 50 + 320 + 105)
        self.assertAlmostEqual(q6["latency_router_cot"], 0.1 + 1.5 + 0.2)
        self.assertEqual(q6["p2_source"], "zeroshot_fallback")
        self.assertTrue(q6["p2_fallback"])
        self.assertEqual(q6["total_tokens_router_rag"], 50 + 105)
        self.assertAlmostEqual(q6["latency_router_rag"], 0.1 + 0.6 + 0.2)

        # q5: MEDIUM with top_rerank=None -> P2 fallback with retrieval latency charged
        q5 = by_id["q5"]
        self.assertEqual(q5["p2_source"], "zeroshot_fallback")
        self.assertTrue(q5["p2_retrieval_called"])
        self.assertTrue(q5["p2_fallback"])
        self.assertAlmostEqual(q5["latency_router_rag"], 0.1 + 0.4 + 0.2)

    def test_p2_rag_parse_fail_falls_back_to_zeroshot_and_metrics(self) -> None:
        r_map, z_map, c_map, g_map, ret_map, man_map = self._build_fixture_maps()
        # Force q3 (MEDIUM, top_rerank=0.70 >= 0.5) to be a RAG parse_fail (None)
        g_map["q3"] = {**g_map["q3"], "pred_answer": None, "correct": None}
        # Force q7 (MEDIUM, top_rerank=0.80 >= 0.5) to be an empty-string RAG parse_fail
        g_map["q7"] = {**g_map["q7"], "pred_answer": "", "correct": None}

        composed = ev.compose_5way(
            r_map, z_map, c_map, g_map, rag_score_threshold=0.5, retrieval_map=ret_map, manifest_map=man_map
        )
        rows = composed["rows"]
        by_id = {r["id"]: r for r in rows}
        p2_by_id = {r["id"]: r for r in composed["router_rag_records"]}

        for qid in ("q3", "q7"):
            row = by_id[qid]
            rec = p2_by_id[qid]
            self.assertTrue(row["parse_fail_rag"])
            self.assertFalse(row["parse_fail_router_rag"])
            self.assertEqual(row["pred_router_rag"], z_map[qid]["pred_answer"])
            self.assertEqual(rec["selected_source"], "zeroshot_fallback")
            self.assertTrue(rec["fallback_triggered"])
            self.assertEqual(rec["fallback_reason"], "rag_parse_fail")
            self.assertTrue(row["p2_retrieval_called"])
            self.assertEqual(
                row["total_tokens_router_rag"],
                r_map[qid]["total_tokens"]
                + g_map[qid]["prompt_tokens"]
                + g_map[qid]["completion_tokens"]
                + z_map[qid]["prompt_tokens"]
                + z_map[qid]["completion_tokens"],
            )
            self.assertAlmostEqual(
                row["latency_router_rag"],
                r_map[qid]["latency_sec"]
                + ret_map[qid]["retrieval_latency_sec"]
                + g_map[qid]["latency_sec"]
                + z_map[qid]["latency_sec"],
            )

        # Cutoff metrics exclude rag_parse_fail from n_blocked_by_cutoff (still counted in n_passed_cutoff)
        _, cutoff_df = ev.compute_kb_coverage_reports(rows)
        all_cut = cutoff_df[cutoff_df["kb_group"] == "all"].iloc[0]
        self.assertEqual(all_cut["n_routed_med_high"], 6)
        self.assertEqual(all_cut["n_blocked_by_cutoff"], 3)  # q4, q5, q6 only
        self.assertEqual(all_cut["n_passed_cutoff"], 3)      # q3, q7, q8

        # Router diagnostics fallback_count includes both below_rag_threshold (3) and rag_parse_fail (2)
        _, diag_df = ev.compute_router_diagnostics(rows)
        p2_diag = diag_df[diag_df["pipeline"] == "router_rag"].iloc[0]
        self.assertEqual(p2_diag["fallback_count"], 5)

    def test_changing_rag_score_threshold_on_cpu_recomputes_p2(self) -> None:
        r_map, z_map, c_map, g_map, ret_map, man_map = self._build_fixture_maps()
        low_t = ev.compose_5way(r_map, z_map, c_map, g_map, rag_score_threshold=0.2, retrieval_map=ret_map, manifest_map=man_map)
        high_t = ev.compose_5way(r_map, z_map, c_map, g_map, rag_score_threshold=0.75, retrieval_map=ret_map, manifest_map=man_map)

        # With T=0.2, q4 (0.30) and q6 (0.25) use RAG; with T=0.75 both fall back to 0shot
        low_fb = sum(1 for r in low_t["rows"] if r["p2_fallback"])
        high_fb = sum(1 for r in high_t["rows"] if r["p2_fallback"])
        self.assertEqual(low_fb, 1)   # only q5 (None)
        self.assertEqual(high_fb, 5)  # q3, q4, q5, q6, q8

        # Base systems and P1 stay identical
        for r1, r2 in zip(low_t["rows"], high_t["rows"]):
            for s in ("zeroshot", "cot", "rag", "router_cot"):
                self.assertEqual(r1[f"correct_{s}"], r2[f"correct_{s}"])
                self.assertEqual(r1[f"total_tokens_{s}"], r2[f"total_tokens_{s}"])

    def test_router_escalate_threshold_shared_calibration_and_validation(self) -> None:
        # Build minimal 2-question maps covering both promotion (LOW->MEDIUM) and demotion (MEDIUM->LOW)
        r_map = {
            "q1": {
                "id": "q1",
                "difficulty": "Easy",
                "route_label": "LOW",
                "confidence": 0.50,
                "probabilities": {"LOW": 0.50, "MEDIUM": 0.40, "HIGH": 0.10},
                "prompt_tokens": 50,
                "completion_tokens": 0,
                "total_tokens": 50,
                "latency_sec": 0.1,
            },
            "q2": {
                "id": "q2",
                "difficulty": "Medium",
                "route_label": "MEDIUM",
                "confidence": 0.40,
                "probabilities": {"LOW": 0.40, "MEDIUM": 0.35, "HIGH": 0.25},
                "prompt_tokens": 50,
                "completion_tokens": 0,
                "total_tokens": 50,
                "latency_sec": 0.1,
            },
        }
        z_map = {
            "q1": {"id": "q1", "difficulty": "Easy", "gold_answer": "A", "pred_answer": "B", "prompt_tokens": 100, "completion_tokens": 5, "latency_sec": 0.2},
            "q2": {"id": "q2", "difficulty": "Medium", "gold_answer": "A", "pred_answer": "A", "prompt_tokens": 100, "completion_tokens": 5, "latency_sec": 0.2},
        }
        c_map = {
            "q1": {"id": "q1", "difficulty": "Easy", "gold_answer": "A", "pred_answer": "A", "prompt_tokens": 120, "completion_tokens": 80, "latency_sec": 1.0},
            "q2": {"id": "q2", "difficulty": "Medium", "gold_answer": "A", "pred_answer": "B", "prompt_tokens": 120, "completion_tokens": 80, "latency_sec": 1.0},
        }
        g_map = {
            "q1": {"id": "q1", "difficulty": "Easy", "gold_answer": "A", "pred_answer": "A", "top_rerank_score": 0.80, "prompt_tokens": 200, "completion_tokens": 5, "latency_sec": 0.3},
            "q2": {"id": "q2", "difficulty": "Medium", "gold_answer": "A", "pred_answer": "B", "top_rerank_score": 0.80, "prompt_tokens": 200, "completion_tokens": 5, "latency_sec": 0.3},
        }
        ret_map = {
            "q1": {"id": "q1", "retrieval_latency_sec": 0.4},
            "q2": {"id": "q2", "retrieval_latency_sec": 0.4},
        }

        # 1) Threshold 0.35 promotes q1 (1-P(LOW)=0.50 >= 0.35) in BOTH P1 and P2
        comp_035 = ev.compose_5way(
            r_map, z_map, c_map, g_map,
            rag_score_threshold=0.60,
            router_escalate_threshold=0.35,
            retrieval_map=ret_map,
        )
        by_id_035 = {r["id"]: r for r in comp_035["rows"]}
        self.assertEqual(by_id_035["q1"]["raw_route_label"], "LOW")
        self.assertEqual(by_id_035["q1"]["route_label"], "MEDIUM")
        self.assertAlmostEqual(by_id_035["q1"]["route_escalate_prob"], 0.50, places=6)
        self.assertEqual(by_id_035["q1"]["p1_source"], "cot")
        self.assertEqual(by_id_035["q1"]["p2_source"], "rag")
        self.assertTrue(by_id_035["q1"]["p2_retrieval_called"])
        self.assertEqual(by_id_035["q2"]["route_label"], "MEDIUM")

        # 2) Threshold 0.70 demotes both q1 (0.50) and q2 (0.60) to LOW in BOTH P1 and P2
        comp_070 = ev.compose_5way(
            r_map, z_map, c_map, g_map,
            rag_score_threshold=0.60,
            router_escalate_threshold=0.70,
            retrieval_map=ret_map,
        )
        by_id_070 = {r["id"]: r for r in comp_070["rows"]}
        self.assertEqual(by_id_070["q2"]["raw_route_label"], "MEDIUM")
        self.assertEqual(by_id_070["q2"]["route_label"], "LOW")
        self.assertEqual(by_id_070["q2"]["p1_source"], "zeroshot")
        self.assertEqual(by_id_070["q2"]["p2_source"], "zeroshot")
        self.assertFalse(by_id_070["q2"]["p2_retrieval_called"])

        # 3) Diagnostics match calibrated counts
        _, diag_070 = ev.compute_router_diagnostics(comp_070["rows"])
        self.assertEqual(int(diag_070.iloc[0]["n_low"]), 2)
        self.assertEqual(int(diag_070.iloc[0]["n_med_high"]), 0)

        # 4) Markdown report reflects shared router threshold
        rows_035 = comp_035["rows"]
        pval_mat, stats_df = ev.compute_statistical_tests(rows_035, n_resamples=20, seed=42)
        kb_df, cutoff_df = ev.compute_kb_coverage_reports(rows_035)
        dist_df, diag_035 = ev.compute_router_diagnostics(rows_035)
        md = ev.render_markdown_report(
            n_common=len(rows_035),
            rag_score_threshold=0.60,
            accuracy_df=ev.compute_accuracy_table(rows_035),
            m2_matrices=ev.compute_all_m2_matrices(rows_035),
            pval_mat=pval_mat,
            stats_df=stats_df,
            kb_cov_df=kb_df,
            p2_cutoff_df=cutoff_df,
            router_dist_df=dist_df,
            router_diag_df=diag_035,
            pareto_df=ev.compute_cost_pareto(rows_035),
            oracle_df=ev.compute_oracle_and_complementarity(rows_035),
            router_escalate_threshold=0.35,
        )
        self.assertIn("1 - P(LOW) >= 0.35", md)

        # 5) Validation errors for out-of-range thresholds and missing probabilities
        for bad_thr in (-0.1, 1.2):
            with self.assertRaises(ValueError):
                ev.compose_5way(
                    r_map, z_map, c_map, g_map,
                    rag_score_threshold=0.60,
                    router_escalate_threshold=bad_thr,
                )
        r_missing_probs = {"q1": {k: v for k, v in r_map["q1"].items() if k != "probabilities"}, "q2": r_map["q2"]}
        with self.assertRaises(ValueError):
            ev.compose_5way(
                r_missing_probs, z_map, c_map, g_map,
                rag_score_threshold=0.60,
                router_escalate_threshold=0.35,
            )

        # 6) CLI flag parses cleanly
        parsed = ev.parse_args([
            "--router_jsonl", "r.jsonl",
            "--zeroshot_jsonl", "z.jsonl",
            "--cot_jsonl", "c.jsonl",
            "--rag_jsonl", "g.jsonl",
            "--router_escalate_threshold", "0.35",
        ])
        self.assertAlmostEqual(parsed.router_escalate_threshold, 0.35)

    def test_m2_matrices_invariants_and_tier_summation(self) -> None:
        r_map, z_map, c_map, g_map, ret_map, man_map = self._build_fixture_maps()
        composed = ev.compose_5way(r_map, z_map, c_map, g_map, rag_score_threshold=0.5, retrieval_map=ret_map, manifest_map=man_map)
        mats = ev.compute_all_m2_matrices(composed["rows"])
        self.assertEqual(set(mats.keys()), {"Easy", "Medium", "Challenging_Hard", "Overall"})
        for name, mat in mats.items():
            self.assertEqual(mat.shape, (5, 5))
            for s in ev.SYSTEMS:
                self.assertEqual(int(mat.loc[s, s]), 0)
        tier_sum = mats["Easy"] + mats["Medium"] + mats["Challenging_Hard"]
        pd.testing.assert_frame_equal(tier_sum, mats["Overall"])

    def test_exact_mcnemar_pvalue_accuracy_and_large_n(self) -> None:
        self.assertEqual(ev.exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertAlmostEqual(ev.exact_mcnemar_pvalue(5, 0), 0.0625, places=10)
        self.assertAlmostEqual(ev.exact_mcnemar_pvalue(10, 0), 2.0 / 1024.0, places=10)
        self.assertAlmostEqual(ev.exact_mcnemar_pvalue(5, 5), 1.0, places=10)
        self.assertAlmostEqual(ev.exact_mcnemar_pvalue(8, 2), 112.0 / 1024.0, places=10)
        p_large = ev.exact_mcnemar_pvalue(600, 500)
        self.assertGreater(p_large, 0.0)
        self.assertLess(p_large, 0.01)

    def test_kb_coverage_cutoff_router_diagnostics_pareto_and_oracle(self) -> None:
        r_map, z_map, c_map, g_map, ret_map, man_map = self._build_fixture_maps()
        composed = ev.compose_5way(r_map, z_map, c_map, g_map, rag_score_threshold=0.5, retrieval_map=ret_map, manifest_map=man_map)
        rows = composed["rows"]

        kb_df, cutoff_df = ev.compute_kb_coverage_reports(rows)
        self.assertEqual(set(kb_df["kb_group"]), {"all", "kb_covered", "non_kb_covered"})
        all_cut = cutoff_df[cutoff_df["kb_group"] == "all"].iloc[0]
        self.assertEqual(all_cut["n_routed_med_high"], 6)
        self.assertEqual(all_cut["n_blocked_by_cutoff"], 3)  # q4, q5, q6
        self.assertEqual(all_cut["n_rescued_by_cutoff"], 3)  # all 3 had zs right and rag wrong
        self.assertEqual(all_cut["n_hurt_by_cutoff"], 0)
        self.assertAlmostEqual(all_cut["cutoff_net_gain_on_blocked"], 1.0)

        dist_df, diag_df = ev.compute_router_diagnostics(rows)
        self.assertFalse(dist_df.empty)
        p1_diag = diag_df[diag_df["pipeline"] == "router_cot"].iloc[0]
        p2_diag = diag_df[diag_df["pipeline"] == "router_rag"].iloc[0]
        self.assertEqual(p1_diag["under_routing_count"], 1)  # q2
        self.assertEqual(p2_diag["under_routing_count"], 1)  # q2
        self.assertEqual(p1_diag["over_routing_degradation_count"], 1)  # q4
        self.assertEqual(p2_diag["over_routing_degradation_count"], 0)
        self.assertEqual(p1_diag["beneficial_escalation_count"], 2)  # q3, q8
        self.assertEqual(p2_diag["beneficial_escalation_count"], 2)  # q3, q7

        pareto_df = ev.compute_cost_pareto(rows)
        self.assertEqual(len(pareto_df), 5)
        self.assertIn("is_pareto_optimal_tokens", pareto_df.columns)
        self.assertTrue(bool(pareto_df["is_pareto_optimal_tokens"].any()))

        oracle_df = ev.compute_oracle_and_complementarity(rows)
        ov = oracle_df[oracle_df["tier"] == "Overall"].iloc[0]
        self.assertEqual(ov["p1_only_correct"], 1)  # q8
        self.assertEqual(ov["p2_only_correct"], 2)  # q4 (rescued by cutoff), q7
        self.assertAlmostEqual(ov["oracle_p1_p2"], 7.0 / 8.0, places=4)
        self.assertGreater(ov["judge_headroom_over_best_pipeline"], 0.0)

    def test_input_audit_prints_and_writes_top_of_report(self) -> None:
        from contextlib import redirect_stdout
        import io

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            router_p = tmp / "router.jsonl"
            zs_p = tmp / "zeroshot.jsonl"
            cot_p = tmp / "cot.jsonl"
            rag_p = tmp / "rag.jsonl"

            router_rows = [
                {"id": qid, "difficulty": "Easy", "route_label": "LOW", "confidence": 0.9, "prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10, "latency_sec": 0.05}
                for qid in ("q1", "q2", "q3", "q4")
            ]
            zs_rows = [
                {"id": "q1", "difficulty": "Easy", "gold_answer": "A", "pred_answer": "A", "prompt_tokens": 20, "completion_tokens": 2, "latency_sec": 0.1},
                {"id": "q2", "difficulty": "Easy", "gold_answer": "B", "pred_answer": "B", "prompt_tokens": 20, "completion_tokens": 2, "latency_sec": 0.1},
                {"id": "q3", "difficulty": "Easy", "gold_answer": "C", "pred_answer": "C", "prompt_tokens": 20, "completion_tokens": 2, "latency_sec": 0.1},
                {"id": "q4", "difficulty": "Easy", "gold_answer": "D", "pred_answer": None, "raw_output": "[ERROR] timeout"},
            ]
            cot_rows = [
                {"id": "q1", "difficulty": "Easy", "gold_answer": "A", "pred_answer": "A", "prompt_tokens": 30, "completion_tokens": 20, "latency_sec": 0.3},
                {"id": "q2", "difficulty": "Easy", "gold_answer": "B", "pred_answer": "B", "prompt_tokens": 30, "completion_tokens": 20, "latency_sec": 0.3},
                {"id": "q4", "difficulty": "Easy", "gold_answer": "D", "pred_answer": "D", "prompt_tokens": 30, "completion_tokens": 20, "latency_sec": 0.3},
            ]
            rag_rows = [
                {"id": qid, "difficulty": "Easy", "gold_answer": g, "pred_answer": g, "top_rerank_score": 0.8, "prompt_tokens": 50, "completion_tokens": 2, "latency_sec": 0.2}
                for qid, g in (("q1", "A"), ("q2", "B"), ("q3", "C"), ("q4", "D"))
            ]

            for p, rows in ((router_p, router_rows), (zs_p, zs_rows), (cot_p, cot_rows), (rag_p, rag_rows)):
                p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            # Unresolved sidecar error for cot (q3 missing from cot.jsonl)
            cot_p.with_suffix(".errors.jsonl").write_text(
                json.dumps({"id": "q3", "error": "OOM"}) + "\n", encoding="utf-8"
            )
            # Recovered sidecar error for rag (q1 is valid in rag.jsonl)
            rag_p.with_suffix(".errors.jsonl").write_text(
                json.dumps({"id": "q1", "error": "transient timeout"}) + "\n", encoding="utf-8"
            )

            out_dir = tmp / "eval_out"
            buf = io.StringIO()
            with redirect_stdout(buf):
                res = ev.run_5way_evaluation(
                    router_jsonl=router_p,
                    zeroshot_jsonl=zs_p,
                    cot_jsonl=cot_p,
                    rag_jsonl=rag_p,
                    rag_score_threshold=0.5,
                    output_dir=out_dir,
                    bootstrap_samples=50,
                )

            self.assertEqual(res["n_common"], 2)
            self.assertEqual(res["n_union"], 4)
            audit = res["input_audit_df"].set_index("role")
            self.assertEqual(audit.loc["router", ["n_valid", "n_errors", "n_missing_ids"]].tolist(), [4, 0, 0])
            self.assertEqual(audit.loc["zeroshot", ["n_valid", "n_errors", "n_missing_ids"]].tolist(), [3, 1, 1])
            self.assertEqual(audit.loc["cot", ["n_valid", "n_errors", "n_missing_ids"]].tolist(), [3, 1, 1])
            self.assertEqual(audit.loc["rag", ["n_valid", "n_errors", "n_missing_ids"]].tolist(), [4, 0, 0])

            stdout_text = buf.getvalue()
            self.assertIn("[INPUT AUDIT]", stdout_text)
            for fname in ("router.jsonl", "zeroshot.jsonl", "cot.jsonl", "rag.jsonl"):
                self.assertIn(fname, stdout_text)

            report_md = (out_dir / "report_5way.md").read_text(encoding="utf-8")
            idx_sec0 = report_md.index("## 0. Kiểm tra dữ liệu đầu vào theo từng tệp")
            idx_sec1 = report_md.index("## 1. Bảng Độ chính xác tuyệt đối")
            self.assertLess(idx_sec0, idx_sec1)
            self.assertIn("Tổng số id hợp (Union)", report_md[:idx_sec1])
            for fname in ("router.jsonl", "zeroshot.jsonl", "cot.jsonl", "rag.jsonl"):
                self.assertIn(fname, report_md[:idx_sec1])


class TestEndToEnd5WayPipeline(unittest.TestCase):
    EXPECTED_FILES = (
        "composed_router_cot.jsonl",
        "composed_router_rag.jsonl",
        "accuracy_5way.csv",
        "m2_matrix_easy.csv",
        "m2_matrix_medium.csv",
        "m2_matrix_challenging_hard.csv",
        "m2_matrix_overall.csv",
        "mcnemar_pvalues_overall.csv",
        "statistical_tests_5way.csv",
        "kb_coverage_5way.csv",
        "p2_cutoff_analysis.csv",
        "router_distribution_by_difficulty.csv",
        "router_diagnostics.csv",
        "cost_pareto_5way.csv",
        "oracle_and_complementarity.csv",
        "report_5way.md",
    )

    def test_end_to_end_router_plus_3_base_to_5way_reports(self) -> None:
        from rag.config import RAGConfig, RetrievalResult, RetrievedChunk
        import run_pilot

        items = [
            {
                "id": "e1",
                "difficulty_level": "Easy",
                "medical_topic": ["Internal Medicine"],
                "question": "Câu dễ 1?",
                "options": ["A1", "B1", "C1", "D1"],
                "answer": "A",
            },
            {
                "id": "m1",
                "difficulty_level": "Medium",
                "medical_topic": ["Gastroenterology"],
                "question": "Câu vừa 1?",
                "options": ["A2", "B2", "C2", "D2"],
                "answer": "B",
            },
            {
                "id": "c1",
                "difficulty_level": "Challenging",
                "medical_topic": ["Cardiology"],
                "question": "Câu khó vừa 1?",
                "options": ["A3", "B3", "C3", "D3"],
                "answer": "C",
            },
            {
                "id": "h1",
                "difficulty_level": "Hard",
                "medical_topic": ["Neurology"],
                "question": "Câu khó 1?",
                "options": ["A4", "B4", "C4", "D4"],
                "answer": "D",
            },
        ]

        class _MapLLM:
            def __init__(self, text_by_snippet: dict[str, str], prompt_tokens: int, completion_tokens: int, lat: float):
                self.cfg = SimpleNamespace(batch_size=2)
                self.text_by_snippet = text_by_snippet
                self.prompt_tokens = prompt_tokens
                self.completion_tokens = completion_tokens
                self.lat = lat

            def _pick(self, prompt: str) -> dict:
                txt = "Đáp án: A"
                for snip, resp in self.text_by_snippet.items():
                    if snip in prompt:
                        txt = resp
                        break
                return {
                    "text": txt,
                    "latency_sec": self.lat,
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                }

            def generate(self, prompt: str) -> dict:
                return self._pick(prompt)

            def generate_batch(self, prompts: list[str]) -> list[dict]:
                return [self._pick(p) for p in prompts]

        class _ToyRet:
            def __init__(self, scores: dict[str, float]):
                self.scores = scores

            def retrieve_batch(self, queries, top_k=3):
                out = []
                for q in queries:
                    sc = 0.5
                    for snip, val in self.scores.items():
                        if snip in q:
                            sc = val
                            break
                    ch = RetrievedChunk(
                        context_id="p1",
                        parent_id="p1",
                        child_ids=["p1__c01"],
                        score=0.5,
                        text="Tài liệu tham khảo mẫu",
                        rerank_score=sc,
                    )
                    out.append(
                        RetrievalResult(
                            query=q,
                            contexts=[ch.text],
                            chunks=[ch],
                            retrieved_ids=["p1"],
                            retrieved_child_ids=["p1__c01"],
                            top_retrieval_score=0.5,
                            top_rerank_score=sc,
                        )
                    )
                return out

            def unload(self):
                pass

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res_dir = tmp / "results"
            kb_dir = tmp / "kb"
            res_dir.mkdir()
            kb_dir.mkdir()
            (kb_dir / "kb_parents.jsonl").write_text(
                json.dumps({"parent_id": "p1", "text_for_llm": "Tài liệu tham khảo mẫu"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            manifest_path = tmp / "split_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "items": {
                            "e1": {"is_kb_covered": True, "primary_domain": "Internal"},
                            "m1": {"is_kb_covered": True, "primary_domain": "GI"},
                            "c1": {"is_kb_covered": False, "primary_domain": "Cardio"},
                            "h1": {"is_kb_covered": False, "primary_domain": "Neuro"},
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # 1) Router output via run_router_quyet
            router_path = rq.build_router_output_path(res_dir, rq.DEFAULT_MODEL_ID)
            mock_quyet = _MockQuyetManyModel(
                responses=[
                    {"answers": {"complexity": {"choice": "LOW", "probabilities": {"LOW": 0.9, "MEDIUM": 0.05, "HIGH": 0.05}}}, "usage": {"prompt_tokens": 40, "completion_tokens": 0}},
                    {"answers": {"complexity": {"choice": "MEDIUM", "probabilities": {"LOW": 0.1, "MEDIUM": 0.7, "HIGH": 0.2}}}, "usage": {"prompt_tokens": 45, "completion_tokens": 0}},
                    {"answers": {"complexity": {"choice": "HIGH", "probabilities": {"LOW": 0.05, "MEDIUM": 0.25, "HIGH": 0.7}}}, "usage": {"prompt_tokens": 50, "completion_tokens": 0}},
                    {"answers": {"complexity": {"choice": "HIGH", "probabilities": {"LOW": 0.05, "MEDIUM": 0.15, "HIGH": 0.8}}}, "usage": {"prompt_tokens": 55, "completion_tokens": 0}},
                ]
            )
            rq.run_router_batch(items, mock_quyet, router_path, batch_size=4)

            # 2) Base zeroshot, cot (with parse_fail on c1), and uncut hybrid_rag
            zs_path = res_dir / "vm14k_zeroshot_qwen3.5-9b.jsonl"
            cot_path = res_dir / "vm14k_cot_qwen3.5-9b.jsonl"
            rag_path = res_dir / "vm14k_hybrid_rag-nocut_qwen3.5-9b.jsonl"
            ret_cache = rag_path.with_suffix(".retrieval.jsonl")

            run_pilot.run_vm14k(
                items,
                "qwen3.5-9b",
                _MapLLM({"Câu dễ 1?": "Đáp án: A", "Câu vừa 1?": "Đáp án: A", "Câu khó vừa 1?": "Đáp án: C", "Câu khó 1?": "Đáp án: A"}, 100, 4, 0.2),
                "zeroshot",
                zs_path,
            )
            run_pilot.run_vm14k(
                items,
                "qwen3.5-9b",
                _MapLLM({"Câu dễ 1?": "Đáp án: A", "Câu vừa 1?": "Đáp án: B", "Câu khó vừa 1?": "không rõ kết luận", "Câu khó 1?": "Đáp án: D"}, 120, 200, 1.5),
                "cot",
                cot_path,
            )
            rag_cfg = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
            )
            run_pilot.prepare_retrieval_cache(
                items,
                ret_cache,
                rag_cfg,
                retriever=_ToyRet({"Câu dễ 1?": 0.15, "Câu vừa 1?": 0.75, "Câu khó vừa 1?": 0.40, "Câu khó 1?": 0.85}),
            )
            run_pilot.run_vm14k_hybrid(
                items,
                "qwen3.5-9b",
                _MapLLM({"Câu dễ 1?": "Đáp án: B", "Câu vừa 1?": "Đáp án: B", "Câu khó vừa 1?": "Đáp án: A", "Câu khó 1?": "Đáp án: D"}, 400, 5, 0.3),
                rag_path,
                ret_cache,
                rag_cfg,
                run_tag="nocut",
            )

            # 3) Run evaluate_5way CLI with T=0.5
            out_a = tmp / "eval_t05"
            rc = ev.main(
                [
                    "--router_jsonl", str(router_path),
                    "--zeroshot_jsonl", str(zs_path),
                    "--cot_jsonl", str(cot_path),
                    "--rag_jsonl", str(rag_path),
                    "--retrieval_cache", str(ret_cache),
                    "--manifest_json", str(manifest_path),
                    "--rag_score_threshold", "0.5",
                    "--output_dir", str(out_a),
                    "--bootstrap_samples", "200",
                    "--seed", "42",
                ]
            )
            self.assertEqual(rc, 0)
            for fname in self.EXPECTED_FILES:
                fpath = out_a / fname
                self.assertTrue(fpath.exists(), f"Missing output file: {fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty output file: {fname}")

            # 4) Re-run with T=0.8 (CPU only) -> m1 (0.75) flips from rag to fallback zeroshot
            out_b = tmp / "eval_t08"
            rc2 = ev.main(
                [
                    "--router_jsonl", str(router_path),
                    "--zeroshot_jsonl", str(zs_path),
                    "--cot_jsonl", str(cot_path),
                    "--rag_jsonl", str(rag_path),
                    "--retrieval_cache", str(ret_cache),
                    "--manifest_json", str(manifest_path),
                    "--rag_score_threshold", "0.8",
                    "--output_dir", str(out_b),
                    "--bootstrap_samples", "200",
                    "--seed", "42",
                ]
            )
            self.assertEqual(rc2, 0)
            p2_a = [json.loads(ln) for ln in (out_a / "composed_router_rag.jsonl").read_text(encoding="utf-8").splitlines()]
            p2_b = [json.loads(ln) for ln in (out_b / "composed_router_rag.jsonl").read_text(encoding="utf-8").splitlines()]
            m1_a = next(r for r in p2_a if r["id"] == "m1")
            m1_b = next(r for r in p2_b if r["id"] == "m1")
            self.assertEqual(m1_a["selected_source"], "rag")
            self.assertTrue(m1_a["correct"])
            self.assertEqual(m1_b["selected_source"], "zeroshot_fallback")
            self.assertFalse(m1_b["correct"])

            # Verify c1 CoT parse_fail was rescued by P1 fallback
            p1_a = [json.loads(ln) for ln in (out_a / "composed_router_cot.jsonl").read_text(encoding="utf-8").splitlines()]
            c1_p1 = next(r for r in p1_a if r["id"] == "c1")
            self.assertEqual(c1_p1["selected_source"], "zeroshot_fallback")
            self.assertEqual(c1_p1["fallback_reason"], "cot_parse_fail")
            self.assertTrue(c1_p1["correct"])


if __name__ == "__main__":
    unittest.main()
