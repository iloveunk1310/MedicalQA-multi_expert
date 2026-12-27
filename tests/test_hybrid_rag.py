"""Unit tests for Hybrid RAG (config, BM25, RRF, reranker, cutoff, run_pilot, evaluate)."""

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unicodedata
import unittest

import numpy as np
import pandas as pd
import torch

from evaluate import evaluate_mcq, evaluate_router_oracle, run_cutoff_sweep
from model_wrappers import LLMClient, ModelConfig, load_model_configs
from prompts import MCQ_RAG_REASONING, MCQ_RAG_ZEROSHOT, format_mcq_prompt
from parse_utils import parse_mcq_answer
from rag.bm25 import BM25Index, bm25_tokenize_doc, bm25_tokenize_query
from rag.build_bm25 import build_bm25_index
from rag.build_index import build_dense_index
from rag.config import RAGConfig, RetrievalResult, RetrievedChunk
from rag.fusion import weighted_rrf
from rag.reranker import CrossEncoderReranker
from rag.retriever import HybridRetriever, apply_score_threshold
import run_pilot


class TestRAGConfig(unittest.TestCase):
    def test_defaults_preserve_naive_rag(self) -> None:
        cfg = RAGConfig()
        self.assertEqual(cfg.kb_dir, "data/kb")
        self.assertEqual(cfg.index_dir, "data/kb/index")
        self.assertEqual(cfg.bm25_dir, str(Path("data/kb/index") / "bm25"))
        self.assertEqual(cfg.retrieval_mode, "dense")
        self.assertEqual(cfg.search_k, 30)
        self.assertEqual(cfg.top_k, 3)
        self.assertEqual(cfg.query_mode, "question")
        self.assertEqual(cfg.context_unit, "parent")
        self.assertFalse(cfg.rerank)
        self.assertIsNone(cfg.score_threshold)
        self.assertEqual(cfg.bm25_k1, 1.2)
        self.assertEqual(cfg.bm25_b, 0.75)
        self.assertEqual(cfg.rrf_k, 60)
        self.assertEqual(cfg.w_dense, 1.0)
        self.assertEqual(cfg.w_bm25, 1.0)
        self.assertEqual(cfg.reranker_model, "BAAI/bge-reranker-v2-m3")
        self.assertEqual(cfg.rerank_pool, 20)
        self.assertEqual(cfg.rerank_max_length, 512)

    def test_invalid_configs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            RAGConfig(retrieval_mode="sparse")
        with self.assertRaises(ValueError):
            RAGConfig(bm25_k1=-0.1)
        with self.assertRaises(ValueError):
            RAGConfig(bm25_b=1.5)
        with self.assertRaises(ValueError):
            RAGConfig(rrf_k=0)
        with self.assertRaises(ValueError):
            RAGConfig(w_dense=-1.0)
        with self.assertRaises(ValueError):
            RAGConfig(w_bm25=-0.5)
        with self.assertRaises(ValueError):
            RAGConfig(retrieval_mode="hybrid", w_dense=0.0, w_bm25=0.0)
        with self.assertRaises(ValueError):
            RAGConfig(rerank_pool=0)
        with self.assertRaises(ValueError):
            RAGConfig(rerank_max_length=0)
        with self.assertRaises(ValueError):
            RAGConfig(rerank=False, score_threshold=0.3)
        with self.assertRaises(ValueError):
            RAGConfig(rerank=True, score_threshold=1.2)
        with self.assertRaises(ValueError):
            RAGConfig(rerank=True, score_threshold=-0.1)


class TestBM25(unittest.TestCase):
    def test_tokenize_and_exact_hand_computed_scores(self) -> None:
        nfd_doc = unicodedata.normalize("NFD", "Liều tối_đa : Paracetamol 500mg , không dùng quá liều .")
        toks = bm25_tokenize_doc(nfd_doc)
        self.assertIn("tối_đa", toks)
        self.assertIn("paracetamol", toks)
        self.assertIn("500mg", toks)
        self.assertNotIn(":", toks)
        self.assertNotIn(",", toks)
        self.assertNotIn(".", toks)

        docs = [
            bm25_tokenize_doc("Liều tối_đa paracetamol người_lớn là 4g ."),
            bm25_tokenize_doc("Paracetamol hạ sốt giảm đau ."),
            bm25_tokenize_doc("Điều_trị tăng huyết_áp bằng amlodipin ."),
            bm25_tokenize_doc("Kháng_sinh amoxicillin trị nhiễm_khuẩn ."),
        ]
        k1, b = 1.2, 0.75
        bm25 = BM25Index.build(docs, k1=k1, b=b, child_ids=["c0", "c1", "c2", "c3"])

        # Query matching compound word "tối_đa" and "paracetamol"
        q_toks = bm25_tokenize_query("Liều paracetamol tối đa cho người lớn")
        self.assertIn("paracetamol", q_toks)
        self.assertIn("tối_đa", q_toks)

        hits = bm25.search(["paracetamol", "tối_đa"], k=4)
        self.assertEqual([idx for idx, _ in hits], [0, 1])

        # Hand-compute BM25 score for doc 0 and doc 1
        N = 4
        avgdl = sum(len(d) for d in docs) / N
        idf_para = math.log(1.0 + (N - 2 + 0.5) / (2 + 0.5))
        idf_max = math.log(1.0 + (N - 1 + 0.5) / (1 + 0.5))
        dl0 = len(docs[0])
        dl1 = len(docs[1])
        expected_doc0 = (
            idf_para * (1.0 * (k1 + 1.0)) / (1.0 + k1 * (1.0 - b + b * dl0 / avgdl))
            + idf_max * (1.0 * (k1 + 1.0)) / (1.0 + k1 * (1.0 - b + b * dl0 / avgdl))
        )
        expected_doc1 = idf_para * (1.0 * (k1 + 1.0)) / (1.0 + k1 * (1.0 - b + b * dl1 / avgdl))
        self.assertAlmostEqual(hits[0][1], expected_doc0, places=5)
        self.assertAlmostEqual(hits[1][1], expected_doc1, places=5)

        # OOV query returns empty list without error
        self.assertEqual(bm25.search(["thuốc_lạ_không_tồn_tại"], k=4), [])

        # Save -> Load produces identical results
        with tempfile.TemporaryDirectory() as tmpdir:
            bm25.save(tmpdir)
            loaded = BM25Index.load(tmpdir)
            self.assertEqual(loaded.child_ids, ["c0", "c1", "c2", "c3"])
            hits_loaded = loaded.search(["paracetamol", "tối_đa"], k=4)
            self.assertEqual([idx for idx, _ in hits_loaded], [idx for idx, _ in hits])
            for (_, s1), (_, s2) in zip(hits, hits_loaded):
                self.assertAlmostEqual(s1, s2, places=6)

    def test_build_bm25_temp_kb_alignment_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            kb_dir = tmp / "kb"
            idx_dir = tmp / "index"
            kb_dir.mkdir()
            idx_dir.mkdir()

            children = [
                {"child_id": f"c{i}", "parent_id": f"p{i}", "text_for_dense_seg": f"bệnh số {i} điều_trị"}
                for i in range(5)
            ]
            (kb_dir / "kb_children.jsonl").write_text(
                "\n".join(json.dumps(c, ensure_ascii=False) for c in children) + "\n",
                encoding="utf-8",
            )
            # Reversed dense child_ids order to confirm BM25 follows dense order
            dense_order = ["c4", "c3", "c2", "c1", "c0"]
            (idx_dir / "child_ids.json").write_text(json.dumps(dense_order), encoding="utf-8")

            manifest = build_bm25_index(kb_dir=str(kb_dir), index_dir=str(idx_dir))
            self.assertEqual(manifest["n_children"], 5)
            bm25_dir = idx_dir / "bm25"
            self.assertTrue((bm25_dir / "vocab.json").exists())
            self.assertTrue((bm25_dir / "postings.npz").exists())
            self.assertTrue((bm25_dir / "doc_len.npy").exists())
            self.assertTrue((bm25_dir / "bm25_manifest.json").exists())

            loaded = BM25Index.load(bm25_dir)
            self.assertEqual(loaded.child_ids, dense_order)

            # Mismatched dense child_ids raises ValueError
            (idx_dir / "child_ids.json").write_text(json.dumps(["c0", "c1"]), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_bm25_index(kb_dir=str(kb_dir), index_dir=str(idx_dir))


class TestWeightedRRF(unittest.TestCase):
    def test_weighted_rrf_scenarios(self) -> None:
        # Spec scenario: k_rrf=60, w_dense=1, w_bm25=1, X rank 1 dense & rank 3 BM25, Y rank 1 BM25
        dense_list = [("X", 0.9), ("Z", 0.8)]
        bm25_list = [("Y", 12.0), ("Z", 8.0), ("X", 5.0)]
        fused = weighted_rrf(
            {"dense": dense_list, "bm25": bm25_list},
            weights={"dense": 1.0, "bm25": 1.0},
            k_rrf=60,
        )
        score_map = dict(fused)
        self.assertAlmostEqual(score_map["X"], 1.0 / 61 + 1.0 / 63)
        self.assertAlmostEqual(score_map["Y"], 1.0 / 61)
        self.assertAlmostEqual(score_map["Z"], 1.0 / 62 + 1.0 / 62)
        self.assertEqual([cid for cid, _ in fused], ["X", "Z", "Y"])
        self.assertLess(fused.index(("X", score_map["X"])), fused.index(("Y", score_map["Y"])))

        # Spec scenario: w_bm25=0 -> exact dense order
        dense_only = weighted_rrf(
            {"dense": dense_list, "bm25": bm25_list},
            weights={"dense": 1.0, "bm25": 0.0},
            k_rrf=60,
        )
        self.assertEqual([cid for cid, _ in dense_only], ["X", "Z"])

        # Deterministic tie-breaking by child_id
        tied = weighted_rrf(
            {"dense": [("b_id", 0.9)], "bm25": [("a_id", 10.0)]},
            weights={"dense": 1.0, "bm25": 1.0},
            k_rrf=60,
        )
        self.assertEqual([cid for cid, _ in tied], ["a_id", "b_id"])

        # Empty input
        self.assertEqual(weighted_rrf({"dense": [], "bm25": []}, weights={"dense": 1.0, "bm25": 1.0}), [])


class _ToyEncoder:
    def __init__(self, vecs: dict[str, list[float]]) -> None:
        self.vecs = vecs
        self.unloaded = False

    def encode_segmented_texts(self, seg_texts, batch_size=64, show_progress=False):
        arr = np.array([self.vecs[t] for t in seg_texts], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-9, None)

    def encode_queries(self, queries, batch_size=64):
        return self.encode_segmented_texts(queries, batch_size=batch_size)

    def unload(self):
        self.unloaded = True


class _ToyPoolRecordingReranker:
    def __init__(self) -> None:
        self.seen_pool_sizes: list[int] = []
        self.unloaded = False

    def rerank(self, query, chunks, top_k):
        self.seen_pool_sizes.append(len(chunks))
        out = []
        for idx, c in enumerate(chunks):
            c.rerank_score = 0.9 - 0.1 * idx
            out.append(c)
        return out[:top_k]

    def unload(self):
        self.unloaded = True


class TestHybridRetriever(unittest.TestCase):
    def _setup_toy_kb(self, tmp: Path):
        kb_dir = tmp / "kb"
        idx_dir = tmp / "idx"
        kb_dir.mkdir()
        parents = [
            {"parent_id": "p1", "text_for_llm": "Parent 1: Paracetamol hạ sốt"},
            {"parent_id": "p2", "text_for_llm": "Parent 2: Amlodipin tăng huyết áp"},
            {"parent_id": "p3", "text_for_llm": "Parent 3: Amoxicillin kháng sinh"},
            {"parent_id": "p4", "text_for_llm": "Parent 4: Metformin đái tháo đường"},
        ]
        children = [
            {"child_id": "p1__c01", "parent_id": "p1", "text_for_dense": "C1", "text_for_dense_seg": "paracetamol hạ_sốt"},
            {"child_id": "p1__c02", "parent_id": "p1", "text_for_dense": "C2", "text_for_dense_seg": "paracetamol liều_dùng"},
            {"child_id": "p2__c01", "parent_id": "p2", "text_for_dense": "C3", "text_for_dense_seg": "amlodipin tăng huyết_áp"},
            {"child_id": "p3__c01", "parent_id": "p3", "text_for_dense": "C4", "text_for_dense_seg": "amoxicillin kháng_sinh"},
            {"child_id": "p4__c01", "parent_id": "p4", "text_for_dense": "C5", "text_for_dense_seg": "metformin đái_tháo_đường"},
        ]
        (kb_dir / "kb_parents.jsonl").write_text(
            "\n".join(json.dumps(p, ensure_ascii=False) for p in parents) + "\n", encoding="utf-8"
        )
        (kb_dir / "kb_children.jsonl").write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in children) + "\n", encoding="utf-8"
        )
        enc = _ToyEncoder(
            {
                "paracetamol hạ_sốt": [1.0, 0.0, 0.0],
                "paracetamol liều_dùng": [0.9, 0.1, 0.0],
                "amlodipin tăng huyết_áp": [0.0, 1.0, 0.0],
                "amoxicillin kháng_sinh": [0.0, 0.0, 1.0],
                "metformin đái_tháo_đường": [0.5, 0.5, 0.0],
                "paracetamol": [1.0, 0.0, 0.0],
                "huyết áp": [0.0, 1.0, 0.0],
            }
        )
        build_dense_index(kb_dir=str(kb_dir), index_dir=str(idx_dir), encoder=enc)
        build_bm25_index(kb_dir=str(kb_dir), index_dir=str(idx_dir))
        return kb_dir, idx_dir, enc

    def test_three_modes_dedup_order_and_rerank_pool(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            kb_dir, idx_dir, enc = self._setup_toy_kb(Path(tmpdir))
            queries = ["paracetamol", "huyết áp"]

            for mode in ("dense", "bm25", "hybrid"):
                cfg = RAGConfig(
                    kb_dir=str(kb_dir),
                    index_dir=str(idx_dir),
                    retrieval_mode=mode,
                    top_k=2,
                    search_k=5,
                    rerank=False,
                )
                ret = HybridRetriever(cfg, encoder=enc)
                res_list = ret.retrieve_batch(queries, top_k=2)
                self.assertEqual(len(res_list), 2)
                self.assertEqual([r.query for r in res_list], queries)
                for r in res_list:
                    self.assertLessEqual(len(r.retrieved_ids), 2)
                    self.assertEqual(len(r.retrieved_ids), len(set(r.retrieved_ids)))
                    self.assertTrue(all(ch.rerank_score is None for ch in r.chunks))
                    self.assertIsNone(r.top_rerank_score)
                self.assertEqual(res_list[0].retrieved_ids[0], "p1")
                self.assertEqual(res_list[1].retrieved_ids[0], "p2")

            # Verify rerank_pool caps candidate pool passed to reranker
            mock_rr = _ToyPoolRecordingReranker()
            cfg_pool = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(idx_dir),
                retrieval_mode="hybrid",
                top_k=2,
                search_k=5,
                rerank=True,
                rerank_pool=2,
            )
            ret_pool = HybridRetriever(cfg_pool, encoder=enc, reranker=mock_rr)
            res_pool = ret_pool.retrieve_batch(["paracetamol"], top_k=2)
            self.assertEqual(mock_rr.seen_pool_sizes, [2])
            self.assertIsNotNone(res_pool[0].top_rerank_score)
            ret_pool.unload()
            self.assertTrue(mock_rr.unloaded)
            self.assertTrue(enc.unloaded)

    def test_manifest_mismatch_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            kb_dir, idx_dir, enc = self._setup_toy_kb(Path(tmpdir))
            with (kb_dir / "kb_children.jsonl").open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "child_id": "extra__c01",
                            "parent_id": "p1",
                            "text_for_dense": "X",
                            "text_for_dense_seg": "x",
                        }
                    )
                    + "\n"
                )
            for mode in ("dense", "bm25", "hybrid"):
                cfg = RAGConfig(
                    kb_dir=str(kb_dir),
                    index_dir=str(idx_dir),
                    retrieval_mode=mode,
                    rerank=False,
                )
                with self.assertRaises(ValueError):
                    HybridRetriever(cfg, encoder=enc)


class _MockRerankTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(
        self,
        queries: list[str],
        passages: list[str],
        padding: bool = True,
        truncation: str | bool = "only_second",
        max_length: int = 512,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        self.calls.append(
            {
                "queries": list(queries),
                "passages": list(passages),
                "truncation": truncation,
                "max_length": max_length,
            }
        )
        # Encode passage index / presence of keyword "Amlodipin" in input_ids
        ids = [[1 if "Amlodipin" in p else 0] for p in passages]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}


class _MockRerankModel:
    def to(self, device: str):
        return self

    def eval(self):
        return self

    def __call__(self, input_ids: torch.Tensor):
        # Passage with "Amlodipin" (id=1) gets logit +2.0 (sigmoid ~0.8808), others get -1.0 (sigmoid ~0.2689)
        logits = torch.where(
            input_ids[:, 0] == 1,
            torch.tensor(2.0, dtype=torch.float32),
            torch.tensor(-1.0, dtype=torch.float32),
        ).unsqueeze(-1)
        return SimpleNamespace(logits=logits)


class TestReranker(unittest.TestCase):
    def test_reranker_reorders_and_sets_top_rerank_score(self) -> None:
        tok = _MockRerankTokenizer()
        model = _MockRerankModel()
        reranker = CrossEncoderReranker(
            device="cpu", max_length=512, batch_size=2, model=model, tokenizer=tok
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            kb_dir, idx_dir, enc = TestHybridRetriever()._setup_toy_kb(Path(tmpdir))
            # Query dense favors p1 ("paracetamol"), while reranker favors p2 ("Amlodipin")
            cfg = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(idx_dir),
                retrieval_mode="hybrid",
                top_k=2,
                search_k=5,
                rerank=True,
                rerank_pool=4,
            )
            ret = HybridRetriever(cfg, encoder=enc, reranker=reranker)
            res = ret.retrieve("paracetamol", top_k=2)

            self.assertEqual(tok.calls[0]["truncation"], "only_second")
            self.assertEqual(tok.calls[0]["max_length"], 512)
            # p2 promoted ahead of p1
            self.assertEqual(res.retrieved_ids[0], "p2")
            expected_top = 1.0 / (1.0 + math.exp(-2.0))
            expected_low = 1.0 / (1.0 + math.exp(1.0))
            self.assertAlmostEqual(res.top_rerank_score, expected_top, places=5)
            self.assertAlmostEqual(res.chunks[0].rerank_score, expected_top, places=5)
            self.assertAlmostEqual(res.chunks[1].rerank_score, expected_low, places=5)

            # Rerank disabled -> rerank_score and top_rerank_score are None
            cfg_no_rr = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(idx_dir),
                retrieval_mode="hybrid",
                top_k=2,
                search_k=5,
                rerank=False,
            )
            ret_no_rr = HybridRetriever(cfg_no_rr, encoder=enc)
            res_no_rr = ret_no_rr.retrieve("paracetamol", top_k=2)
            self.assertEqual(res_no_rr.retrieved_ids[0], "p1")
            self.assertIsNone(res_no_rr.top_rerank_score)
            self.assertTrue(all(ch.rerank_score is None for ch in res_no_rr.chunks))


class TestScoreThreshold(unittest.TestCase):
    def _make_sample_result(self) -> RetrievalResult:
        chunks = [
            RetrievedChunk(context_id="p1", parent_id="p1", child_ids=["p1__c1"], score=0.9, text="T1", rerank_score=0.8),
            RetrievedChunk(context_id="p2", parent_id="p2", child_ids=["p2__c1"], score=0.8, text="T2", rerank_score=0.4),
            RetrievedChunk(context_id="p3", parent_id="p3", child_ids=["p3__c1"], score=0.7, text="T3", rerank_score=0.1),
        ]
        return RetrievalResult(
            query="q",
            contexts=["T1", "T2", "T3"],
            chunks=chunks,
            retrieved_ids=["p1", "p2", "p3"],
            retrieved_child_ids=["p1__c1", "p2__c1", "p3__c1"],
            top_retrieval_score=0.9,
            top_rerank_score=0.8,
        )

    def test_partial_all_below_and_none_threshold(self) -> None:
        base = self._make_sample_result()

        # Partial keep: 0.8, 0.4, 0.1 with t=0.3 -> keeps 0.8 and 0.4
        kept = apply_score_threshold(base, 0.3)
        self.assertEqual(kept.retrieved_ids, ["p1", "p2"])
        self.assertEqual(kept.retrieved_child_ids, ["p1__c1", "p2__c1"])
        self.assertEqual(kept.contexts, ["T1", "T2"])
        self.assertAlmostEqual(kept.top_rerank_score, 0.8)

        # All below threshold -> empty contexts/ids, top_rerank_score preserved
        empty = apply_score_threshold(base, 0.95)
        self.assertEqual(empty.chunks, [])
        self.assertEqual(empty.contexts, [])
        self.assertEqual(empty.retrieved_ids, [])
        self.assertEqual(empty.retrieved_child_ids, [])
        self.assertAlmostEqual(empty.top_rerank_score, 0.8)

        # Threshold None -> unchanged
        same = apply_score_threshold(base, None)
        self.assertEqual(same.retrieved_ids, ["p1", "p2", "p3"])

    def test_hybrid_retriever_applies_threshold_when_configured(self) -> None:
        tok = _MockRerankTokenizer()
        model = _MockRerankModel()
        reranker = CrossEncoderReranker(device="cpu", model=model, tokenizer=tok)

        with tempfile.TemporaryDirectory() as tmpdir:
            kb_dir, idx_dir, enc = TestHybridRetriever()._setup_toy_kb(Path(tmpdir))
            # Only p2 ("Amlodipin") has score ~0.8808 >= 0.5; others ~0.2689 < 0.5
            cfg = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(idx_dir),
                retrieval_mode="hybrid",
                top_k=2,
                search_k=5,
                rerank=True,
                rerank_pool=4,
                score_threshold=0.5,
            )
            ret = HybridRetriever(cfg, encoder=enc, reranker=reranker)
            res = ret.retrieve("paracetamol", top_k=2)
            self.assertEqual(res.retrieved_ids, ["p2"])
            self.assertGreater(res.top_rerank_score, 0.8)

            # Higher threshold filters all out while preserving top_rerank_score
            cfg_high = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(idx_dir),
                retrieval_mode="hybrid",
                top_k=2,
                search_k=5,
                rerank=True,
                rerank_pool=4,
                score_threshold=0.95,
            )
            ret_high = HybridRetriever(cfg_high, encoder=enc, reranker=reranker)
            res_high = ret_high.retrieve("paracetamol", top_k=2)
            self.assertEqual(res_high.retrieved_ids, [])
            self.assertEqual(res_high.contexts, [])
            self.assertGreater(res_high.top_rerank_score, 0.8)


class TestRunPilotHybridCLI(unittest.TestCase):
    def test_parse_args_defaults_output_path_and_validation(self) -> None:
        # Legacy --strategy rag preserves old defaults & filename
        args_rag = run_pilot.parse_args(["--dataset", "vm14k", "--strategy", "rag", "--model_name", "m1"])
        self.assertEqual(args_rag.rag_query_mode, "question")
        self.assertEqual(args_rag.search_k, 30)
        cfg_rag = run_pilot.build_rag_config_from_args(args_rag)
        self.assertEqual(cfg_rag.retrieval_mode, "dense")
        self.assertFalse(cfg_rag.rerank)
        self.assertEqual(cfg_rag.search_k, 30)
        self.assertEqual(cfg_rag.query_mode, "question")
        self.assertEqual(
            run_pilot.build_output_path(Path("results"), "vm14k", "rag", "m1", run_tag="ignored"),
            Path("results") / "vm14k_rag_m1.jsonl",
        )

        # hybrid_rag defaults to question_options, search_k=50, retrieval_mode=hybrid, rerank=True
        args_hyb = run_pilot.parse_args(
            ["--dataset", "vm14k", "--strategy", "hybrid_rag", "--run_tag", "hybrid_rr"]
        )
        self.assertEqual(args_hyb.rag_query_mode, "question_options")
        self.assertEqual(args_hyb.search_k, 50)
        self.assertEqual(args_hyb.retrieval_mode, "hybrid")
        self.assertTrue(args_hyb.rerank)
        cfg_hyb = run_pilot.build_rag_config_from_args(args_hyb)
        self.assertEqual(cfg_hyb.retrieval_mode, "hybrid")
        self.assertTrue(cfg_hyb.rerank)
        self.assertEqual(cfg_hyb.search_k, 50)
        self.assertEqual(cfg_hyb.query_mode, "question_options")
        self.assertEqual(
            run_pilot.build_output_path(Path("results"), "vm14k", "hybrid_rag", "m1", run_tag="hybrid_rr"),
            Path("results") / "vm14k_hybrid_rag-hybrid_rr_m1.jsonl",
        )
        self.assertEqual(
            run_pilot.build_output_path(Path("results"), "vm14k", "hybrid_rag", "m1"),
            Path("results") / "vm14k_hybrid_rag_m1.jsonl",
        )

        # hybrid_rag with vimedaqa -> ValueError
        args_vim = run_pilot.parse_args(["--dataset", "vimedaqa", "--strategy", "hybrid_rag"])
        with self.assertRaises(ValueError):
            run_pilot.build_rag_config_from_args(args_vim)

        # --no-rerank + --rag_score_threshold -> ValueError
        args_bad = run_pilot.parse_args(
            [
                "--dataset",
                "vm14k",
                "--strategy",
                "hybrid_rag",
                "--no-rerank",
                "--rag_score_threshold",
                "0.3",
            ]
        )
        with self.assertRaises(ValueError):
            run_pilot.build_rag_config_from_args(args_bad)

    def test_model_config_cli_overrides(self) -> None:
        base = [
            ModelConfig(
                name="m1",
                backend="local_hf",
                model_id="org/m1",
                max_tokens=1024,
                quantization=None,
                batch_size=8,
            )
        ]

        # No overrides -> preserved
        args_none = run_pilot.parse_args(["--dataset", "vm14k", "--strategy", "zeroshot"])
        out_none = run_pilot.apply_model_config_overrides(base, args_none)
        self.assertEqual(out_none[0].batch_size, 8)
        self.assertIsNone(out_none[0].quantization)
        self.assertEqual(out_none[0].max_tokens, 1024)

        # Override batch_size, quantization, max_tokens
        args_set = run_pilot.parse_args(
            [
                "--dataset",
                "vm14k",
                "--strategy",
                "hybrid_rag",
                "--batch_size",
                "2",
                "--quantization",
                "4bit",
                "--max_tokens",
                "32",
            ]
        )
        out_set = run_pilot.apply_model_config_overrides(base, args_set)
        self.assertEqual(out_set[0].batch_size, 2)
        self.assertEqual(out_set[0].quantization, "4bit")
        self.assertEqual(out_set[0].max_tokens, 32)

        # --quantization none clears existing quantization to None
        args_clear = run_pilot.parse_args(
            ["--dataset", "vm14k", "--strategy", "zeroshot", "--quantization", "none"]
        )
        out_clear = run_pilot.apply_model_config_overrides(out_set, args_clear)
        self.assertIsNone(out_clear[0].quantization)

        # Invalid non-positive values raise ValueError
        for bad_flag in (["--batch_size", "0"], ["--max_tokens", "-5"]):
            args_err = run_pilot.parse_args(["--dataset", "vm14k", "--strategy", "zeroshot", *bad_flag])
            with self.assertRaises(ValueError):
                run_pilot.apply_model_config_overrides(base, args_err)

        # --no-enable_thinking / --enable_thinking overrides
        args_no_think = run_pilot.parse_args(
            ["--dataset", "vm14k", "--strategy", "zeroshot", "--no-enable_thinking"]
        )
        out_no_think = run_pilot.apply_model_config_overrides(base, args_no_think)
        self.assertIs(out_no_think[0].enable_thinking, False)

        args_think = run_pilot.parse_args(
            ["--dataset", "vm14k", "--strategy", "zeroshot", "--enable_thinking"]
        )
        out_think = run_pilot.apply_model_config_overrides(out_no_think, args_think)
        self.assertIs(out_think[0].enable_thinking, True)

    def test_models_yaml_and_local_hf_enable_thinking_forwarding(self) -> None:
        cfgs = {c.name: c for c in load_model_configs("configs/models.yaml")}
        self.assertIn("qwen3.5-9b", cfgs)
        self.assertIs(cfgs["qwen3.5-9b"].enable_thinking, False)
        self.assertIsNone(cfgs["qwen2.5-7b-instruct"].enable_thinking)

        class _FakeBatch(dict):
            def to(self, device):
                return self

        class _FakeTemplateTokenizer:
            def __init__(self) -> None:
                self.pad_token_id = 0
                self.calls: list[dict] = []

            def apply_chat_template(self, messages, **kwargs):
                self.calls.append(dict(kwargs))
                return "chat_prompt"

            def __call__(self, texts, return_tensors="pt", padding=True, truncation=True):
                return _FakeBatch(
                    input_ids=torch.tensor([[1, 2]], dtype=torch.long),
                    attention_mask=torch.tensor([[1, 1]], dtype=torch.long),
                )

            def decode(self, ids, skip_special_tokens=True):
                return "Đáp án: A"

        class _FakeGenModel:
            device = "cpu"

            def generate(self, **kwargs):
                return torch.tensor([[1, 2, 3]], dtype=torch.long)

        # enable_thinking=False -> forwarded to apply_chat_template
        client_false = LLMClient.__new__(LLMClient)
        client_false.cfg = ModelConfig(
            name="q35", backend="local_hf", model_id="Qwen/Qwen3.5-9B", enable_thinking=False
        )
        client_false.tokenizer = _FakeTemplateTokenizer()
        client_false.model = _FakeGenModel()
        client_false._call_local_hf_batch(["hello"])
        self.assertIs(client_false.tokenizer.calls[0].get("enable_thinking"), False)

        # enable_thinking=None -> kwarg omitted
        client_none = LLMClient.__new__(LLMClient)
        client_none.cfg = ModelConfig(
            name="q25", backend="local_hf", model_id="Qwen/Qwen2.5-7B-Instruct", enable_thinking=None
        )
        client_none.tokenizer = _FakeTemplateTokenizer()
        client_none.model = _FakeGenModel()
        client_none._call_local_hf_batch(["hello"])
        self.assertNotIn("enable_thinking", client_none.tokenizer.calls[0])


class _FakePhase1Retriever:
    def __init__(self, scores_by_q_prefix: dict[str, list[tuple[str, float, float]]]) -> None:
        self.scores = scores_by_q_prefix
        self.batches_called: list[list[str]] = []
        self.unloaded = False

    def retrieve_batch(self, queries, top_k=3):
        self.batches_called.append(list(queries))
        out = []
        for q in queries:
            prefix = q.split("\n")[0]
            spec = self.scores[prefix]
            chunks = [
                RetrievedChunk(
                    context_id=pid,
                    parent_id=pid,
                    child_ids=[f"{pid}__c01"],
                    score=r_sc,
                    text=f"Text {pid}",
                    rerank_score=rr_sc,
                )
                for pid, r_sc, rr_sc in spec[:top_k]
            ]
            out.append(
                RetrievalResult(
                    query=q,
                    contexts=[c.text for c in chunks],
                    chunks=chunks,
                    retrieved_ids=[c.context_id for c in chunks],
                    retrieved_child_ids=[f"{c.context_id}__c01" for c in chunks],
                    top_retrieval_score=chunks[0].score if chunks else None,
                    top_rerank_score=chunks[0].rerank_score if chunks else None,
                )
            )
        return out

    def unload(self):
        self.unloaded = True


class _FakeHybridLLMClient:
    def __init__(self, batch_size: int = 2) -> None:
        self.cfg = SimpleNamespace(batch_size=batch_size)
        self.prompts_seen: list[str] = []

    def generate_batch(self, prompts: list[str]) -> list[dict]:
        self.prompts_seen.extend(prompts)
        return [
            {"text": "Đáp án: A", "latency_sec": 0.05, "prompt_tokens": 30, "completion_tokens": 4}
            for _ in prompts
        ]

    def generate(self, prompt: str) -> dict:
        self.prompts_seen.append(prompt)
        return {"text": "Đáp án: A", "latency_sec": 0.05, "prompt_tokens": 30, "completion_tokens": 4}


class TestRunPilotHybridPhases(unittest.TestCase):
    def _sample_items(self) -> list[dict]:
        return [
            {
                "id": "q1",
                "question": "Câu hỏi 1",
                "options": ["A1", "B1", "C1", "D1"],
                "answer": "A",
                "difficulty_level": "Easy",
                "specialty": "Nội",
            },
            {
                "id": "q2",
                "question": "Câu hỏi 2",
                "options": ["A2", "B2", "C2", "D2"],
                "answer": "B",
                "difficulty_level": "Hard",
                "specialty": "Ngoại",
            },
        ]

    def test_phase1_cache_write_resume_unload_and_config_mismatch(self) -> None:
        items = self._sample_items()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_path = tmp / "vm14k_hybrid_rag_m1.retrieval.jsonl"
            cfg = RAGConfig(
                kb_dir=str(tmp / "kb"),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
            )
            fake_ret = _FakePhase1Retriever(
                {
                    "Câu hỏi 1": [("p1", 0.03, 0.8), ("p2", 0.02, 0.3)],
                    "Câu hỏi 2": [("p2", 0.025, 0.2)],
                }
            )
            cached = run_pilot.prepare_retrieval_cache(items[:1], cache_path, cfg, retriever=fake_ret)
            self.assertTrue(fake_ret.unloaded)
            self.assertEqual(len(cached), 1)
            self.assertEqual(len(fake_ret.batches_called), 1)

            # Resume for full items list -> only q2 is retrieved
            fake_ret2 = _FakePhase1Retriever(
                {
                    "Câu hỏi 1": [("p1", 0.03, 0.8)],
                    "Câu hỏi 2": [("p2", 0.025, 0.2)],
                }
            )
            cached2 = run_pilot.prepare_retrieval_cache(items, cache_path, cfg, retriever=fake_ret2)
            self.assertTrue(fake_ret2.unloaded)
            self.assertEqual(set(cached2.keys()), {"q1", "q2"})
            self.assertEqual(len(fake_ret2.batches_called), 1)
            self.assertTrue(fake_ret2.batches_called[0][0].startswith("Câu hỏi 2"))

            # Different retrieval_mode on same cache raises ValueError
            cfg_bm25 = RAGConfig(
                kb_dir=str(tmp / "kb"),
                index_dir=str(tmp / "idx"),
                retrieval_mode="bm25",
                rerank=True,
                search_k=50,
                query_mode="question_options",
            )
            with self.assertRaises(ValueError):
                run_pilot.prepare_retrieval_cache(items, cache_path, cfg_bm25, retriever=fake_ret2)

    def test_phase2_cutoff_fallback_exact_zeroshot_and_resume(self) -> None:
        items = self._sample_items()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            kb_dir = tmp / "kb"
            kb_dir.mkdir()
            (kb_dir / "kb_parents.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"parent_id": "p1", "text_for_llm": "Nội dung P1 rất liên quan"}, ensure_ascii=False),
                        json.dumps({"parent_id": "p2", "text_for_llm": "Nội dung P2 ít liên quan"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            cache_path = tmp / "shared.retrieval.jsonl"
            cfg_no_cut = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
                score_threshold=None,
            )
            fake_ret = _FakePhase1Retriever(
                {
                    "Câu hỏi 1": [("p1", 0.03, 0.8), ("p2", 0.02, 0.3)],
                    "Câu hỏi 2": [("p2", 0.025, 0.2)],
                }
            )
            run_pilot.prepare_retrieval_cache(items, cache_path, cfg_no_cut, retriever=fake_ret)

            # Run 1: No threshold -> rag_fallback=False, score_threshold=None
            out_no_cut = tmp / "vm14k_hybrid_rag-no_cut_m1.jsonl"
            client1 = _FakeHybridLLMClient(batch_size=2)
            run_pilot.run_vm14k_hybrid(
                items, "m1", client1, out_no_cut, cache_path, cfg_no_cut, run_tag="no_cut"
            )
            recs1 = [json.loads(ln) for ln in out_no_cut.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(recs1), 2)
            self.assertFalse(recs1[0]["rag_fallback"])
            self.assertFalse(recs1[1]["rag_fallback"])
            self.assertIsNone(recs1[0]["score_threshold"])
            self.assertEqual(recs1[0]["run_tag"], "no_cut")
            self.assertEqual(recs1[0]["rerank_scores"], [0.8, 0.3])

            # Run 2: With threshold=0.5 (reusing same cache!) -> q1 keeps [p1], q2 falls back to exact zeroshot
            cfg_cut = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
                score_threshold=0.5,
            )
            out_cut = tmp / "vm14k_hybrid_rag-cut05_m1.jsonl"
            client2 = _FakeHybridLLMClient(batch_size=2)
            run_pilot.run_vm14k_hybrid(
                items, "m1", client2, out_cut, cache_path, cfg_cut, run_tag="cut05"
            )
            recs2 = [json.loads(ln) for ln in out_cut.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(recs2), 2)
            # q1 keeps only p1 (0.8 >= 0.5)
            self.assertFalse(recs2[0]["rag_fallback"])
            self.assertEqual(recs2[0]["retrieved_ids"], ["p1"])
            self.assertEqual(recs2[0]["rerank_scores"], [0.8])
            self.assertIn("Nội dung P1 rất liên quan", client2.prompts_seen[0])
            self.assertNotIn("Nội dung P2 ít liên quan", client2.prompts_seen[0])

            # q2 falls back -> prompt character-for-character identical to zeroshot
            expected_zs_prompt = format_mcq_prompt(items[1]["question"], items[1]["options"], "zeroshot")
            self.assertEqual(client2.prompts_seen[1], expected_zs_prompt)
            self.assertTrue(recs2[1]["rag_fallback"])
            self.assertEqual(recs2[1]["retrieved_ids"], [])
            self.assertEqual(recs2[1]["retrieved_child_ids"], [])
            self.assertEqual(recs2[1]["rerank_scores"], [])
            self.assertAlmostEqual(recs2[1]["top_rerank_score"], 0.2)
            self.assertAlmostEqual(recs2[1]["score_threshold"], 0.5)

            # Resume skips both already-completed IDs
            client3 = _FakeHybridLLMClient(batch_size=2)
            run_pilot.run_vm14k_hybrid(
                items, "m1", client3, out_cut, cache_path, cfg_cut, run_tag="cut05"
            )
            self.assertEqual(client3.prompts_seen, [])

    def test_rag_reasoning_prompt_parsing_cli_and_cache_reuse(self) -> None:
        # 1) CLI defaults and overrides
        args_default = run_pilot.parse_args(["--dataset", "vm14k", "--strategy", "hybrid_rag"])
        self.assertFalse(args_default.rag_reasoning)
        args_on = run_pilot.parse_args(
            ["--dataset", "vm14k", "--strategy", "hybrid_rag", "--rag_reasoning"]
        )
        self.assertTrue(args_on.rag_reasoning)
        args_off = run_pilot.parse_args(
            ["--dataset", "vm14k", "--strategy", "hybrid_rag", "--rag_reasoning", "--no-rag_reasoning"]
        )
        self.assertFalse(args_off.rag_reasoning)

        # 2) format_mcq_prompt renders distinct templates and preserves empty context fallback
        opts = ["Lựa chọn A", "Lựa chọn B", "Lựa chọn C", "Lựa chọn D"]
        p_zs_rag = format_mcq_prompt("Câu hỏi?", opts, "rag", context="Đoạn trích")
        p_reason = format_mcq_prompt("Câu hỏi?", opts, "rag_reasoning", context="Đoạn trích")
        self.assertIn("Không giải thích", p_zs_rag)
        self.assertIn("tối đa khoảng 100 từ", p_reason)
        self.assertIn("Kiểm lọc bằng chứng", p_reason)
        self.assertIn("Đoạn trích", p_reason)
        self.assertEqual(p_zs_rag, MCQ_RAG_ZEROSHOT.format(
            context="Đoạn trích",
            question="Câu hỏi?",
            options_block="A. Lựa chọn A\nB. Lựa chọn B\nC. Lựa chọn C\nD. Lựa chọn D",
        ))
        self.assertEqual(p_reason, MCQ_RAG_REASONING.format(
            context="Đoạn trích",
            question="Câu hỏi?",
            options_block="A. Lựa chọn A\nB. Lựa chọn B\nC. Lựa chọn C\nD. Lựa chọn D",
        ))
        p_empty = format_mcq_prompt("Câu hỏi?", opts, "rag_reasoning", context="   ")
        self.assertIn("(Không có tài liệu liên quan)", p_empty)

        # 3) parse_mcq_answer extracts final letter cleanly despite mentioning rejected options
        sample_output = (
            "1. Tài liệu không trực tiếp đề cập đến cơ chế này nên bỏ qua tài liệu.\n"
            "2. Đề yêu cầu chọn phát biểu KHÔNG ĐÚNG.\n"
            "3. Đáp án A và B đều đúng. Đáp án C sai vì insulin giảm đường huyết.\n"
            "Đáp án: C"
        )
        pred, method = parse_mcq_answer(sample_output, valid_letters=["A", "B", "C", "D"])
        self.assertEqual(pred, "C")
        self.assertEqual(method, "loose")

        # 4) run_vm14k_hybrid reuses existing cache without rag_reasoning,
        # uses MCQ_RAG_REASONING when passing cutoff, and exact zeroshot on fallback
        items = self._sample_items()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            kb_dir = tmp / "kb"
            kb_dir.mkdir()
            (kb_dir / "kb_parents.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"parent_id": "p1", "text_for_llm": "Nội dung P1 rất liên quan"}, ensure_ascii=False),
                        json.dumps({"parent_id": "p2", "text_for_llm": "Nội dung P2 ít liên quan"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            cache_path = tmp / "shared.retrieval.jsonl"
            cfg_no_cut = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
                score_threshold=None,
            )
            fake_ret = _FakePhase1Retriever(
                {
                    "Câu hỏi 1": [("p1", 0.03, 0.8), ("p2", 0.02, 0.3)],
                    "Câu hỏi 2": [("p2", 0.025, 0.2)],
                }
            )
            run_pilot.prepare_retrieval_cache(items, cache_path, cfg_no_cut, retriever=fake_ret)
            self.assertNotIn("rag_reasoning", run_pilot.build_retrieval_cache_config(cfg_no_cut))

            cfg_cut = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
                score_threshold=0.5,
            )
            out_reason = tmp / "vm14k_hybrid_rag-rag_reason_m1.jsonl"
            client = _FakeHybridLLMClient(batch_size=2)
            run_pilot.run_vm14k_hybrid(
                items,
                "m1",
                client,
                out_reason,
                cache_path,
                cfg_cut,
                run_tag="rag_reason",
                rag_reasoning=True,
            )
            recs = [json.loads(ln) for ln in out_reason.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(recs), 2)
            self.assertEqual(recs[0]["strategy"], "hybrid_rag")
            self.assertTrue(recs[0]["rag_reasoning"])
            self.assertTrue(recs[1]["rag_reasoning"])
            self.assertFalse(recs[0]["rag_fallback"])
            self.assertTrue(recs[1]["rag_fallback"])
            self.assertIn("Kiểm lọc bằng chứng", client.prompts_seen[0])
            self.assertIn("Nội dung P1 rất liên quan", client.prompts_seen[0])
            expected_zs_prompt = format_mcq_prompt(items[1]["question"], items[1]["options"], "zeroshot")
            self.assertEqual(client.prompts_seen[1], expected_zs_prompt)


class TestEvaluateHybrid(unittest.TestCase):
    def test_tagged_hybrid_strategies_fallback_metrics_and_oracle_priority(self) -> None:
        zs = [
            {"id": "1", "difficulty": "Easy", "gold_answer": "A", "pred_answer": "A", "prompt_tokens": 50, "completion_tokens": 3, "model": "m1", "strategy": "zeroshot"},
            {"id": "2", "difficulty": "Easy", "gold_answer": "B", "pred_answer": "B", "prompt_tokens": 50, "completion_tokens": 3, "model": "m1", "strategy": "zeroshot"},
            {"id": "3", "difficulty": "Hard", "gold_answer": "C", "pred_answer": "A", "prompt_tokens": 50, "completion_tokens": 3, "model": "m1", "strategy": "zeroshot"},
            {"id": "4", "difficulty": "Hard", "gold_answer": "D", "pred_answer": "A", "prompt_tokens": 50, "completion_tokens": 3, "model": "m1", "strategy": "zeroshot"},
        ]
        rag = [
            {**zs[0], "pred_answer": "B", "strategy": "rag", "prompt_tokens": 500},
            {**zs[1], "pred_answer": "B", "strategy": "rag", "prompt_tokens": 500},
            {**zs[2], "pred_answer": "A", "strategy": "rag", "prompt_tokens": 500},
            {**zs[3], "pred_answer": "D", "strategy": "rag", "prompt_tokens": 500},
        ]
        hyb_bm25 = [
            {**zs[0], "pred_answer": "A", "strategy": "hybrid_rag", "run_tag": "bm25", "rag_fallback": False, "prompt_tokens": 400},
            {**zs[1], "pred_answer": "A", "strategy": "hybrid_rag", "run_tag": "bm25", "rag_fallback": False, "prompt_tokens": 400},
            {**zs[2], "pred_answer": "C", "strategy": "hybrid_rag", "run_tag": "bm25", "rag_fallback": False, "prompt_tokens": 400},
            {**zs[3], "pred_answer": "D", "strategy": "hybrid_rag", "run_tag": "bm25", "rag_fallback": False, "prompt_tokens": 400},
        ]
        # hybrid_rr_t: id 1 & 2 fallback (both right), id 3 with_ctx (right), id 4 with_ctx (wrong) -> fb=0.5, acc_fb=1.0, acc_ctx=0.5
        hyb_rr = [
            {**zs[0], "pred_answer": "A", "strategy": "hybrid_rag", "run_tag": "hybrid_rr_t", "rag_fallback": True, "prompt_tokens": 50},
            {**zs[1], "pred_answer": "B", "strategy": "hybrid_rag", "run_tag": "hybrid_rr_t", "rag_fallback": True, "prompt_tokens": 50},
            {**zs[2], "pred_answer": "C", "strategy": "hybrid_rag", "run_tag": "hybrid_rr_t", "rag_fallback": False, "prompt_tokens": 450},
            {**zs[3], "pred_answer": "A", "strategy": "hybrid_rag", "run_tag": "hybrid_rr_t", "rag_fallback": False, "prompt_tokens": 450},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            res_dir = Path(tmpdir)
            for fname, rows in [
                ("vm14k_zeroshot_m1.jsonl", zs),
                ("vm14k_rag_m1.jsonl", rag),
                ("vm14k_hybrid_rag-bm25_m1.jsonl", hyb_bm25),
                ("vm14k_hybrid_rag-hybrid_rr_t_m1.jsonl", hyb_rr),
            ]:
                (res_dir / fname).write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8",
                )
            # Retrieval cache file must be ignored by evaluate_mcq and evaluate_router_oracle
            (res_dir / "vm14k_hybrid_rag-hybrid_rr_t_m1.retrieval.jsonl").write_text(
                '{"_meta": true, "config": {}}\n{"id": "1"}\n',
                encoding="utf-8",
            )

            df_mcq = evaluate_mcq(res_dir)
            self.assertEqual(len(df_mcq), 4)
            by_strat = df_mcq.set_index("strategy")
            self.assertIn("hybrid_rag:bm25", by_strat.index)
            self.assertIn("hybrid_rag:hybrid_rr_t", by_strat.index)
            self.assertTrue(pd.isna(by_strat.loc["zeroshot", "fallback_rate"]))
            self.assertTrue(pd.isna(by_strat.loc["rag", "fallback_rate"]))
            self.assertAlmostEqual(by_strat.loc["hybrid_rag:bm25", "fallback_rate"], 0.0)
            self.assertAlmostEqual(by_strat.loc["hybrid_rag:hybrid_rr_t", "fallback_rate"], 0.5)
            self.assertAlmostEqual(by_strat.loc["hybrid_rag:hybrid_rr_t", "acc_fallback"], 1.0)
            self.assertAlmostEqual(by_strat.loc["hybrid_rag:hybrid_rr_t", "acc_with_context"], 0.5)

            df_oracle = evaluate_router_oracle(res_dir)
            pairs = list(df_oracle["pair"])
            self.assertEqual(
                pairs[:3],
                [
                    "zeroshot -> hybrid_rag:bm25",
                    "zeroshot -> hybrid_rag:hybrid_rr_t",
                    "zeroshot -> rag",
                ],
            )


class TestCutoffSweep(unittest.TestCase):
    def test_synthetic_sweep_tiebreak_reproducibility_and_null_error(self) -> None:
        # 10 synthetic items (5 Easy, 5 Hard):
        # For low rerank scores (<= 0.35), zeroshot is right and hybrid is wrong (noise hurts).
        # For high rerank scores (>= 0.60), hybrid is right and zeroshot is wrong (retrieval helps).
        # At t=0.4 and t=0.5, dev accuracy is identical (1.0) -> tie-break picks larger threshold (0.5).
        zs_rows = []
        hyb_rows = []
        specs = [
            ("e1", "Easy", "A", "A", "B", 0.10),
            ("e2", "Easy", "A", "A", "B", 0.20),
            ("e3", "Easy", "A", "A", "B", 0.30),
            ("e4", "Easy", "A", "B", "A", 0.70),
            ("e5", "Easy", "A", "B", "A", 0.90),
            ("h1", "Hard", "C", "C", "D", 0.15),
            ("h2", "Hard", "C", "C", "D", 0.25),
            ("h3", "Hard", "C", "C", "D", 0.35),
            ("h4", "Hard", "C", "D", "C", 0.65),
            ("h5", "Hard", "C", "D", "C", 0.85),
        ]
        for qid, diff, gold, zs_pred, hyb_pred, rr_score in specs:
            zs_rows.append(
                {
                    "id": qid,
                    "difficulty": diff,
                    "gold_answer": gold,
                    "pred_answer": zs_pred,
                    "prompt_tokens": 50,
                    "completion_tokens": 3,
                    "model": "m1",
                    "strategy": "zeroshot",
                }
            )
            hyb_rows.append(
                {
                    "id": qid,
                    "difficulty": diff,
                    "gold_answer": gold,
                    "pred_answer": hyb_pred,
                    "prompt_tokens": 500,
                    "completion_tokens": 3,
                    "model": "m1",
                    "strategy": "hybrid_rag",
                    "top_rerank_score": rr_score,
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            zs_path = tmp / "vm14k_zeroshot_m1.jsonl"
            hyb_path = tmp / "vm14k_hybrid_rag_m1.jsonl"
            zs_path.write_text("\n".join(json.dumps(r) for r in zs_rows) + "\n", encoding="utf-8")
            hyb_path.write_text("\n".join(json.dumps(r) for r in hyb_rows) + "\n", encoding="utf-8")

            df1, sel1 = run_cutoff_sweep(
                hyb_path, zs_path, tmp, dev_ratio=0.2, seed=42, thresholds=[0.0, 0.4, 0.5, 0.95]
            )
            self.assertEqual(sel1["selected_threshold"], 0.5)
            self.assertAlmostEqual(sel1["acc_dev"], 1.0)
            self.assertAlmostEqual(sel1["acc_test"], 1.0)
            self.assertAlmostEqual(sel1["fallback_rate"], 0.6)
            self.assertTrue((tmp / "summary_cutoff_sweep.csv").exists())
            self.assertTrue((tmp / "cutoff_selection.json").exists())

            # Identical seed reproduces exact same DataFrame and selection
            df2, sel2 = run_cutoff_sweep(
                hyb_path, zs_path, tmp, dev_ratio=0.2, seed=42, thresholds=[0.0, 0.4, 0.5, 0.95]
            )
            self.assertEqual(sel1, sel2)
            pd.testing.assert_frame_equal(df1, df2)

            # All-null top_rerank_score raises clear error and writes no output
            out_null = tmp / "null_out"
            hyb_null_path = tmp / "vm14k_hybrid_rag_null_m1.jsonl"
            hyb_null_path.write_text(
                "\n".join(json.dumps({**r, "top_rerank_score": None}) for r in hyb_rows) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                run_cutoff_sweep(hyb_null_path, zs_path, out_null, dev_ratio=0.2, seed=42)
            self.assertFalse((out_null / "summary_cutoff_sweep.csv").exists())
            self.assertFalse((out_null / "cutoff_selection.json").exists())


class TestPilotFullTestAndBackends(unittest.TestCase):
    def test_sample_per_level_zero_and_negative_preserves_full_order(self) -> None:
        items = [
            {"id": "1", "difficulty_level": "Medium"},
            {"id": "2", "difficulty_level": "Easy"},
            {"id": "3", "difficulty_level": "Medium"},
            {"id": "4", "difficulty_level": "Challenging"},
            {"id": "5", "difficulty_level": "Hard"},
            {"id": "6", "difficulty_level": "Medium"},
        ]
        self.assertEqual([x["id"] for x in run_pilot.select_vm14k_items(items, 0)], ["1", "2", "3", "4", "5", "6"])
        self.assertEqual([x["id"] for x in run_pilot.select_vm14k_items(items, -3)], ["1", "2", "3", "4", "5", "6"])
        strat = run_pilot.select_vm14k_items(items, 1, seed=42)
        self.assertEqual(len(strat), 4)

    def test_specialty_fallback_to_medical_topic(self) -> None:
        items = [
            {
                "id": "q1",
                "question": "Câu 1?",
                "options": ["A1", "B1"],
                "answer": "A",
                "difficulty_level": "Medium",
                "medical_topic": ["Gastroenterology", "Oncology"],
            },
            {
                "id": "q2",
                "question": "Câu 2?",
                "options": ["A2", "B2"],
                "answer": "B",
                "difficulty_level": "Easy",
                "specialty": "Nội khoa",
                "medical_topic": ["Cardiology"],
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_zs = tmp / "vm14k_zeroshot_m1.jsonl"
            run_pilot.run_vm14k(items, "m1", _FakeHybridLLMClient(batch_size=2), "zeroshot", out_zs)
            recs_zs = [json.loads(ln) for ln in out_zs.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(recs_zs[0]["specialty"], ["Gastroenterology", "Oncology"])
            self.assertEqual(recs_zs[1]["specialty"], "Nội khoa")

            kb_dir = tmp / "kb"
            kb_dir.mkdir()
            (kb_dir / "kb_parents.jsonl").write_text(
                json.dumps({"parent_id": "p1", "text_for_llm": "T1"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            cache_path = tmp / "shared.retrieval.jsonl"
            cfg = RAGConfig(
                kb_dir=str(kb_dir),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
            )
            fake_ret = _FakePhase1Retriever(
                {"Câu 1?": [("p1", 0.5, 0.8)], "Câu 2?": [("p1", 0.4, 0.7)]}
            )
            run_pilot.prepare_retrieval_cache(items, cache_path, cfg, retriever=fake_ret)
            out_hyb = tmp / "vm14k_hybrid_rag-nocut_m1.jsonl"
            run_pilot.run_vm14k_hybrid(
                items, "m1", _FakeHybridLLMClient(batch_size=2), out_hyb, cache_path, cfg, run_tag="nocut"
            )
            recs_hyb = [json.loads(ln) for ln in out_hyb.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(recs_hyb[0]["specialty"], ["Gastroenterology", "Oncology"])
            self.assertEqual(recs_hyb[1]["specialty"], "Nội khoa")

    def test_retrieval_cache_records_retrieval_latency_sec(self) -> None:
        items = TestRunPilotHybridPhases()._sample_items()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_path = tmp / "vm14k_hybrid_rag_m1.retrieval.jsonl"
            cfg = RAGConfig(
                kb_dir=str(tmp / "kb"),
                index_dir=str(tmp / "idx"),
                retrieval_mode="hybrid",
                rerank=True,
                search_k=50,
                query_mode="question_options",
            )
            fake_ret = _FakePhase1Retriever(
                {"Câu hỏi 1": [("p1", 0.03, 0.8)], "Câu hỏi 2": [("p2", 0.025, 0.2)]}
            )
            run_pilot.prepare_retrieval_cache(items, cache_path, cfg, retriever=fake_ret)
            lines = [json.loads(ln) for ln in cache_path.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(lines[0]["_meta"])
            for entry in lines[1:]:
                self.assertIn("retrieval_latency_sec", entry)
                self.assertIsInstance(entry["retrieval_latency_sec"], float)
                self.assertGreaterEqual(entry["retrieval_latency_sec"], 0.0)

    def test_backend_cli_override_and_vllm_backend_mock(self) -> None:
        import sys
        import types
        from unittest.mock import patch

        args = run_pilot.parse_args(
            ["--dataset", "vm14k", "--strategy", "cot", "--backend", "vllm", "--sample_per_level", "0"]
        )
        self.assertEqual(args.sample_per_level, 0)
        self.assertEqual(args.backend, "vllm")
        base = [ModelConfig(name="q", backend="local_hf", model_id="Qwen/Qwen3.5-9B")]
        overridden = run_pilot.apply_model_config_overrides(base, args)
        self.assertEqual(overridden[0].backend, "vllm")

        recorded: dict = {}

        class _FakeSamplingParams:
            def __init__(self, temperature=0.0, max_tokens=1024):
                recorded["sampling"] = {"temperature": temperature, "max_tokens": max_tokens}

        class _FakeLLM:
            def __init__(self, **kwargs):
                recorded["llm_kwargs"] = kwargs

            def generate(self, prompts, sampling_params):
                recorded["prompts"] = list(prompts)
                return [
                    SimpleNamespace(
                        prompt_token_ids=[1, 2, 3],
                        outputs=[SimpleNamespace(text=f"Đáp án: {chr(65 + i)}", token_ids=[10, 11])],
                    )
                    for i, _ in enumerate(prompts)
                ]

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = _FakeLLM
        fake_vllm.SamplingParams = _FakeSamplingParams
        fake_dist = types.ModuleType("vllm.distributed")
        fake_ps = types.ModuleType("vllm.distributed.parallel_state")
        fake_ps.destroy_model_parallel = lambda: recorded.setdefault("destroyed", True)
        fake_dist.parallel_state = fake_ps
        fake_vllm.distributed = fake_dist

        class _FakeTok:
            def __init__(self):
                self.template_calls = []

            def apply_chat_template(self, messages, **kwargs):
                self.template_calls.append(dict(kwargs))
                return f"CHAT::{messages[0]['content']}"

        fake_tok = _FakeTok()
        cfg = ModelConfig(
            name="q35",
            backend="vllm",
            model_id="Qwen/Qwen3.5-9B",
            temperature=0.0,
            max_tokens=64,
            enable_thinking=False,
        )
        with patch.dict(
            sys.modules,
            {
                "vllm": fake_vllm,
                "vllm.distributed": fake_dist,
                "vllm.distributed.parallel_state": fake_ps,
            },
        ), patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok):
            client = LLMClient(cfg)
            results = client.generate_batch(["q1", "q2"])
            self.assertEqual(len(results), 2)
            self.assertEqual(recorded["sampling"], {"temperature": 0.0, "max_tokens": 64})
            self.assertEqual(recorded["llm_kwargs"]["dtype"], "bfloat16")
            self.assertIs(fake_tok.template_calls[0].get("enable_thinking"), False)
            self.assertEqual(results[0]["text"], "Đáp án: A")
            self.assertEqual(results[1]["text"], "Đáp án: B")
            self.assertEqual(results[0]["prompt_tokens"], 3)
            self.assertEqual(results[0]["completion_tokens"], 2)
            self.assertEqual(
                set(results[0].keys()),
                {"text", "latency_sec", "prompt_tokens", "completion_tokens"},
            )
            client.unload()
            self.assertFalse(hasattr(client, "llm"))
            self.assertTrue(recorded.get("destroyed"))

    def test_openai_compatible_batch_uses_thread_pool_preserving_order(self) -> None:
        import threading
        import time

        client = LLMClient.__new__(LLMClient)
        client.cfg = ModelConfig(
            name="api_m",
            backend="openai_compatible",
            model_id="gpt-test",
            batch_size=3,
        )
        seen_threads: set[int] = set()
        barrier = threading.Barrier(3, timeout=2.0)

        def _fake_call(prompt: str) -> dict:
            seen_threads.add(threading.get_ident())
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            time.sleep(0.02 if prompt == "p0" else 0.0)
            return {
                "text": f"out:{prompt}",
                "latency_sec": 0.05,
                "prompt_tokens": 10,
                "completion_tokens": 2,
            }

        client._call_openai_compatible = _fake_call
        out = client.generate_batch(["p0", "p1", "p2"])
        self.assertEqual([r["text"] for r in out], ["out:p0", "out:p1", "out:p2"])
        self.assertGreater(len(seen_threads), 1)


if __name__ == "__main__":
    unittest.main()
