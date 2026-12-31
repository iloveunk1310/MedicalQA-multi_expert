"""Fast unit tests for KL2026 KB assembler, manifest BM25 stopwords, and RAG source labels."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock

import faiss
import numpy as np

from app.agents.rag_expert import _chunks_to_evidence
from rag.bm25 import BM25Index
from rag.config import RAGConfig, RetrievedChunk
from rag.retriever import HybridRetriever
from scripts.assemble_kl2026_kb import (
    EXPECTED_DIM,
    KL2026_STOPWORDS,
    assemble_kb,
    load_kl2026_pickle,
    main as assembler_main,
    read_ixfi_header,
)


def _write_faiss_index(path: Path, vectors: np.ndarray) -> None:
    arr = np.ascontiguousarray(vectors, dtype=np.float32)
    idx = faiss.IndexFlatIP(arr.shape[1])
    idx.add(arr)
    faiss.write_index(idx, str(path))


def _make_norm_vecs(n: int, seed: int, dim: int = EXPECTED_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim), dtype=np.float32)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return (v / np.maximum(norms, 1e-12)).astype(np.float32)


def _dump_kl2026_parent_chunks(path: Path, raw_chunks: list[dict]) -> None:
    """Serialize Chunk objects under module 'src.preprocessing.chunker' then clean sys.modules."""
    pkg_src = types.ModuleType("src")
    pkg_pre = types.ModuleType("src.preprocessing")
    mod_chk = types.ModuleType("src.preprocessing.chunker")

    @dataclass
    class Chunk:
        chunk_id: str
        doc_id: int
        text: str
        tokens: list[str]
        start_idx: int
        end_idx: int
        chunk_type: str
        parent_id: str | None = None

    Chunk.__module__ = "src.preprocessing.chunker"
    Chunk.__qualname__ = "Chunk"
    mod_chk.Chunk = Chunk  # type: ignore[attr-defined]
    pkg_pre.chunker = mod_chk  # type: ignore[attr-defined]
    pkg_src.preprocessing = pkg_pre  # type: ignore[attr-defined]

    saved = {k: sys.modules.get(k) for k in ("src", "src.preprocessing", "src.preprocessing.chunker")}
    sys.modules["src"] = pkg_src
    sys.modules["src.preprocessing"] = pkg_pre
    sys.modules["src.preprocessing.chunker"] = mod_chk
    try:
        objs = [Chunk(**kw) for kw in raw_chunks]
        with path.open("wb") as f:
            pickle.dump(objs, f)
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _build_fixture(root: Path) -> tuple[Path, Path, np.ndarray, np.ndarray]:
    """Create tiny base (6 children) and KL2026 (6 children) fixtures with d=768 vectors."""
    base_dir = root / "base_kb"
    base_idx = base_dir / "index"
    base_idx.mkdir(parents=True)
    kl_dir = root / "kl_indices"
    kl_dir.mkdir(parents=True)

    base_vecs = _make_norm_vecs(6, seed=101)
    base_specs = [
        ("byt_001__s1__p01__c01", "byt_001__s1__p01", "byt_001", "clinical_guideline", "Sốt xuất huyết", "sốt_xuất_huyết và điều_trị không dùng aspirin"),
        ("byt_002__s1__p01__c01", "byt_002__s1__p01", "byt_002", "surgical_procedure", "Phẫu thuật ruột thừa", "phẫu_thuật của bệnh_nhân viêm ruột_thừa"),
        ("DTQGVN2018_para__ind__p01__c01", "DTQGVN2018_para__ind__p01", "DTQGVN2018_para", "drug_monograph", "Paracetamol", "paracetamol hạ sốt giảm đau và không quá liều"),
        ("DTQGVN2018_amox__ind__p01__c01", "DTQGVN2018_amox__ind__p01", "DTQGVN2018_amox", "drug_monograph", "Amoxicillin", "amoxicillin kháng_sinh của nhóm beta_lactam"),
        ("VMAQA_001__p01__c01", "VMAQA_001__p01", "VMAQA_001", "vimedaqa_article", "Đau đầu", "đau_đầu căng_thẳng là triệu_chứng phổ_biến"),
        ("VMAQA_002__p01__c01", "VMAQA_002__p01", "VMAQA_002", "vimedaqa_article", "Cảm cúm", "cảm_cúm và nghẹt mũi khi trời lạnh"),
    ]
    base_parents_written: set[str] = set()
    with (base_dir / "kb_children.jsonl").open("w", encoding="utf-8") as cf, (
        base_dir / "kb_parents.jsonl"
    ).open("w", encoding="utf-8") as pf:
        for cid, pid, did, dtype, entity, seg in base_specs:
            cf.write(
                json.dumps(
                    {
                        "child_id": cid,
                        "parent_id": pid,
                        "doc_id": did,
                        "doc_type": dtype,
                        "specialty": ["Nội"],
                        "entity_name": entity,
                        "section_key": "general",
                        "text_for_dense": seg.replace("_", " "),
                        "text_for_dense_seg": seg,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if pid not in base_parents_written:
                base_parents_written.add(pid)
                pf.write(
                    json.dumps(
                        {
                            "parent_id": pid,
                            "doc_id": did,
                            "doc_type": dtype,
                            "source": "Base",
                            "specialty": ["Nội"],
                            "entity_name": entity,
                            "section_key": "general",
                            "section_name": entity,
                            "text": seg.replace("_", " "),
                            "text_for_llm": f"[Nguồn: Base | {entity}]\n{seg.replace('_', ' ')}",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    with (base_idx / "child_ids.json").open("w", encoding="utf-8") as f:
        json.dump([s[0] for s in base_specs], f, ensure_ascii=False)
    _write_faiss_index(base_idx / "children_dense.faiss", base_vecs)

    kl_vecs = _make_norm_vecs(6, seed=202)
    kl_specs = [
        (0, "doc0_parent0_child0", "doc0_parent0", "vinmec", "Viêm phổi cộng đồng", "", "viêm_phổi , điều_trị kháng_sinh ?"),
        (0, "doc0_parent0_child1", "doc0_parent0", "vinmec", "Viêm phổi cộng đồng", "", "biến_chứng ( tràn_dịch ) màng_phổi ."),
        (1, "doc1_parent0_child0", "doc1_parent0", "drug_monograph", "Ibuprofen", "Ibuprofen", "# # thành_phần ibuprofen giảm đau kháng_viêm ."),
        (1, "doc1_parent0_child1", "doc1_parent0", "drug_monograph", "Ibuprofen", "Ibuprofen", "# # chống chỉ_định loét dạ_dày ."),
        (2, "doc2_parent0_child0", "doc2_parent0", "drug_product", "Panadol Extra", "Panadol Extra", "panadol extra viên nén ."),
        (2, "doc2_parent0_child1", "doc2_parent0", "drug_product", "Panadol Extra", "Panadol Extra", "liều dùng uống sau ăn ."),
    ]
    docstore = {}
    tokenized_corpus = []
    for i, (did, cid, pid, src, title, dname, text) in enumerate(kl_specs):
        docstore[i] = {
            "chunk_id": cid,
            "doc_id": did,
            "parent_id": pid,
            "source": src,
            "title": title,
            "drug_name": dname,
            "url": f"https://example.org/{src}/{did}",
            "section_types": ["indication"],
            "content": "",
        }
        tokenized_corpus.append(text.split())

    raw_parents = [
        {
            "chunk_id": "doc0_parent0",
            "doc_id": 0,
            "text": "viêm_phổi điều_trị kháng_sinh , biến_chứng tràn_dịch màng_phổi .",
            "tokens": ["viêm_phổi", "điều_trị", "kháng_sinh"],
            "start_idx": 0,
            "end_idx": 6,
            "chunk_type": "parent",
        },
        {
            "chunk_id": "doc1_parent0",
            "doc_id": 1,
            "text": "# # thành_phần ibuprofen giảm đau kháng_viêm # # chống chỉ_định loét dạ_dày .",
            "tokens": ["ibuprofen", "giảm", "đau"],
            "start_idx": 0,
            "end_idx": 6,
            "chunk_type": "parent",
        },
        {
            "chunk_id": "doc2_parent0",
            "doc_id": 2,
            "text": "panadol extra viên nén ( 500mg ) .",
            "tokens": ["panadol", "extra", "viên"],
            "start_idx": 0,
            "end_idx": 6,
            "chunk_type": "parent",
        },
    ]
    _write_faiss_index(kl_dir / "faiss_index.bin", kl_vecs)
    with (kl_dir / "faiss_docstore.pkl").open("wb") as f:
        pickle.dump(docstore, f)
    with (kl_dir / "tokenized_corpus.pkl").open("wb") as f:
        pickle.dump(tokenized_corpus, f)
    _dump_kl2026_parent_chunks(kl_dir / "parent_chunks.pkl", raw_parents)
    return base_dir, kl_dir, base_vecs, kl_vecs


class _FakeEncoder:
    def __init__(self, vec: np.ndarray) -> None:
        self._vec = vec

    def encode_queries(self, queries, batch_size=64):
        return np.vstack([self._vec for _ in queries]).astype(np.float32)

    def unload(self) -> None:
        pass


class TestAssembleKL2026KB(unittest.TestCase):
    def test_cli_validation_and_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir, kl_dir, _, _ = _build_fixture(root)

            # Invalid KL source
            rc = assembler_main(
                ["--mode", "kl2026", "--kl-indices-dir", str(kl_dir), "--kl-sources", "bad", "--out-dir", str(root / "o1")]
            )
            self.assertNotEqual(rc, 0)

            # Empty base source
            rc = assembler_main(
                ["--mode", "base", "--base-kb-dir", str(base_dir), "--base-sources", " , ", "--out-dir", str(root / "o2")]
            )
            self.assertNotEqual(rc, 0)

            # Overwrite base guard
            rc = assembler_main(
                ["--mode", "base", "--base-kb-dir", str(base_dir), "--out-dir", str(base_dir)]
            )
            self.assertNotEqual(rc, 0)

            # Dry-run creates no directory
            dry_out = root / "dry_out"
            rc = assembler_main(
                [
                    "--mode",
                    "unified",
                    "--base-kb-dir",
                    str(base_dir),
                    "--kl-indices-dir",
                    str(kl_dir),
                    "--out-dir",
                    str(dry_out),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertFalse(dry_out.exists())

    def test_modes_filtering_vectors_and_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir, kl_dir, base_vecs, kl_vecs = _build_fixture(root)

            # 1) kl2026 clinical (exclude drug_product; do not touch missing base_kb_dir)
            out_kl = root / "out_kl"
            rc = assembler_main(
                [
                    "--mode",
                    "kl2026",
                    "--base-kb-dir",
                    str(root / "nonexistent_base"),
                    "--kl-indices-dir",
                    str(kl_dir),
                    "--kl-sources",
                    "vinmec,drug_monograph",
                    "--out-dir",
                    str(out_kl),
                ]
            )
            self.assertEqual(rc, 0)
            rep_kl = json.loads((out_kl / "assembly_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_kl["n_children"], 4)
            self.assertEqual(rep_kl["faiss_ntotal"], 4)
            self.assertEqual(rep_kl["bm25_n_docs"], 4)
            self.assertEqual(rep_kl["orphan_children"], 0)
            self.assertTrue(rep_kl["children_compact"])
            self.assertTrue(rep_kl["stopwords_enabled"])
            self.assertEqual(rep_kl["stopwords_count"], len(KL2026_STOPWORDS))

            idx_kl = faiss.read_index(str(out_kl / "index" / "children_dense.faiss"))
            np.testing.assert_array_equal(idx_kl.reconstruct_n(0, 4), kl_vecs[:4])
            hdr_kl = read_ixfi_header(out_kl / "index" / "children_dense.faiss")
            self.assertEqual(hdr_kl["ntotal"], 4)

            cids_kl = json.loads((out_kl / "index" / "child_ids.json").read_text(encoding="utf-8"))
            self.assertTrue(all(c.startswith("kl26__") for c in cids_kl))
            parents_kl = [
                json.loads(line)
                for line in (out_kl / "kb_parents.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual({p["doc_type"] for p in parents_kl}, {"vinmec_article", "tbd_drug_monograph"})
            for p in parents_kl:
                self.assertTrue(p["text_for_llm"].startswith("[Nguồn: "))
                body = p["text_for_llm"].split("\n", 1)[1]
                self.assertNotIn("_", body)
                self.assertNotIn("# #", body)
                if p["doc_type"] == "tbd_drug_monograph":
                    self.assertIn("## thành phần", body)
                    self.assertIn("\n## chống chỉ định", body)

            # 2) base filtered (byt,duocthu)
            out_base = root / "out_base"
            rc = assembler_main(
                [
                    "--mode",
                    "base",
                    "--base-kb-dir",
                    str(base_dir),
                    "--base-sources",
                    "byt,duocthu",
                    "--out-dir",
                    str(out_base),
                ]
            )
            self.assertEqual(rc, 0)
            idx_base = faiss.read_index(str(out_base / "index" / "children_dense.faiss"))
            np.testing.assert_array_equal(idx_base.reconstruct_n(0, 4), base_vecs[:4])
            bm25_base_manifest = json.loads(
                (out_base / "index" / "bm25" / "bm25_manifest.json").read_text(encoding="utf-8")
            )
            self.assertNotIn("stopwords", bm25_base_manifest)

            # 3) unified (all 6 sources: base first, kl2026 second)
            out_uni = root / "out_uni"
            rc = assembler_main(
                [
                    "--mode",
                    "unified",
                    "--base-kb-dir",
                    str(base_dir),
                    "--kl-indices-dir",
                    str(kl_dir),
                    "--base-sources",
                    "all",
                    "--kl-sources",
                    "all",
                    "--out-dir",
                    str(out_uni),
                ]
            )
            self.assertEqual(rc, 0)
            rep_uni = json.loads((out_uni / "assembly_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_uni["n_children"], 12)
            self.assertEqual(rep_uni["n_parents"], 9)
            self.assertEqual(rep_uni["orphan_children"], 0)
            self.assertEqual(rep_uni["duplicate_child_ids"], 0)

            idx_uni = faiss.read_index(str(out_uni / "index" / "children_dense.faiss"))
            np.testing.assert_array_equal(idx_uni.reconstruct_n(0, 12), np.vstack([base_vecs, kl_vecs]))

            children_uni = [
                json.loads(line)
                for line in (out_uni / "kb_children.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(children_uni), 12)
            self.assertNotIn("text_for_dense_seg", children_uni[0])
            self.assertNotIn("text", children_uni[0])
            self.assertEqual(
                {c["doc_type"] for c in children_uni if c["child_id"].startswith("kl26__")},
                {"vinmec_article", "tbd_drug_monograph", "tbd_drug_product"},
            )

            # End-to-end HybridRetriever compatibility on assembled unified KB
            cfg = RAGConfig(
                kb_dir=str(out_uni),
                index_dir=str(out_uni / "index"),
                retrieval_mode="hybrid",
                context_unit="parent",
                rerank=False,
                top_k=3,
            )
            ret = HybridRetriever(cfg, encoder=_FakeEncoder(kl_vecs[0]))
            res = ret.retrieve("viêm phổi điều trị kháng sinh", top_k=3)
            self.assertEqual(len(res.contexts), 3)
            self.assertTrue(any(c.parent_id == "kl26__doc0_parent0" for c in res.chunks))

    def test_standalone_unpickle_without_underthesea(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pkl_path = Path(td) / "parent_chunks.pkl"
            _dump_kl2026_parent_chunks(
                pkl_path,
                [
                    {
                        "chunk_id": "doc9_parent0",
                        "doc_id": 9,
                        "text": "thuốc_giảm_đau hạ_sốt",
                        "tokens": ["thuốc_giảm_đau", "hạ_sốt"],
                        "start_idx": 0,
                        "end_idx": 2,
                        "chunk_type": "parent",
                    }
                ],
            )
            with mock.patch.dict(sys.modules, {"underthesea": None}):
                self.assertNotIn("src.preprocessing.chunker", sys.modules)
                loaded = load_kl2026_pickle(pkl_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].chunk_id, "doc9_parent0")
            self.assertEqual(loaded[0].text, "thuốc_giảm_đau hạ_sốt")

    def test_bm25_stopwords_sync_and_legacy_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir, kl_dir, _, _ = _build_fixture(root)

            # Unified auto -> removes 37 stopwords from BM25 docs & saves manifest["stopwords"]
            out_uni = root / "uni_sw"
            assembler_main(
                [
                    "--mode",
                    "unified",
                    "--base-kb-dir",
                    str(base_dir),
                    "--kl-indices-dir",
                    str(kl_dir),
                    "--out-dir",
                    str(out_uni),
                    "--bm25-stopwords",
                    "auto",
                ]
            )
            bm25_uni = BM25Index.load(out_uni / "index" / "bm25")
            for sw in ("và", "của", "không", "là", "khi"):
                self.assertNotIn(sw, bm25_uni.vocab)
            for punct in (".", ",", "?", "(", ")", "#"):
                self.assertNotIn(punct, bm25_uni.vocab)
            self.assertEqual(bm25_uni.stopwords, KL2026_STOPWORDS)
            # Query containing only stopwords returns empty
            self.assertEqual(bm25_uni.search(["và", "của", "không"], k=5), [])

            # Base parent text_for_llm preserves stopwords intact
            base_parent = next(
                json.loads(line)
                for line in (out_uni / "kb_parents.jsonl").read_text(encoding="utf-8").splitlines()
                if '"byt_001__s1__p01"' in line
            )
            self.assertIn("và", base_parent["text_for_llm"])
            self.assertIn("không", base_parent["text_for_llm"])

            # Legacy mode (--bm25-stopwords none) keeps stopwords and omits manifest key
            out_none = root / "uni_nosw"
            assembler_main(
                [
                    "--mode",
                    "unified",
                    "--base-kb-dir",
                    str(base_dir),
                    "--kl-indices-dir",
                    str(kl_dir),
                    "--out-dir",
                    str(out_none),
                    "--bm25-stopwords",
                    "none",
                ]
            )
            bm25_none = BM25Index.load(out_none / "index" / "bm25")
            self.assertNotIn("stopwords", bm25_none.manifest)
            for punct in (".", ",", "?", "(", ")", "#"):
                self.assertNotIn(punct, bm25_none.vocab)
            self.assertIn("không", bm25_none.vocab)
            hits = bm25_none.search(["không"], k=5)
            self.assertTrue(len(hits) > 0)

    def test_compact_kb_rejects_child_context_unit(self) -> None:
        from run_pilot import _load_kb_text_map

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir, kl_dir, _, _ = _build_fixture(root)
            out_uni = root / "uni_compact"
            rc = assembler_main(
                [
                    "--mode",
                    "unified",
                    "--base-kb-dir",
                    str(base_dir),
                    "--kl-indices-dir",
                    str(kl_dir),
                    "--out-dir",
                    str(out_uni),
                ]
            )
            self.assertEqual(rc, 0)

            cfg = RAGConfig(
                kb_dir=str(out_uni),
                index_dir=str(out_uni / "index"),
                retrieval_mode="hybrid",
                context_unit="child",
                rerank=False,
            )
            with self.assertRaises(ValueError) as ctx:
                HybridRetriever(cfg, encoder=_FakeEncoder(np.zeros(EXPECTED_DIM, dtype=np.float32)))
            self.assertIn("context_unit='parent'", str(ctx.exception))

            with self.assertRaises(ValueError) as ctx2:
                _load_kb_text_map(out_uni, "child")
            self.assertIn("context_unit='parent'", str(ctx2.exception))

    def test_rag_expert_source_labels(self) -> None:
        cases = [
            ("vinmec_article", "Cẩm nang Y khoa (Vinmec)"),
            ("tbd_drug_monograph", "Chuyên luận Hoạt chất (Thuốc Biệt Dược)"),
            ("tbd_drug_product", "Danh mục Thuốc đăng ký (Thuốc Biệt Dược)"),
            ("drug_monograph", "Dược thư Quốc gia Việt Nam"),
            ("clinical_guideline", "Phác đồ / Quy trình Bộ Y tế"),
            ("vimedaqa_article", "Cẩm nang Y khoa (ViMedAQA)"),
        ]
        chunks = [
            RetrievedChunk(
                context_id=f"p{i}",
                parent_id=f"p{i}",
                child_ids=[f"c{i}"],
                score=0.8,
                rerank_score=0.9,
                text="Nội dung thử nghiệm",
                meta={"doc_id": f"d{i}", "doc_type": dt},
            )
            for i, (dt, _) in enumerate(cases)
        ]
        ev = _chunks_to_evidence(chunks)
        for item, (dt, expected) in zip(ev, cases):
            self.assertEqual(item.source, expected, f"Wrong label for {dt}")
            if dt.startswith("tbd_"):
                self.assertNotEqual(item.source, "Dược thư Quốc gia Việt Nam")


if __name__ == "__main__":
    unittest.main()
