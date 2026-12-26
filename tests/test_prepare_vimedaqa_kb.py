"""Unit tests for scripts/prepare_vimedaqa_kb.py (stdlib unittest)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unicodedata
import unittest

from scripts.prepare_vimedaqa_kb import (
    build_word_shingles,
    decode_topic,
    jaccard_similarity,
    main,
    prepare_vimedaqa_kb,
    strip_youmed_boilerplate,
)


class TestPrepareViMedAQA(unittest.TestCase):
    def test_decode_topic_int_string_and_fallback(self) -> None:
        self.assertEqual(decode_topic(0), "body-part")
        self.assertEqual(decode_topic(1), "disease")
        self.assertEqual(decode_topic(2), "drug")
        self.assertEqual(decode_topic(3), "medicine")
        self.assertEqual(decode_topic("2"), "drug")
        self.assertEqual(decode_topic("medicine"), "medicine")
        self.assertEqual(decode_topic(None, question_idx="body-part_101"), "body-part")

    def test_strip_youmed_boilerplate_safe(self) -> None:
        clinical = (
            "Thuốc Acetaminophen dùng để giảm đau và hạ sốt ở người lớn với liều 500 mg mỗi 6 giờ. "
            "Nếu xuất hiện phát ban hoặc khó thở thì ngưng thuốc và gọi cấp cứu ngay."
        )
        outro = (
            "Trên đây là những thông tin tham khảo từ YouMed về Acetaminophen. "
            "Hy vọng bài viết mang đến nhiều kiến thức bổ ích cho bạn đọc."
        )
        cleaned, stripped = strip_youmed_boilerplate(f"{clinical} {outro}")
        self.assertEqual(cleaned, clinical)
        self.assertIn("Trên đây là", stripped)
        self.assertIn("Hy vọng bài viết", stripped)

        # Bare clinical advice mentioning doctor MUST NOT be stripped
        missed_dose = (
            "Trong trường hợp quên liều Bonzacim, liên hệ bác sĩ hoặc đến trung tâm y tế gần nhất để được hỗ trợ. "
            "Bỏ qua liều khi cách liều tiếp theo 12 giờ."
        )
        cleaned2, stripped2 = strip_youmed_boilerplate(missed_dose)
        self.assertEqual(cleaned2, missed_dose)
        self.assertEqual(stripped2, "")

        # Short leftover after boilerplate stripping gets dropped in pipeline
        rows = [
            {
                "question_idx": "drug_1",
                "context": "Chúc bạn thật nhiều sức khỏe. Hy vọng bài viết hữu ích cho bạn đọc.",
                "title": "Lời kết",
                "keyword": "Test",
                "topic": 2,
                "article_url": "https://youmed.vn/tin-tuc/test/",
                "author": "DS A",
            }
        ]
        docs, rep = prepare_vimedaqa_kb(rows)
        self.assertEqual(docs, [])
        self.assertEqual(rep["boilerplate_stripped_count"], 1)
        self.assertEqual(rep["dropped_short_after_clean"], 1)

    def test_empty_short_unicode_nfc_and_exact_dedup(self) -> None:
        nfd_ctx = unicodedata.normalize(
            "NFD",
            "Bệnh viêm dạ dày cấp tính thường gây đau thượng vị buồn nôn và chán ăn nhiều ngày.",
        )
        nfc_ctx_spaces = (
            "bệnh viêm dạ dày cấp tính   thường gây đau thượng vị buồn nôn và chán ăn nhiều ngày."
        )
        rows = [
            {"question_idx": "d1", "context": "", "topic": 1, "article_url": "u1"},
            {"question_idx": "d2", "context": "   \n  ", "topic": 1, "article_url": "u1"},
            {"question_idx": "d3", "context": "Quá ngắn chỉ bảy từ thôi.", "topic": 1, "article_url": "u1"},
            {
                "question_idx": "d4",
                "context": nfd_ctx,
                "title": "Tổng quan",
                "keyword": "Viêm dạ dày",
                "topic": 1,
                "article_url": "https://youmed.vn/tin-tuc/viem-da-day/",
                "author": "BS A",
            },
            {
                "question_idx": "d5",
                "context": nfc_ctx_spaces,
                "title": "Tổng quan chi tiết bệnh viêm dạ dày",
                "keyword": "Viêm dạ dày",
                "topic": 1,
                "article_url": "https://youmed.vn/tin-tuc/viem-da-day/",
                "author": "BS A",
            },
        ]
        docs, rep = prepare_vimedaqa_kb(rows, min_words=10)
        self.assertEqual(rep["raw_rows"], 5)
        self.assertEqual(rep["dropped_empty_raw"], 2)
        self.assertEqual(rep["dropped_short_after_clean"], 1)
        self.assertEqual(rep["dropped_exact_dup"], 1)
        self.assertEqual(rep["final_sections"], 1)
        self.assertEqual(rep["final_docs"], 1)
        sec_text = docs[0]["sections"]["sec_01"]
        self.assertEqual(sec_text, unicodedata.normalize("NFC", sec_text))
        # Canonical representative prefers the longer non-empty title
        self.assertEqual(docs[0]["section_titles"]["sec_01"], "Tổng quan chi tiết bệnh viêm dạ dày")

    def test_near_dup_keeps_longer_and_preserves_distinct(self) -> None:
        base = " ".join(
            [
                "Bảo quản thuốc ở nhiệt độ phòng dưới ba mươi độ C tránh ánh sáng trực tiếp và nơi ẩm ướt.",
                "Để thuốc xa tầm tay trẻ em và thú nuôi trong gia đình.",
                "Không sử dụng sản phẩm khi đã quá hạn dùng ghi trên bao bì hoặc thấy viên thuốc bị đổi màu biến dạng.",
                "Nếu còn thắc mắc về cách bảo quản hãy tham khảo tờ hướng dẫn sử dụng đi kèm trong hộp thuốc.",
            ]
        )
        longer = base + " Xin cảm ơn."
        shorter = base

        sim = jaccard_similarity(build_word_shingles(longer, 3), build_word_shingles(shorter, 3))
        self.assertGreaterEqual(sim, 0.92)
        self.assertLess(sim, 1.0)

        distinct = (
            "Suy tim mạn tính là hội chứng lâm sàng phức tạp do bất kỳ tổn thương cấu trúc hoặc chức năng "
            "nào của tim làm giảm khả năng đổ đầy hoặc tống máu của tâm thất. "
            "Triệu chứng thường gặp gồm khó thở khi gắng sức, phù hai chi dưới và mệt mỏi kéo dài."
        )
        rows = [
            {
                "question_idx": "drug_10",
                "context": shorter,
                "title": "Bảo quản Acecyst",
                "keyword": "Acecyst",
                "topic": 2,
                "article_url": "https://youmed.vn/tin-tuc/acecyst/",
                "author": "DS A",
            },
            {
                "question_idx": "drug_20",
                "context": longer,
                "title": "Bảo quản Acehasan",
                "keyword": "Acehasan",
                "topic": 2,
                "article_url": "https://youmed.vn/tin-tuc/acehasan/",
                "author": "DS B",
            },
            {
                "question_idx": "disease_30",
                "context": distinct,
                "title": "Định nghĩa suy tim",
                "keyword": "Suy tim",
                "topic": 1,
                "article_url": "https://youmed.vn/tin-tuc/suy-tim/",
                "author": "BS C",
            },
        ]
        docs, rep = prepare_vimedaqa_kb(rows, near_dup_threshold=0.92, shingle_size=3)
        self.assertEqual(rep["dropped_near_dup"], 1)
        self.assertEqual(rep["final_sections"], 2)
        self.assertEqual(len(rep["near_dup_pairs"]), 1)
        pair = rep["near_dup_pairs"][0]
        self.assertEqual(pair["kept"]["keyword"], "Acehasan")
        self.assertEqual(pair["dropped"]["keyword"], "Acecyst")
        self.assertGreaterEqual(pair["jaccard"], 0.92)
        doc_titles = {d["title"] for d in docs}
        self.assertEqual(doc_titles, {"Acehasan", "Suy tim"})

    def test_determinism_and_no_question_answer_leakage(self) -> None:
        rows = [
            {
                "question_idx": "disease_1",
                "question": "SENTINEL_QUESTION_1",
                "answer": "SENTINEL_ANSWER_1",
                "context": "Đái tháo đường type 2 là bệnh rối loạn chuyển hóa đặc trưng bởi tăng đường huyết mạn tính do đề kháng insulin.",
                "title": "Tổng quan đái tháo đường",
                "keyword": "Đái tháo đường type 2",
                "topic": 1,
                "article_url": "https://youmed.vn/tin-tuc/dtd-2/",
                "author": "BS Minh",
            },
            {
                "question_idx": "disease_2",
                "question": "SENTINEL_QUESTION_2",
                "answer": "SENTINEL_ANSWER_2",
                "context": "Triệu chứng điển hình của đái tháo đường bao gồm ăn nhiều uống nhiều tiểu nhiều và sụt cân không rõ nguyên nhân.",
                "title": "Triệu chứng đái tháo đường",
                "keyword": "Đái tháo đường type 2",
                "topic": 1,
                "article_url": "https://youmed.vn/tin-tuc/dtd-2/",
                "author": "BS Minh",
            },
            {
                "question_idx": "body-part_1",
                "question": "SENTINEL_QUESTION_3",
                "answer": "SENTINEL_ANSWER_3",
                "context": "Tuyến tụy nằm ở vùng sau phúc mạc có cả chức năng nội tiết tiết insulin và chức năng ngoại tiết tiết men tiêu hóa.",
                "title": "Chức năng tuyến tụy",
                "keyword": "Tuyến tụy",
                "topic": 0,
                "article_url": "https://youmed.vn/tin-tuc/tuyen-tuy/",
                "author": "BS Lan",
            },
        ]
        docs_a, rep_a = prepare_vimedaqa_kb(rows)
        docs_b, rep_b = prepare_vimedaqa_kb(list(reversed(rows)))

        self.assertEqual(
            json.dumps(docs_a, ensure_ascii=False),
            json.dumps(docs_b, ensure_ascii=False),
        )
        self.assertEqual(
            json.dumps(rep_a["docs_by_topic"], ensure_ascii=False),
            json.dumps(rep_b["docs_by_topic"], ensure_ascii=False),
        )
        self.assertEqual([d["doc_id"] for d in docs_a], ["VMAQA_BODY_0001", "VMAQA_DISEASE_0001"])
        self.assertEqual(docs_a[1]["doc_type"], "vimedaqa_article")
        self.assertEqual(docs_a[1]["source"], "Cẩm nang Y khoa (ViMedAQA)")
        self.assertEqual(docs_a[1]["specialty"], "Bệnh lý")
        self.assertEqual(list(docs_a[1]["sections"].keys()), ["sec_01", "sec_02"])
        self.assertEqual(list(docs_a[1]["section_titles"].keys()), ["sec_01", "sec_02"])

        serialized_docs = json.dumps(docs_a, ensure_ascii=False)
        serialized_rep = json.dumps(rep_a, ensure_ascii=False)
        for sentinel in ("SENTINEL_QUESTION", "SENTINEL_ANSWER"):
            self.assertNotIn(sentinel, serialized_docs)
            self.assertNotIn(sentinel, serialized_rep)
        for doc in docs_a:
            self.assertNotIn("question", doc)
            self.assertNotIn("answer", doc)

    def test_cli_dry_run_does_not_write_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            inp = tmp / "input.jsonl"
            out = tmp / "out.jsonl"
            rep = tmp / "rep.json"
            sample = {
                "question_idx": "medicine_1",
                "question": "Q_SECRET",
                "answer": "A_SECRET",
                "context": "Cây gừng là dược liệu vị cay tính ấm thường được dùng để giải cảm phong hàn và hỗ trợ tiêu hóa.",
                "title": "Công dụng của gừng",
                "keyword": "Gừng",
                "topic": 3,
                "article_url": "https://youmed.vn/tin-tuc/gung/",
                "author": "DS Y",
            }
            inp.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
            main(
                [
                    "--input-jsonl",
                    str(inp),
                    "--output",
                    str(out),
                    "--report",
                    str(rep),
                    "--dry-run",
                ]
            )
            self.assertFalse(out.exists())
            self.assertFalse(rep.exists())


if __name__ == "__main__":
    unittest.main()
