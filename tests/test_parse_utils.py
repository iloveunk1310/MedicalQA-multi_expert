"""Unit tests for parse_utils.parse_mcq_answer."""

import unittest

from parse_utils import parse_mcq_answer


class TestParseMcqAnswer(unittest.TestCase):
    def test_bare_label_without_colon(self) -> None:
        valid = ["A", "B", "C", "D"]
        cases = [
            ("Đáp án C\n", "C"),
            ("Đáp án A", "A"),
            ("Đáp án đúng B.", "B"),
            ("**Đáp án D**", "D"),
            ("Đáp án (C)", "C"),
            ("Answer B", "B"),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_mcq_answer(raw, valid_letters=valid), (expected, "bare"))

    def test_bare_label_out_of_range_fails(self) -> None:
        self.assertEqual(
            parse_mcq_answer("Đáp án E", valid_letters=["A", "B", "C", "D"]),
            (None, "parse_fail"),
        )

    def test_cot_and_word_safety(self) -> None:
        valid = ["A", "B", "C", "D"]
        cases = [
            "Đáp án A sai vì bệnh nhân không sốt.",
            "Đáp án A\nTuy nhiên xét kỹ thì chưa đúng",
            "Đáp án Anh",
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_mcq_answer(raw, valid_letters=valid), (None, "parse_fail"))

    def test_loose_with_colon_keeps_tier(self) -> None:
        self.assertEqual(
            parse_mcq_answer("Đáp án: C", valid_letters=["A", "B", "C", "D"]),
            ("C", "loose"),
        )

    def test_true_false_option_text_fallback_list_and_dict(self) -> None:
        cases = [
            ("Đáp án: S\n", "B"),
            ("Đáp án: Đ\n", "A"),
            ("Đáp án: Sai", "B"),
            ("Đáp án: Đúng.", "A"),
            ("FINAL ANSWER: S", "B"),
            ("Đáp án S", "B"),
            ("Đáp án Đ", "A"),
            ("S", "B"),
            ("Đ", "A"),
        ]
        option_variants = [
            ["Đ", "S"],
            {"A": "Đúng", "B": "Sai"},
        ]
        for options in option_variants:
            for raw, expected in cases:
                with self.subTest(options=options, raw=raw):
                    self.assertEqual(
                        parse_mcq_answer(raw, valid_letters=["A", "B"], options=options),
                        (expected, "option_text"),
                    )

    def test_true_false_option_text_reversed_order(self) -> None:
        options = ["S", "Đ"]
        self.assertEqual(
            parse_mcq_answer("Đáp án: S\n", valid_letters=["A", "B"], options=options),
            ("A", "option_text"),
        )
        self.assertEqual(
            parse_mcq_answer("Đáp án: Đ\n", valid_letters=["A", "B"], options=options),
            ("B", "option_text"),
        )

    def test_true_false_letter_tier_keeps_priority(self) -> None:
        options = ["Đ", "S"]
        self.assertEqual(
            parse_mcq_answer("Đáp án: A", valid_letters=["A", "B"], options=options),
            ("A", "loose"),
        )
        self.assertEqual(
            parse_mcq_answer("Đáp án: B", valid_letters=["A", "B"], options=options),
            ("B", "loose"),
        )

    def test_true_false_option_text_safety(self) -> None:
        self.assertEqual(
            parse_mcq_answer("Đáp án: S\n", valid_letters=["A", "B"]),
            (None, "parse_fail"),
        )
        self.assertEqual(
            parse_mcq_answer(
                "Đáp án: S\n",
                valid_letters=["A", "B", "C", "D"],
                options=["A1", "B1", "C1", "D1"],
            ),
            (None, "parse_fail"),
        )
        for raw in ["Đáp án: Đau bụng", "Đáp án: Sốt cao", "Đáp án Đúng sai vì..."]:
            with self.subTest(raw=raw):
                self.assertEqual(
                    parse_mcq_answer(raw, valid_letters=["A", "B"], options=["Đ", "S"]),
                    (None, "parse_fail"),
                )

    def test_true_false_cot_multiline_picks_last_match(self) -> None:
        raw = "Ban đầu tưởng là Sai.\nĐáp án: Sai\nXem xét lại dữ kiện thấy mệnh đề này hoàn toàn chính xác.\nĐáp án: Đ"
        self.assertEqual(
            parse_mcq_answer(raw, valid_letters=["A", "B"], options=["Đ", "S"]),
            ("A", "option_text"),
        )

    def test_option_text_continuation_positive(self) -> None:
        valid = ["A", "B", "C", "D"]
        cases = [
            ("Đáp án: C. Xơ gan", ("C", "loose")),
            ("Đáp án: D. Cả ba phản ứng", ("D", "loose")),
            ("Đáp án: B. Sai", ("B", "loose")),
            ("Đáp án: (C) Xơ gan", ("C", "loose")),
            ("Đáp án: **C.** Xơ gan", ("C", "loose")),
            ("Vậy đáp án đúng là: A. Đ S Đ Đ S", ("A", "loose")),
            ("FINAL ANSWER: B. Metformin", ("B", "marker")),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(parse_mcq_answer(raw, valid_letters=valid), expected)

    def test_option_text_continuation_cot_and_multi_safety(self) -> None:
        valid = ["A", "B", "C", "D"]
        cases = [
            "Đáp án: A. sai vì bệnh nhân không sốt",
            "Đáp án: (B) không đúng vì thiếu dữ kiện",
            "Đáp án: B, C",
            "Đáp án: A, B, C, D",
            "FINAL ANSWER: A patient presents with fever",
            "Đáp án: Không có trong tài liệu",
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                self.assertEqual(
                    parse_mcq_answer(raw, valid_letters=valid),
                    (None, "parse_fail"),
                )


if __name__ == "__main__":
    unittest.main()
