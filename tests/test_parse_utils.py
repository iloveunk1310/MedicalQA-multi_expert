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


if __name__ == "__main__":
    unittest.main()
