import unittest

from inference.judges.judge_binary import parse_verdict


class ParseVerdictTests(unittest.TestCase):
    def test_valid_true(self):
        self.assertEqual(
            parse_verdict('{"correct": true, "reason": "matches"}'),
            (True, "matches"),
        )

    def test_valid_false(self):
        self.assertEqual(
            parse_verdict('{"correct": false, "reason": "differs"}'),
            (False, "differs"),
        )

    def test_invalid_latex_escape_preserves_explicit_false(self):
        verdict, reason = parse_verdict(
            '{"correct": false, "reason": "Not equal to \\(x\\)."}'
        )
        self.assertFalse(verdict)
        self.assertEqual(reason, "parsed-correct-field")

    def test_string_false_is_not_truthy(self):
        verdict, reason = parse_verdict('{"correct": "false"}')
        self.assertFalse(verdict)
        self.assertTrue(reason.startswith("unparsed:"))

    def test_loose_word_correct_is_not_accepted(self):
        verdict, reason = parse_verdict("The candidate is correct.")
        self.assertFalse(verdict)
        self.assertTrue(reason.startswith("unparsed:"))


if __name__ == "__main__":
    unittest.main()
