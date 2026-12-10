import unittest

from inference.judges.judge_extracted_answer import (
    build_correctness_prompt,
    build_recovery_prompt,
    extract_last_boxed,
    iter_responses,
    parse_correctness,
    parse_recovered_answer,
    post_think,
)


class PostThinkTests(unittest.TestCase):
    def test_requires_closing_marker(self):
        self.assertIsNone(post_think("reasoning only"))

    def test_uses_text_after_last_marker(self):
        self.assertEqual(post_think("a</think>b</think>  final  "), "final")

    def test_closed_marker_with_empty_tail(self):
        self.assertEqual(post_think("reasoning</think>   "), "")


class BoxedExtractionTests(unittest.TestCase):
    def assertBox(self, text, expected):
        self.assertEqual(extract_last_boxed(text), ("ok", expected))

    def test_simple(self):
        self.assertBox(r"Answer: \boxed{42}.", "42")

    def test_whitespace_and_multiline(self):
        self.assertBox("Answer: \\boxed  {\n x + y \n}", "x + y")

    def test_nested_latex_braces(self):
        self.assertBox(r"\boxed{\frac{1+\sqrt{5}}{2}}", r"\frac{1+\sqrt{5}}{2}")

    def test_escaped_set_braces(self):
        self.assertBox(r"\boxed{\{1,2,\{3\}\}}", r"\{1,2,\{3\}\}")

    def test_double_escaped_brace_is_structural(self):
        self.assertBox(r"\boxed{a\\{b}c}", r"a\\{b}c")

    def test_last_sequential_box_wins(self):
        self.assertBox(r"first \boxed{1}, correction \boxed{2}", "2")

    def test_last_textual_box_can_be_nested(self):
        self.assertBox(r"\boxed{1+\boxed{2}}", "2")

    def test_empty_box_is_valid(self):
        self.assertBox(r"\boxed{}", "")

    def test_command_boundary(self):
        self.assertEqual(extract_last_boxed(r"\boxedanswer{2}"), ("absent", None))

    def test_even_slash_run_is_not_box_command(self):
        self.assertEqual(extract_last_boxed(r"\\boxed{2}"), ("absent", None))

    def test_odd_slash_run_ends_in_box_command(self):
        self.assertBox(r"\\\boxed{2}", "2")

    def test_missing_open_brace_is_malformed(self):
        self.assertEqual(extract_last_boxed(r"answer \boxed 42"), ("malformed", None))

    def test_unclosed_box_is_malformed(self):
        self.assertEqual(extract_last_boxed(r"answer \boxed{42"), ("malformed", None))

    def test_malformed_last_box_does_not_fall_back(self):
        self.assertEqual(
            extract_last_boxed(r"old \boxed{1}; new \boxed{2"),
            ("malformed", None),
        )

    def test_plain_text_is_absent(self):
        self.assertEqual(extract_last_boxed("The answer is 42."), ("absent", None))


class JudgeReplyTests(unittest.TestCase):
    def test_recovery_string(self):
        self.assertEqual(parse_recovered_answer('{"answer":"  x^2  "}'), ("x^2", None))

    def test_recovery_null(self):
        self.assertEqual(parse_recovered_answer('{"answer":null}'), (None, None))

    def test_recovery_none_string_is_null(self):
        self.assertEqual(parse_recovered_answer('{"answer":"None"}'), (None, None))

    def test_recovery_fenced_json(self):
        self.assertEqual(
            parse_recovered_answer('```json\n{"answer":"7"}\n```'),
            ("7", None),
        )

    def test_recovery_recovers_invalid_latex_json_escape(self):
        self.assertEqual(
            parse_recovered_answer('{"answer":"\\frac{1}{2}"}'),
            (r"\frac{1}{2}", None),
        )

    def test_correctness_boolean_is_strict(self):
        self.assertEqual(parse_correctness('{"correct":false,"reason":"different"}'), (False, "different"))
        self.assertEqual(parse_correctness('{"correct":"false"}')[0], None)

    def test_correctness_recovers_invalid_latex_json_escape(self):
        raw = '{"correct":true,"reason":"Equivalent to \\(x+1\\)."}'
        self.assertEqual(parse_correctness(raw), (True, r"Equivalent to \(x+1\)."))

    def test_prompt_fill_uses_single_json_braces(self):
        recovery = build_recovery_prompt("response")
        correctness = build_correctness_prompt("gold", "candidate")
        self.assertIn('{"answer": null}', recovery)
        self.assertIn('{"correct": true or false', correctness)
        self.assertNotIn('{{', recovery + correctness)


class ResponseIterationTests(unittest.TestCase):
    def test_default_uses_only_deepest_final(self):
        row = {"finals": {"0": {"final_raw": "zero"},
                          "4": {"final_raw": "four"}}}
        self.assertEqual(list(iter_responses(row)), [(4, "four")])

    def test_all_depths_preserves_sorted_depths(self):
        row = {"finals": {"12": {"final_raw": "twelve"},
                          "0": {"final_raw": "zero"},
                          "2": {"final_answer": "two"}}}
        self.assertEqual(
            list(iter_responses(row, all_depths=True)),
            [(0, "zero"), (2, "two"), (12, "twelve")],
        )

    def test_all_depths_without_finals_yields_nothing(self):
        self.assertEqual(list(iter_responses({"finals": {}}, all_depths=True)), [])


if __name__ == "__main__":
    unittest.main()
