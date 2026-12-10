"""Tests for JSON escape repair and post-</think> object extraction."""

from __future__ import annotations

import unittest

from synthetic.parsing import extract_json


class JsonEscapeRepairTests(unittest.TestCase):
    def test_valid_escapes_and_properly_escaped_latex_survive(self) -> None:
        raw = '{"t": "quoted: \\"x\\"; slash: \\/; newline:\\nNext with \\\\gamma"}'
        got = extract_json(raw)["t"]
        self.assertEqual(got, 'quoted: "x"; slash: /; newline:\nNext with \\gamma')

    def test_unescaped_latex_is_repaired_while_preserving_newlines(self) -> None:
        raw = r'preface ```json' + "\n" + r'{"t": "first.\nSecond uses \gamma + \theta"}' + "\n```"
        got = extract_json(raw)["t"]
        self.assertEqual(got, "first.\nSecond uses \\gamma + \\theta")

    def test_ambiguous_latex_commands_are_repaired(self) -> None:
        raw = (
            r'{"t": "use \beta, \theta, \frac{1}{2}, \tfrac{1}{3}, '
            r'\because, \nexists, \newcommand{\x}{y}, \noindent, \fbox{x}, and \rho"}'
        )
        got = extract_json(raw)["t"]
        self.assertEqual(
            got,
            (
                r"use \beta, \theta, \frac{1}{2}, \tfrac{1}{3}, "
                r"\because, \nexists, \newcommand{\x}{y}, \noindent, \fbox{x}, and \rho"
            ),
        )
        self.assertNotRegex(got, r"[\b\f\t\r]")

    def test_unknown_ambiguous_control_word_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_json(r'{"t": "an unknown command: \testcommand{x}"}')

    def test_decoded_control_character_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_json('{"t": "ordinary\\tindent"}')

    def test_newline_before_lowercase_word_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            extract_json('{"a": "line one\\nqueries follow"}')

    def test_unicode_newline_before_lowercase_word_is_unambiguous(self) -> None:
        self.assertEqual(
            extract_json('{"a": "line one\\u000aqueries follow"}')["a"],
            "line one\nqueries follow",
        )


class ThinkDraftTests(unittest.TestCase):
    def test_answer_wins_over_draft_in_reasoning(self) -> None:
        raw = (
            '<think>\nPlan: {"stocktake": "TODO"} then expand.\n</think>\n'
            '{"stocktake": "' + "word " * 120 + '"}'
        )
        got = extract_json(raw)
        self.assertEqual(len(str(got["stocktake"]).split()), 120)

    def test_falls_back_when_answer_has_no_json(self) -> None:
        raw = '<think>\n{"a": 2}\n</think>\nno json in the answer'
        self.assertEqual(extract_json(raw), {"a": 2})

    def test_malformed_answer_does_not_fall_back_to_reasoning_draft(self) -> None:
        raw = (
            '<think>{"stocktake": "schema-valid draft"}</think>'
            '{"stocktake": "truncated final answer"'
        )
        with self.assertRaises(ValueError):
            extract_json(raw)


if __name__ == "__main__":
    unittest.main()
