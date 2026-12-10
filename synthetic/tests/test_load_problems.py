from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from synthetic.run import load_problems


def _good(index: int) -> dict:
    return {
        "problem_id": f"P{index}",
        "problem": "Show that the covariance is bounded.",
        "rubric": "Awards a correct bound with justification.",
    }


def _write_jsonl(root: Path, rows: list[dict]) -> Path:
    path = root / "problems.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class LoadProblemsTests(unittest.TestCase):
    def test_malformed_rows_are_skipped_with_warning(self):
        with tempfile.TemporaryDirectory() as temp:
            path = _write_jsonl(
                Path(temp),
                [
                    _good(0),
                    {"problem_id": "BAD_RUBRIC", "problem": "p", "rubric": "  "},
                    {"problem_id": "BAD_PROB", "problem": "", "rubric": "r"},
                    _good(2),
                ],
            )
            err = io.StringIO()
            with redirect_stderr(err):
                rows = load_problems(path)
            self.assertEqual([r.problem_id for r in rows], ["P0", "P2"])
            self.assertIn("BAD_RUBRIC", err.getvalue())
            self.assertIn("empty rubric", err.getvalue())
            self.assertIn("BAD_PROB", err.getvalue())

    def test_wholly_unusable_file_raises(self):
        with tempfile.TemporaryDirectory() as temp:
            path = _write_jsonl(
                Path(temp), [{"problem_id": "BAD", "problem": "p", "rubric": ""}]
            )
            with redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
                load_problems(path)


if __name__ == "__main__":
    unittest.main()
