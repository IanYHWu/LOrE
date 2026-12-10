import json
import tempfile
import unittest
from pathlib import Path

from analysis.behavior.analyze_pathologies import (
    load_or_create_sample,
    validate_judgment,
)


class PathologyAnalysisTest(unittest.TestCase):
    def test_planning_only_clear_is_rejected(self) -> None:
        judgment = {
            "severity": "planning_only",
            "substantial_math": False,
            "new_results": [],
            "evidence": [],
            "back_generation": "clear",
            "back_generated_direction_labels": ["0a"],
            "reason": "test",
        }
        errors = validate_judgment(
            "mr_solving", judgment, {"emitted_direction_labels": ["0a"]}
        )
        self.assertIn("planning_only cannot have clear back_generation", errors)

    def test_reference_sample_can_exclude_a_missing_rollout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset.jsonl"
            rows = [
                {
                    "problem_id": "FOCS_2026:0001",
                    "sample_idx": 0,
                    "judgement": {"normalized_score": 0.5},
                    "n_layers_completed": 1,
                    "steps": [],
                },
                {
                    "problem_id": "STOC_2026:0167",
                    "sample_idx": 2,
                    "judgement": {"normalized_score": 0.0},
                    "n_layers_completed": 0,
                    "steps": [],
                },
            ]
            dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
            reference = root / "reference.json"
            reference.write_text(
                json.dumps(
                    {
                        "trajectories": [
                            {"problem_id": row["problem_id"], "sample_idx": row["sample_idx"]}
                            for row in rows
                        ]
                    }
                )
            )
            (root / "output").mkdir()

            sample = load_or_create_sample(
                dataset,
                root / "output",
                1,
                20260913,
                reference,
                {("STOC_2026:0167", 2)},
            )

            self.assertEqual(
                [(row["problem_id"], row["sample_idx"]) for row in sample],
                [("FOCS_2026:0001", 0)],
            )
            manifest = json.loads((root / "output" / "sample_manifest.json").read_text())
            self.assertEqual(
                manifest["excluded_keys"],
                [{"problem_id": "STOC_2026:0167", "sample_idx": 2}],
            )


if __name__ == "__main__":
    unittest.main()
