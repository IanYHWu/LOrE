from __future__ import annotations

import asyncio
import json
import unittest

from synthetic.phases.f0 import run_f0
from synthetic.phases.f2 import run_f2
from synthetic.schema import (
    CandidateType,
    DirectionCandidate,
    F1Record,
    LayerAssessment,
    RecordKey,
)


class Result:
    def __init__(self, payload):
        self.text = payload if isinstance(payload, str) else json.dumps(payload)
        self.parsed = None
        self.provider = "fake"
        self.model = "fake-model"
        self.attempts = 1
        self.ok = True
        self.error = None


class Router:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    async def generate(self, route, messages, **kwargs):
        self.calls.append((route, messages, kwargs))
        return Result(self.payload)


class F0F2Tests(unittest.TestCase):
    def test_f0_validates_checklist_and_preserves_metadata(self):
        router = Router(
            {
                "validity": "valid",
                "validity_issues": [],
                "checklist": [
                    {
                        "item_id": "k1",
                        "obligation": "Prove X",
                        "importance": "required",
                        "acceptable_evidence": [],
                        "verification_needed": True,
                    }
                ],
            }
        )
        record = asyncio.run(
            run_f0(
                router,
                key=RecordKey("p", "f0"),
                problem="P",
                rubric="SECRET_RUBRIC_CONTENT",
            )
        )
        self.assertEqual(record.validity.value, "valid")
        self.assertEqual(record.model.model, "fake-model")
        self.assertIn("SECRET_RUBRIC_CONTENT", router.calls[0][1][0]["content"])

    def test_f2_pass_first_ranking_hides_guided_provenance(self):
        candidates = [
            DirectionCandidate(
                candidate_id=value,
                direction=value.upper(),
                candidate_type=CandidateType.EXPLORE,
                target="t",
                why_valuable="v",
                guided=value == "c2",
                source_item_id="SECRET_TEACHER_ITEM" if value == "c2" else None,
            )
            for value in ("c1", "c2")
        ]
        f1 = F1Record(RecordKey("p", "t"), "P", "F", LayerAssessment(), candidates)
        router = Router(
            {
                "assessments": [
                    {
                        "candidate_id": "c2",
                        "decision": "pass",
                        "rank": 1,
                        "overlaps_with": [],
                        "expected_information_value": "high",
                        "critique": "useful",
                        "reasoning": "adds information",
                    },
                    {
                        "candidate_id": "c1",
                        "decision": "fail",
                        "rank": 2,
                        "overlaps_with": ["c2"],
                        "expected_information_value": "low",
                        "critique": "overlaps",
                        "reasoning": "repeats c2",
                    },
                ]
            }
        )
        record = asyncio.run(
            run_f2(
                router,
                key=RecordKey("p", "t"),
                problem="P",
                frontier="F",
                direction_generation=f1,
            )
        )
        self.assertEqual(record.passing_ids(3), ["c2"])
        prompt = router.calls[0][1][0]["content"]
        self.assertNotIn("SECRET_TEACHER_ITEM", prompt)
        self.assertNotIn("source_item_id", prompt)
        self.assertNotIn('"guided"', prompt)

    def test_f2_cannot_pass_more_directions_than_execution_budget(self):
        candidates = [
            DirectionCandidate(
                candidate_id=value,
                direction=value.upper(),
                candidate_type=CandidateType.EXPLORE,
                target="t",
                why_valuable="v",
            )
            for value in ("c1", "c2")
        ]
        f1 = F1Record(RecordKey("p", "t"), "P", "F", LayerAssessment(), candidates)
        router = Router(
            {
                "assessments": [
                    {
                        "candidate_id": value,
                        "decision": "pass",
                        "rank": rank,
                        "overlaps_with": [],
                        "expected_information_value": "high",
                        "critique": "useful",
                        "reasoning": "worth executing",
                    }
                    for rank, value in enumerate(("c1", "c2"), 1)
                ]
            }
        )
        record = asyncio.run(
            run_f2(
                router,
                key=RecordKey("p", "t"),
                problem="P",
                frontier="F",
                direction_generation=f1,
                max_selected=1,
            )
        )
        self.assertIsNotNone(record.parse_error)
        self.assertEqual(record.assessments, [])


if __name__ == "__main__":
    unittest.main()
