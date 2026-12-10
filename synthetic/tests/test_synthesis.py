from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from synthetic.schema import (
    CandidateAssessment,
    CandidateType,
    ContributionClass,
    DirectionCandidate,
    ExecutionReview,
    F1Record,
    F2Record,
    F4Record,
    LayerAssessment,
    PassFail,
    RecordKey,
)
from synthetic.structured import validate_schema
from synthetic.synthesis import (
    _STOCKTAKE_SCHEMA,
    _direction_plans,
    _validate_stocktake,
    _validate_termination_data,
    synthesize_mr_target,
)


@dataclass
class Result:
    parsed: dict
    text: str = ""
    error: str | None = None
    provider: str = "fake"
    model: str = "fake-model"
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.error is None


class Router:
    def __init__(self, results: list[Result]):
        self.results = list(results)
        self.prompts: list[str] = []

    async def generate(self, _route, messages, **_kwargs):
        self.prompts.append(messages[0]["content"])
        return self.results.pop(0)


def words(text: str, count: int) -> str:
    return " ".join([text] * count)


class SynthesisTests(unittest.TestCase):
    def test_mr_deliberation_continues_once_per_direction(self):
        key = RecordKey("p", "t", layer_idx=1)
        f1 = F1Record(
            key=key,
            problem="problem",
            frontier="frontier",
            assessment=LayerAssessment(
                last_layer_assessment=["A partial lemma is available."],
                current_strategies=["Develop the lemma."],
                open_questions_and_unknowns=["Can it close the main gap?"],
                claims_needing_verification=["The lemma's boundary case."],
            ),
            candidates=[
                DirectionCandidate(
                    "c1",
                    "Develop the partial lemma through the boundary case.",
                    CandidateType.DEVELOP,
                    "the main gap",
                    "It directly advances the strongest current route.",
                ),
                DirectionCandidate(
                    "c2",
                    "Rename the same lemma and recompute it in new notation.",
                    CandidateType.EXPLORE,
                    "the same lemma",
                    "A different notation might initially seem clarifying.",
                ),
            ],
        )
        f2 = F2Record(
            key=key,
            assessments=[
                CandidateAssessment(
                    "c1",
                    PassFail.PASS,
                    1,
                    expected_information_value="high",
                    critique="Concrete and useful.",
                    reasoning="F2_C1_ONLY_REASON",
                ),
                CandidateAssessment(
                    "c2",
                    PassFail.FAIL,
                    2,
                    overlaps_with=["c1"],
                    expected_information_value="low",
                    critique="Only a notational reframe.",
                    reasoning="F2_C2_ONLY_REASON",
                ),
            ],
        )
        f4 = F4Record(
            key=key,
            reviews=[
                ExecutionReview(
                    candidate_id="c1",
                    direction_idx=0,
                    usable=True,
                    faithful=True,
                    obvious_flaw=False,
                    contribution=ContributionClass.NEW_INFORMATION,
                    retain=True,
                )
            ],
        )
        stocktake = words("STOCKTAKE_MARKER current mathematical state", 30)
        first_fragment = words(
            "FIRST_FRAGMENT_MARKER we should develop this concrete route carefully",
            15,
        )
        second_fragment = words(
            "we could consider the reframe but it repeats the same mechanism so set it aside",
            12,
        )
        router = Router(
            [
                Result({"stocktake": stocktake}),
                Result(
                    {
                        "continuation": first_fragment,
                        "candidate_id": "c1",
                        "disposition": "selected",
                    }
                ),
                Result(
                    {
                        "continuation": second_fragment,
                        "candidate_id": "c2",
                        "disposition": "rejected",
                    }
                ),
            ]
        )

        record = asyncio.run(
            synthesize_mr_target(
                router,
                key=key,
                problem="problem",
                frontier_before="frontier",
                f1=f1,
                f2=f2,
                f4=f4,
                seed=10,
            )
        )

        self.assertIsNone(record.parse_error)
        self.assertEqual(len(router.prompts), 3)
        self.assertNotIn("FIRST_FRAGMENT_MARKER", router.prompts[1])
        self.assertIn("FIRST_FRAGMENT_MARKER", router.prompts[2])
        self.assertNotIn("F2_C1_ONLY_REASON", router.prompts[2])
        self.assertIn("F2_C2_ONLY_REASON", router.prompts[2])
        self.assertEqual(record.selected_candidate_ids, ["c1"])
        self.assertEqual(record.rejected_candidate_ids, ["c2"])
        self.assertEqual(len(record.direction_fragments), 2)
        self.assertIn(first_fragment, record.assistant_target)
        self.assertIn(second_fragment, record.assistant_target)
        self.assertIn(
            "<direction>\nDevelop the partial lemma through the boundary case.\n</direction>",
            record.assistant_target,
        )
        self.assertNotIn(
            "Rename the same lemma", record.assistant_target.split("</think>", 1)[1]
        )

    def test_stocktake_survives_an_unrequested_extra_field(self):
        payload = {
            "stocktake": " ".join(f"word{i}" for i in range(120)),
            "last_layer_notes": "an unrequested extra the model volunteered",
        }
        validate_schema(payload, _STOCKTAKE_SCHEMA)
        _validate_stocktake(payload)

    def test_termination_validation_enforces_length_floor(self):
        with self.assertRaises(ValueError):
            _validate_termination_data({"cot": "...", "rationale": "..."})
        _validate_termination_data(
            {
                "cot": " ".join(["establishes"] * 90),
                "rationale": " ".join(["sufficient"] * 20),
            }
        )


class FragmentDropTests(unittest.TestCase):
    def _layer(self, c2_decision: PassFail):
        key = RecordKey("p", "t", layer_idx=1)
        f1 = F1Record(
            key=key,
            problem="problem",
            frontier="frontier",
            assessment=LayerAssessment(["a"], ["b"], ["c"], ["d"]),
            candidates=[
                DirectionCandidate(
                    "c1",
                    "Bound the witness rank directly.",
                    CandidateType.DEVELOP,
                    "gap",
                    "advances the route",
                ),
                DirectionCandidate(
                    "c2",
                    "Recompute the same lemma in new notation.",
                    CandidateType.EXPLORE,
                    "same lemma",
                    "looks clarifying",
                ),
            ],
        )
        f2 = F2Record(
            key=key,
            assessments=[
                CandidateAssessment(
                    "c1", PassFail.PASS, 1, critique="useful", reasoning="r1"
                ),
                CandidateAssessment(
                    "c2", c2_decision, 2, critique="reframe", reasoning="r2"
                ),
            ],
        )
        f4 = F4Record(
            key=key,
            reviews=[
                ExecutionReview(
                    "c1", 0, True, True, False, ContributionClass.NEW_INFORMATION, True
                )
            ],
        )
        return key, f1, f2, f4

    def _run(self, results, c2_decision=PassFail.FAIL):
        key, f1, f2, f4 = self._layer(c2_decision)
        stocktake, fragments = results[0], list(results[1:])
        by_candidate = {}
        for index, result in enumerate(fragments):
            parsed = result.parsed or {}
            cid = parsed.get("candidate_id") or f"c{index + 1}"
            by_candidate[cid] = result

        class KeyedRouter(Router):
            async def generate(self, route, messages, **kwargs):
                prompt = messages[0]["content"]
                self.prompts.append(prompt)
                if not self.served_stocktake:
                    self.served_stocktake = True
                    return stocktake
                for cid, result in by_candidate.items():
                    if f'"candidate_id": "{cid}"' in prompt:
                        return result
                raise AssertionError("no fragment result for this prompt")

        router = KeyedRouter([])
        router.served_stocktake = False
        return asyncio.run(
            synthesize_mr_target(
                router,
                key=key,
                problem="problem",
                frontier_before="frontier",
                f1=f1,
                f2=f2,
                f4=f4,
                seed=1,
            )
        )

    def test_failing_rejected_candidate_is_dropped_not_fatal(self) -> None:
        record = self._run(
            [
                Result({"stocktake": words("state", 100)}),
                Result(
                    {
                        "continuation": words("weigh", 100),
                        "candidate_id": "c1",
                        "disposition": "selected",
                    }
                ),
                Result({}, text="unusable", error="schema failure"),  # c2, rejected
            ]
        )
        self.assertIsNone(record.parse_error)
        self.assertEqual(record.dropped_candidate_ids, ["c2"])
        self.assertEqual(record.selected_candidate_ids, ["c1"])
        self.assertEqual(record.rejected_candidate_ids, [])
        self.assertTrue(record.assistant_target)
        self.assertNotIn("c2", record.assistant_target)
        self.assertEqual(record.failure_raw_output, "unusable")

    def test_failing_selected_candidate_still_fails_the_layer(self) -> None:
        record = self._run(
            [
                Result({"stocktake": words("state", 100)}),
                Result({}, text="unusable", error="schema failure"),  # c1, selected
                Result(
                    {
                        "continuation": words("weigh", 100),
                        "candidate_id": "c2",
                        "disposition": "selected",
                    }
                ),
            ],
            c2_decision=PassFail.PASS,
        )
        self.assertIsNotNone(record.parse_error)
        self.assertEqual(record.assistant_target, "")
        self.assertEqual(record.dropped_candidate_ids, [])

    def test_successful_synthesis_keeps_the_model_reasoning(self) -> None:
        record = self._run(
            [
                Result(
                    {"stocktake": words("state", 100)},
                    text="<think>\nSTOCKTAKE TRACE\n</think>\n{}",
                ),
                Result(
                    {
                        "continuation": words("weigh", 100),
                        "candidate_id": "c1",
                        "disposition": "selected",
                    },
                    text="<think>\nFRAGMENT TRACE\n</think>\n{}",
                ),
                Result({}, text="unusable", error="schema failure"),  # c2, rejected
            ]
        )
        self.assertIsNone(record.parse_error)
        self.assertIn("STOCKTAKE TRACE", record.stocktake_raw_output)
        self.assertEqual(len(record.deliberation_raw_outputs), 2)
        self.assertIn("FRAGMENT TRACE", record.deliberation_raw_outputs[0])
        self.assertNotIn("STOCKTAKE TRACE", record.stocktake)
        self.assertNotIn("FRAGMENT TRACE", record.deliberation)

    def test_deliberation_follows_f1_order_not_the_decision(self) -> None:
        key, f1, f2, f4 = self._layer(PassFail.PASS)
        f2.assessments[0].decision = PassFail.FAIL
        f2.assessments[1].decision = PassFail.PASS
        plans = _direction_plans(f1, f2, f4)
        self.assertEqual([p["candidate"].candidate_id for p in plans], ["c1", "c2"])
        self.assertEqual([p["disposition"] for p in plans], ["rejected", "selected"])

    def test_failure_raw_uses_the_failed_attempt_text(self) -> None:
        class Failed:
            parsed = None
            text = ""
            failed_text = "WHAT THE MODEL ACTUALLY RETURNED"
            error = "schema failure"
            provider = "fake"
            model = "fake-model"
            attempts = 4
            ok = False

        key, f1, f2, f4 = self._layer(PassFail.FAIL)
        record = asyncio.run(
            synthesize_mr_target(
                Router([Failed()]),
                key=key,
                problem="p",
                frontier_before="f",
                f1=f1,
                f2=f2,
                f4=f4,
                seed=1,
            )
        )
        self.assertIsNotNone(record.parse_error)
        self.assertEqual(record.failure_raw_output, "WHAT THE MODEL ACTUALLY RETURNED")


if __name__ == "__main__":
    unittest.main()
