from __future__ import annotations

import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from synthetic.assemble import BuildPolicy, build_dataset
from synthetic.clients import AsyncModelRouter
from synthetic.config import ModelRoute, RunConfig
from synthetic.pipeline import (
    BUDGETED_EXPLORATION_CONTEXT,
    PipelineRunner,
)
from synthetic.schema import ProblemRecord


def canonical_test_routes(*, retries: int = 3) -> dict[str, ModelRoute]:
    return {
        "terra_high": ModelRoute("openai", "terra-test", retries=retries),
        "luna_high": ModelRoute("openai", "luna-test", retries=retries),
        "luna_xhigh": ModelRoute(
            "openai", "luna-test", reasoning_effort="xhigh", retries=retries
        ),
        "deepseek_high": ModelRoute(
            "deepseek",
            "deepseek-test",
            endpoint="http://localhost:1/v1",
            retries=retries,
        ),
    }


class ScriptedTransport:
    def __init__(self):
        self.calls: list[str] = []
        self.prompts: dict[str, list[str]] = {}
        self.seeds: dict[str, list[int | None]] = {}

    async def __call__(self, **request):
        phase = request["phase"]
        self.calls.append(phase)
        self.seeds.setdefault(phase, []).append(request.get("seed"))
        self.prompts.setdefault(phase, []).append(request["messages"][0]["content"])
        if phase == "f0":
            return json.dumps(
                {
                    "validity": "valid",
                    "validity_issues": [],
                    "checklist": [
                        {
                            "item_id": "k1",
                            "obligation": "derive and check the answer",
                            "importance": "required",
                            "acceptable_evidence": ["a derivation and check"],
                            "verification_needed": True,
                        }
                    ],
                }
            )
        if phase == "f1":
            return json.dumps(
                {
                    "assessment": {
                        "last_layer_assessment": [],
                        "current_strategies": [],
                        "open_questions_and_unknowns": ["answer"],
                        "claims_needing_verification": ["answer"],
                    },
                    "candidates": [
                        {
                            "candidate_id": "c1",
                            "direction": "Derive and independently verify the answer.",
                            "candidate_type": "verify",
                            "target": "answer",
                            "why_valuable": "closes the problem",
                        }
                    ],
                }
            )
        if phase == "f2":
            return json.dumps(
                {
                    "assessments": [
                        {
                            "candidate_id": "c1",
                            "decision": "pass",
                            "rank": 1,
                            "expected_information_value": "high",
                            "overlaps_with": [],
                            "critique": "direct and distinct",
                            "reasoning": "direct and useful",
                        }
                    ]
                }
            )
        if phase == "f3":
            return "<think>private execution</think>\nA derivation establishes 2 and checks it independently."
        if phase == "f4":
            return json.dumps(
                {
                    "reviews": [
                        {
                            "candidate_id": "c1",
                            "retain": True,
                            "usable": True,
                            "faithful": True,
                            "obvious_flaw": False,
                            "contribution": "new_information",
                            "redundancy_cause": None,
                            "forward_rejection_supported": False,
                            "forward_rejection_reason": None,
                            "detailed_summary": "Derived the answer as 2.",
                            "rationale": "The derivation is direct.",
                            "core_result": "The answer is 2.",
                        }
                    ]
                }
            )
        if phase in {"f5", "f5_confirm"}:
            return json.dumps(
                {
                    "checklist": [
                        {
                            "item_id": "k1",
                            "status": "present",
                            "supporting_exploration_ids": ["0a"],
                            "adequately_verified": True,
                            "explanation": "derived and checked",
                        }
                    ],
                    "major_unverified_claims": [],
                    "decision": "terminate",
                    "reason": "complete and checked",
                    "priority_item_id": None,
                }
            )
        if phase == "final_answer":
            return "<think>combine retained work</think>\nThe answer is 2, by the derivation."
        if phase == "final_judge":
            return "Correct and complete.\n<max_score>1</max_score>\n<final_score>1</final_score>"
        if phase == "mr_stocktake":
            return json.dumps(
                {
                    "stocktake": " ".join(
                        [
                            "The current state still lacks the requested derivation, while the visible facts identify the exact claim that must be established and independently checked before a complete answer is possible."
                        ]
                        * 7
                    )
                }
            )
        if phase == "mr_deliberation":
            candidate_ids = re.findall(
                r'"candidate_id":\s*"([^"]+)"',
                request["messages"][0]["content"],
            )
            candidate_id = candidate_ids[-1] if candidate_ids else "c1"
            disposition_match = re.search(
                r"<required_disposition>\s*(selected|rejected)",
                request["messages"][0]["content"],
            )
            disposition = (
                disposition_match.group(1) if disposition_match else "selected"
            )
            return json.dumps(
                {
                    "continuation": " ".join(
                        [
                            "The proposed route directly targets that unresolved claim, uses a concrete derivation rather than a cosmetic reframing, and includes an independent verification whose success or failure will materially clarify the solution, so I will commit to this direction."
                        ]
                        * 7
                    ),
                    "candidate_id": candidate_id,
                    "disposition": disposition,
                }
            )
        if phase == "termination_cot":
            # Long enough to clear the termination-CoT length floor, which
            # exists so a placeholder such as "..." cannot assemble into a
            # syntactically valid but contentless termination target.
            return json.dumps(
                {
                    "cot": (
                        "The retained derivation establishes the value and the "
                        "independent check supports its load-bearing claim. "
                        "Taken together the two retained explorations cover the "
                        "whole statement: the first fixes the construction and "
                        "the second confirms the step that carried the most "
                        "risk, so the remaining uncertainty is small. The "
                        "routes that failed did so for reasons that do not "
                        "leave a gap in the argument, since each was an "
                        "alternative path to a fact already obtained by other "
                        "means. Nothing still open would change the shape of "
                        "the final write-up, and every quantity needed for it "
                        "is already present on the frontier with an "
                        "accompanying justification, so further exploration "
                        "now has clearly low expected value compared with "
                        "assembling the answer from what is established."
                    ),
                    "rationale": (
                        "The evidence is sufficient and the load-bearing steps "
                        "have been checked, so it is time to stop exploring "
                        "and write up the complete answer from what we have."
                    ),
                }
            )
        raise AssertionError(f"unexpected phase {phase}")


class GuidedTransport(ScriptedTransport):
    guided_candidate_id: str = ""

    async def __call__(self, **request):
        phase = request["phase"]
        if phase == "f1":
            self.calls.append(phase)
            return json.dumps(
                {
                    "assessment": {
                        "last_layer_assessment": ["no useful visible route"],
                        "current_strategies": [],
                        "open_questions_and_unknowns": ["answer"],
                        "claims_needing_verification": [],
                    },
                    "candidates": [],
                }
            )
        if phase == "f2":
            self.calls.append(phase)
            prompt = request["messages"][0]["content"]
            self.prompts.setdefault(phase, []).append(prompt)
            assessments = []
            candidate_ids = re.findall(r'"candidate_id":\s*"([^"]+)"', prompt)
            if candidate_ids:
                self.guided_candidate_id = candidate_ids[-1]
                assessments = [
                    {
                        "candidate_id": self.guided_candidate_id,
                        "decision": "pass",
                        "rank": 1,
                        "overlaps_with": [],
                        "expected_information_value": "high",
                        "critique": "targeted recovery",
                        "reasoning": "closes the known gap",
                    }
                ]
            return json.dumps({"assessments": assessments})
        if phase == "guided":
            self.calls.append(phase)
            self.prompts.setdefault(phase, []).append(request["messages"][0]["content"])
            return json.dumps(
                {
                    "direction": "Derive and check the required answer directly.",
                    "candidate_type": "verify",
                    "target": "answer",
                    "rationale": "closes the remaining gap",
                }
            )
        if phase == "f3":
            self.calls.append(phase)
            return "<think>private execution</think>\nThe answer is 2 and the check succeeds."
        if phase == "f4":
            self.calls.append(phase)
            return json.dumps(
                {
                    "reviews": [
                        {
                            "candidate_id": self.guided_candidate_id,
                            "retain": True,
                            "usable": True,
                            "faithful": True,
                            "obvious_flaw": False,
                            "contribution": "closes_gap",
                            "redundancy_cause": None,
                            "forward_rejection_supported": False,
                            "forward_rejection_reason": None,
                            "detailed_summary": "Derived and checked the answer.",
                            "rationale": "The direct derivation is valid.",
                            "core_result": "The answer is 2.",
                        }
                    ]
                }
            )
        if phase == "f5":
            self.calls.append(phase)
            done = "Core result: The answer is 2." in request["messages"][0]["content"]
            return json.dumps(
                {
                    "checklist": [
                        {
                            "item_id": "k1",
                            "status": "present" if done else "missing",
                            "supporting_exploration_ids": ["1a"] if done else [],
                            "adequately_verified": done,
                            "explanation": "done" if done else "missing",
                        }
                    ],
                    "major_unverified_claims": [],
                    "decision": "terminate" if done else "continue",
                    "reason": "complete" if done else "answer is missing",
                    "priority_item_id": None if done else "k1",
                }
            )
        return await super().__call__(**request)


class RetryingGuidedTransport(GuidedTransport):
    guided_assessments = 0

    async def __call__(self, **request):
        if request["phase"] == "f2":
            phase = request["phase"]
            self.calls.append(phase)
            prompt = request["messages"][0]["content"]
            self.prompts.setdefault(phase, []).append(prompt)
            candidate_ids = re.findall(r'"candidate_id":\s*"([^"]+)"', prompt)
            self.guided_candidate_id = candidate_ids[-1]
            self.guided_assessments += 1
            passes = self.guided_assessments > 1
            return json.dumps(
                {
                    "assessments": [
                        {
                            "candidate_id": self.guided_candidate_id,
                            "decision": "pass" if passes else "fail",
                            "rank": 1,
                            "overlaps_with": [],
                            "expected_information_value": ("high" if passes else "low"),
                            "critique": (
                                "now targets the gap"
                                if passes
                                else "the rescue merely repeats the prior derivation"
                            ),
                            "reasoning": (
                                "useful correction"
                                if passes
                                else "it provides no independent check"
                            ),
                        }
                    ]
                }
            )
        return await super().__call__(**request)


class CappedTransport(ScriptedTransport):
    async def __call__(self, **request):
        if request["phase"] == "f5":
            phase = request["phase"]
            self.calls.append(phase)
            self.seeds.setdefault(phase, []).append(request.get("seed"))
            self.prompts.setdefault(phase, []).append(request["messages"][0]["content"])
            return json.dumps(
                {
                    "checklist": [
                        {
                            "item_id": "k1",
                            "status": "present",
                            "supporting_exploration_ids": ["0a"],
                            "adequately_verified": True,
                            "explanation": (
                                "The visible result depends on a delicate claim "
                                "that still needs an independent check."
                            ),
                        }
                    ],
                    "major_unverified_claims": [
                        "A newly introduced load-bearing claim remains unchecked."
                    ],
                    "decision": "continue",
                    "reason": "Verify the new load-bearing claim.",
                    "priority_item_id": "k1",
                }
            )
        return await super().__call__(**request)


class LatestDecisionTransport(ScriptedTransport):
    """Terminate, reverse to continue, then terminate on the third layer."""

    async def __call__(self, **request):
        phase = request["phase"]
        if phase == "f5":
            self.calls.append(phase)
            self.seeds.setdefault(phase, []).append(request.get("seed"))
            prompt = request["messages"][0]["content"]
            self.prompts.setdefault(phase, []).append(prompt)
            continue_now = "Layer 1:" in prompt and "Layer 2:" not in prompt
            return json.dumps(
                {
                    "checklist": [
                        {
                            "item_id": "k1",
                            "status": "present",
                            "supporting_exploration_ids": ["0a"],
                            "adequately_verified": not continue_now,
                            "explanation": (
                                "A fresh claim now needs checking."
                                if continue_now
                                else "The derivation and later check are sufficient."
                            ),
                        }
                    ],
                    "major_unverified_claims": (
                        ["The latest exploration introduced a fresh fragile claim."]
                        if continue_now
                        else []
                    ),
                    "decision": "continue" if continue_now else "terminate",
                    "reason": (
                        "Check the newly introduced claim."
                        if continue_now
                        else "The current frontier is sufficient."
                    ),
                    "priority_item_id": "k1" if continue_now else None,
                }
            )
        return await super().__call__(**request)


class NoDirectionsAfterDeferredStopTransport(ScriptedTransport):
    """Exhaust useful unguided work after one provisional early stop."""

    async def __call__(self, **request):
        if (
            request["phase"] == "f1"
            and BUDGETED_EXPLORATION_CONTEXT in request["messages"][0]["content"]
        ):
            phase = request["phase"]
            self.calls.append(phase)
            self.seeds.setdefault(phase, []).append(request.get("seed"))
            self.prompts.setdefault(phase, []).append(request["messages"][0]["content"])
            return json.dumps(
                {
                    "assessment": {
                        "last_layer_assessment": ["The solution appears complete."],
                        "current_strategies": ["No useful extension remains."],
                        "open_questions_and_unknowns": [],
                        "claims_needing_verification": [],
                    },
                    "candidates": [],
                }
            )
        return await super().__call__(**request)


class FirstExecutionPurgedTransport(ScriptedTransport):
    purge_call: int | None = 1

    def __init__(self):
        super().__init__()
        self.f4_calls = 0

    async def __call__(self, **request):
        if request["phase"] == "f4":
            self.f4_calls += 1
            if self.purge_call is None or self.f4_calls == self.purge_call:
                phase = request["phase"]
                self.calls.append(phase)
                self.seeds.setdefault(phase, []).append(request.get("seed"))
                self.prompts.setdefault(phase, []).append(
                    request["messages"][0]["content"]
                )
                return json.dumps(
                    {
                        "reviews": [
                            {
                                "candidate_id": "c1",
                                "retain": False,
                                "usable": True,
                                "faithful": True,
                                "obvious_flaw": False,
                                "contribution": "no_result",
                                "redundancy_cause": None,
                                "forward_rejection_supported": False,
                                "forward_rejection_reason": None,
                                "detailed_summary": "The attempt did not resolve the claim.",
                                "rationale": "No conclusion was established.",
                                "core_result": "No result.",
                            }
                        ]
                    }
                )
        return await super().__call__(**request)


class F1FailureTransport(ScriptedTransport):
    async def __call__(self, **request):
        if request["phase"] == "f1":
            phase = request["phase"]
            self.calls.append(phase)
            self.seeds.setdefault(phase, []).append(request.get("seed"))
            return "not structured JSON"
        return await super().__call__(**request)


class InvalidF0Transport(ScriptedTransport):
    async def __call__(self, **request):
        if request["phase"] == "f0":
            phase = request["phase"]
            self.calls.append(phase)
            self.seeds.setdefault(phase, []).append(request.get("seed"))
            return json.dumps(
                {
                    "validity": "invalid",
                    "validity_issues": ["rubric is inconsistent"],
                    "checklist": [],
                }
            )
        return await super().__call__(**request)


class PipelineIntegrationTests(unittest.TestCase):
    def test_termination_synthesis_version_invalidates_resume_cache(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-cache-version-") as temp:
            config = RunConfig(
                out_dir=temp,
                routes=canonical_test_routes(),
                min_layers=1,
                max_steps=2,
                guided_max_steps=1,
            )
            transport = ScriptedTransport()
            runner = PipelineRunner(
                config,
                AsyncModelRouter(
                    config, transports={"openai": transport, "deepseek": transport}
                ),
            )
            problems = [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
            asyncio.run(runner.run(problems))
            initial_calls = transport.calls.count("termination_cot")
            asyncio.run(runner.run(problems))
            self.assertEqual(transport.calls.count("termination_cot"), initial_calls)
            with patch(
                "synthetic.pipeline.TERMINATION_SYNTHESIS_VERSION",
                "termination_target.cache-regression",
            ):
                asyncio.run(runner.run(problems))
            self.assertEqual(
                transport.calls.count("termination_cot"), initial_calls + 1
            )

    def test_full_collection_deferred_targets_and_assembly(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-test-") as temp:
            routes = canonical_test_routes()
            config = RunConfig(
                out_dir=temp,
                routes=routes,
                min_layers=1,
                max_steps=2,
                guided_max_steps=1,
            )
            transport = ScriptedTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            traces = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )
            self.assertEqual(len(traces), 1)
            trace = traces[0]
            self.assertTrue(trace.outcome.terminated)
            self.assertEqual(len(trace.mr_targets), 1)
            self.assertIsNotNone(trace.termination_target)
            termination = trace.termination_target.assistant_target
            self.assertNotIn("<terminate", termination.lower())
            self.assertNotIn("<direction", termination.lower())
            self.assertIn("f5_confirm", transport.calls)
            self.assertNotIn(
                "Derived the answer as 2.", transport.prompts["mr_stocktake"][0]
            )
            self.assertNotIn(
                "Derived the answer as 2.", transport.prompts["mr_deliberation"][0]
            )

            output = Path(temp) / "sft.jsonl"
            stats, manifest = build_dataset(
                [temp], output, policy=BuildPolicy(min_score=0.75)
            )
            self.assertEqual(stats.included_trajectories, 1)
            self.assertEqual(
                stats.rows_by_type,
                {"mr": 1, "e": 1, "fa": 1, "termination": 1},
            )
            self.assertTrue(manifest.exists())
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(len(rows), 4)
            fa_row = next(row for row in rows if row["trace_type"] == "fa")
            self.assertEqual(
                fa_row["messages"][-1]["content"],
                "The answer is 2, by the derivation.",
            )
            self.assertNotIn("combine retained work", fa_row["messages"][-1]["content"])
            self.assertIsNotNone(transport.seeds["f4"][0])
            self.assertIsNotNone(transport.seeds["f5"][0])
            self.assertEqual(
                transport.seeds["f5_confirm"][0],
                transport.seeds["f5"][0] + 1,
            )

    def test_latest_f5_decision_overrides_deferred_termination_context(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-latest-f5-") as temp:
            config = RunConfig(
                out_dir=temp,
                routes=canonical_test_routes(),
                min_layers=3,
                max_steps=4,
                guided_max_steps=1,
            )
            transport = LatestDecisionTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            trace = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )[0]

            self.assertTrue(trace.outcome.terminated)
            self.assertEqual(trace.outcome.productive_layers, 3)
            self.assertFalse(trace.outcome.minimum_layers_waived)
            self.assertEqual(len(trace.layers), 3)
            self.assertTrue(trace.layers[0].termination_deferred)
            self.assertEqual(
                trace.layers[0].f5.decision.value,
                "terminate",
            )
            self.assertEqual(trace.layers[1].f5.decision.value, "continue")
            self.assertIn(
                BUDGETED_EXPLORATION_CONTEXT,
                transport.prompts["f1"][1],
            )
            self.assertNotIn(
                BUDGETED_EXPLORATION_CONTEXT,
                transport.prompts["f1"][2],
            )
            self.assertIn(
                BUDGETED_EXPLORATION_CONTEXT,
                transport.prompts["f2"][1],
            )
            self.assertNotIn(
                BUDGETED_EXPLORATION_CONTEXT,
                transport.prompts["f2"][2],
            )
            self.assertIn(
                BUDGETED_EXPLORATION_CONTEXT,
                transport.prompts["mr_stocktake"][1],
            )
            self.assertNotIn(
                BUDGETED_EXPLORATION_CONTEXT,
                transport.prompts["mr_stocktake"][2],
            )
            # Early provisional stops are not confirmed; the final actionable
            # stop is.
            self.assertEqual(transport.calls.count("f5_confirm"), 1)

    def test_no_directions_after_early_stop_waives_minimum(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-min-waiver-") as temp:
            config = RunConfig(
                out_dir=temp,
                routes=canonical_test_routes(),
                min_layers=3,
                max_steps=4,
                guided_max_steps=1,
            )
            transport = NoDirectionsAfterDeferredStopTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            trace = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )[0]

            self.assertTrue(trace.outcome.terminated)
            self.assertEqual(trace.outcome.productive_layers, 1)
            self.assertTrue(trace.outcome.minimum_layers_waived)
            self.assertEqual(
                trace.outcome.minimum_waiver_reason,
                "no_passing_directions_after_confirmed_termination",
            )
            self.assertEqual(len(trace.layers), 1)
            self.assertTrue(trace.layers[0].termination_deferred)
            self.assertEqual(transport.calls.count("f5_confirm"), 1)
            self.assertNotIn("guided", transport.calls)

    def test_purged_execution_does_not_count_toward_minimum(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-productive-") as temp:
            config = RunConfig(
                out_dir=temp,
                routes=canonical_test_routes(),
                min_layers=2,
                max_steps=2,
                guided_max_steps=1,
            )
            transport = FirstExecutionPurgedTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            trace = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )[0]

            self.assertTrue(trace.outcome.terminated)
            self.assertEqual(len(trace.layers), 3)
            self.assertEqual(trace.outcome.productive_layers, 2)
            self.assertFalse(trace.layers[0].productive)
            self.assertTrue(trace.layers[0].termination_deferred)
            self.assertTrue(trace.layers[1].productive)
            self.assertTrue(trace.layers[2].productive)
            self.assertEqual(len(trace.mr_targets), 2)
            self.assertEqual(transport.calls.count("f5_confirm"), 1)

    def test_no_passing_direction_enters_one_item_guided_mode(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-guided-") as temp:
            routes = canonical_test_routes()
            config = RunConfig(
                out_dir=temp,
                routes=routes,
                min_layers=3,
                max_steps=3,
                guided_max_steps=2,
            )
            transport = GuidedTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            trace = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )[0]
            self.assertTrue(trace.outcome.terminated)
            self.assertTrue(trace.outcome.guided)
            self.assertTrue(trace.outcome.minimum_layers_waived)
            self.assertEqual(
                trace.outcome.minimum_waiver_reason,
                "no_passing_directions_after_confirmed_termination",
            )
            self.assertEqual(len(trace.layers), 1)
            self.assertTrue(trace.layers[0].guided)
            self.assertEqual(trace.layers[0].unguided_f1.candidates, [])
            self.assertEqual(len(trace.layers[0].f1.candidates), 1)
            self.assertTrue(trace.layers[0].f1.candidates[0].guided)
            self.assertLess(
                transport.calls.index("f5"), transport.calls.index("guided")
            )
            f2_prompt = transport.prompts["f2"][0]
            mr_prompt = transport.prompts["mr_deliberation"][0]
            for forbidden in (
                '"guided": true',
                "source_item_id",
                "Teacher-selected",
                "guided-k1",
            ):
                self.assertNotIn(forbidden, f2_prompt)
                self.assertNotIn(forbidden, mr_prompt)

    def test_failed_guided_pool_refreshes_f5_and_passes_rejection_feedback(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-guided-retry-") as temp:
            config = RunConfig(
                out_dir=temp,
                routes=canonical_test_routes(),
                min_layers=1,
                max_steps=1,
                guided_max_steps=3,
            )
            transport = RetryingGuidedTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            trace = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )[0]
            self.assertTrue(trace.outcome.terminated)
            self.assertEqual(len(transport.prompts["guided"]), 2)
            self.assertNotIn("rescue merely repeats", transport.prompts["guided"][0])
            self.assertIn("rescue merely repeats", transport.prompts["guided"][1])
            # One initial diagnosis, one refreshed diagnosis under the next
            # layer key, and one final assessment after successful execution.
            # The unchanged-frontier check immediately after F2 rejection is
            # correctly served from the F5 cache.
            self.assertGreaterEqual(transport.calls.count("f5"), 3)

    def test_clean_capped_incomplete_is_synthesized_and_can_be_assembled(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-capped-") as temp:
            routes = canonical_test_routes(retries=0)
            config = RunConfig(
                out_dir=temp,
                routes=routes,
                min_layers=1,
                max_steps=1,
                guided_max_steps=0,
                require_termination_for_sft=False,
            )
            transport = CappedTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            trace = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )[0]
            self.assertFalse(trace.outcome.terminated)
            self.assertEqual(trace.outcome.excluded_reason, "guided_step_cap")
            self.assertEqual(len(trace.mr_targets), 1)
            output = Path(temp) / "incomplete-sft.jsonl"
            stats, _ = build_dataset(
                [temp],
                output,
                policy=BuildPolicy(min_score=0.75, require_termination=False),
            )
            self.assertEqual(stats.included_trajectories, 1)
            self.assertEqual(stats.rows_by_type, {"mr": 1, "e": 1, "fa": 1})

    def test_allow_incomplete_still_rejects_generation_failures(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-failure-") as temp:
            routes = canonical_test_routes(retries=0)
            config = RunConfig(
                out_dir=temp,
                routes=routes,
                min_layers=1,
                require_termination_for_sft=False,
            )
            transport = F1FailureTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            trace = asyncio.run(
                PipelineRunner(config, router).run(
                    [ProblemRecord("p1", "What is 1+1?", "One point for 2.")]
                )
            )[0]
            self.assertEqual(trace.outcome.excluded_reason, "f1_generation_failed")
            output = Path(temp) / "failure-sft.jsonl"
            stats, _ = build_dataset(
                [temp],
                output,
                policy=BuildPolicy(min_score=0.75, require_termination=False),
            )
            self.assertEqual(stats.included_trajectories, 0)
            self.assertEqual(stats.exclusions["outcome_f1_generation_failed"], 1)

    def test_latest_collection_state_suppresses_removed_and_invalid_problems(self):
        with tempfile.TemporaryDirectory(prefix="midtrain-v4-resume-") as temp:
            routes = canonical_test_routes(retries=0)
            config = RunConfig(out_dir=temp, routes=routes, min_layers=1)
            transport = ScriptedTransport()
            router = AsyncModelRouter(
                config, transports={"openai": transport, "deepseek": transport}
            )
            runner = PipelineRunner(config, router)
            asyncio.run(
                runner.run([ProblemRecord("p1", "What is 1+1?", "One point for 2.")])
            )

            asyncio.run(runner.run([]))
            removed_output = Path(temp) / "removed.jsonl"
            removed_stats, _ = build_dataset(
                [temp], removed_output, policy=BuildPolicy(min_score=0.75)
            )
            self.assertEqual(removed_stats.included_trajectories, 0)
            self.assertEqual(removed_stats.exclusions["not_in_active_input"], 1)

            invalid_transport = InvalidF0Transport()
            invalid_router = AsyncModelRouter(
                config,
                transports={"openai": invalid_transport, "deepseek": invalid_transport},
            )
            asyncio.run(
                PipelineRunner(config, invalid_router).run(
                    [
                        ProblemRecord(
                            "p1",
                            "What is 1+1?",
                            "An inconsistent replacement rubric.",
                        )
                    ]
                )
            )
            invalid_output = Path(temp) / "invalid.jsonl"
            invalid_stats, _ = build_dataset(
                [temp], invalid_output, policy=BuildPolicy(min_score=0.75)
            )
            self.assertEqual(invalid_stats.included_trajectories, 0)
            self.assertGreaterEqual(invalid_stats.exclusions["f0_invalid"], 1)


if __name__ == "__main__":
    unittest.main()
