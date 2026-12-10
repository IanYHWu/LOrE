from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from synthetic.config import DEFAULT_PHASE_ROUTES, ModelRoute, RunConfig
from synthetic.parsing import stable_hash
from synthetic.phases.f3 import ExecutionRequest, execute_directions
from synthetic.phases.f4 import _coerce_payload, _validate_payload, review_executions
from synthetic.phases.f5 import assess_termination
from synthetic.phases.final_answer import (
    generate_final_answer,
    judge_final_answer,
    normalized_score,
)
from synthetic.phases.guided import generate_guided_direction
from synthetic.pipeline import PipelineRunner
from synthetic.run import build_resume_plan
from synthetic.schema import (
    ChecklistAssessment,
    ChecklistItem,
    ChecklistStatus,
    F0Record,
    F5Record,
    ProblemRecord,
    RecordKey,
    TerminationDecision,
    Validity,
)


@dataclass
class FakeResult:
    text: str = ""
    parsed: object | None = None
    error: str | None = None
    provider: str = "fake"
    model: str = "fake-model"
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.error is None


class FakeRouter:
    def __init__(self, results: list[FakeResult], *, delay: float = 0.0):
        self.results = list(results)
        self.delay = delay
        self.calls: list[tuple[str, str, int | None]] = []
        self.active = 0
        self.max_active = 0

    async def generate(self, route, messages, *, seed=None, **_kwargs):
        self.calls.append((route, messages[0]["content"], seed))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.delay:
            await asyncio.sleep(self.delay)
        result = self.results.pop(0)
        self.active -= 1
        return result


def _key(layer=1, direction=-1, sample=0):
    return RecordKey(
        problem_id="p",
        trajectory_id="t",
        layer_idx=layer,
        direction_idx=direction,
        sample_idx=sample,
    )


def _f0_record():
    return F0Record(
        key=_key(0),
        problem="problem",
        rubric="rubric",
        validity=Validity.VALID,
        checklist=[
            ChecklistItem(
                item_id="k1",
                obligation="derive the central bound",
                verification_needed=True,
            ),
            ChecklistItem(item_id="k2", obligation="SECRET_SECOND_OBLIGATION"),
        ],
    )


def _executions():
    router = FakeRouter(
        [
            FakeResult(text="x</think>new result"),
            FakeResult(text="x</think>duplicate result"),
        ]
    )
    return asyncio.run(
        execute_directions(
            router,
            requests=[
                ExecutionRequest(_key(1, 0), "c1", "novel direction"),
                ExecutionRequest(_key(1, 1), "c2", "redundant direction"),
            ],
            problem="problem",
            frontier="frontier",
        )
    )


def _termination_payload(k1_status: str, k2_status: str = "present"):
    return {
        "checklist": [
            {
                "item_id": "k1",
                "status": k1_status,
                "supporting_exploration_ids": ["1a"],
                "adequately_verified": True,
                "explanation": "reached by another route",
            },
            {
                "item_id": "k2",
                "status": k2_status,
                "supporting_exploration_ids": ["1b"],
                "adequately_verified": True,
                "explanation": "handled",
            },
        ],
        "major_unverified_claims": [],
        "decision": "terminate",
        "reason": "the result is established",
        "priority_item_id": None,
    }


def _trajectory_bundle(
    pid: str,
    reason: str = "",
    *,
    trajectory_id: str = "trajectory-0000",
    f0: dict | None = None,
    final_answer: str = "answer",
    score: float | None = 1.0,
    judge_error: str = "",
    termination_target: str = "termination reasoning",
    layers: list | None = None,
    mr_targets: list | None = None,
):
    return {
        "problem": {
            "problem_id": pid,
            "problem": f"problem {pid}",
            "rubric": "rubric",
            "source": "",
            "metadata": {},
            "schema_version": 1,
            "record_type": "problem",
        },
        "f0": f0 or {"validity": "valid"},
        "outcome": {
            "problem_id": pid,
            "trajectory_id": trajectory_id,
            "version_id": "main",
            "terminated": True,
            "excluded_reason": reason,
        },
        "layers": layers or [],
        "final_answer": {"answer": final_answer, "parse_error": ""},
        "final_judge": {
            "score": score,
            "score_scale": "0-1",
            "parse_error": judge_error,
        },
        "mr_targets": mr_targets or [],
        "termination_target": {
            "assistant_target": termination_target,
            "parse_error": "",
        },
    }


def _resume_config(tmp: Path, *, trajectories: int = 1):
    route_names = set(DEFAULT_PHASE_ROUTES.values())
    routes = {name: ModelRoute("openai", f"{name}-model") for name in route_names}
    return RunConfig(
        out_dir=str(tmp),
        routes=routes,
        trajectories_per_problem=trajectories,
    )


def _write_resume_state(tmp: Path, problem: ProblemRecord, f0: F0Record):
    (tmp / "collection_state.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "problems": {
                    problem.problem_id: {
                        "problem_hash": stable_hash(problem.to_dict()),
                        "f0_input_hash": f0.input_hash,
                        "f0_record_hash": stable_hash(f0.to_dict()),
                        "eligible": True,
                        "reason": "",
                    }
                },
            }
        ),
        encoding="utf-8",
    )


class F3F5PhaseTests(unittest.TestCase):
    def test_f3_executes_independently_and_concurrently(self):
        router = FakeRouter(
            [
                FakeResult(text="private</think>alpha result"),
                FakeResult(text="private</think>beta result"),
            ],
            delay=0.01,
        )
        rows = asyncio.run(
            execute_directions(
                router,
                requests=[
                    ExecutionRequest(_key(1, 0), "c1", "ALPHA_UNIQUE", seed=11),
                    ExecutionRequest(_key(1, 1), "c2", "BETA_UNIQUE", seed=12),
                ],
                problem="problem",
                frontier="frontier",
            )
        )
        self.assertEqual(router.max_active, 2)
        self.assertEqual([row.report for row in rows], ["alpha result", "beta result"])
        self.assertIsNone(rows[0].parse_error)
        self.assertIn("ALPHA_UNIQUE", router.calls[0][1])
        self.assertNotIn("BETA_UNIQUE", router.calls[0][1])
        self.assertIn("BETA_UNIQUE", router.calls[1][1])
        self.assertNotIn("ALPHA_UNIQUE", router.calls[1][1])

    def test_f3_rejects_unfinished_thinking(self):
        router = FakeRouter([FakeResult(text="unfinished answer")])
        row = asyncio.run(
            execute_directions(
                router,
                requests=[ExecutionRequest(_key(1, 0), "c1", "direction")],
                problem="problem",
                frontier="frontier",
            )
        )[0]
        self.assertEqual(row.report, "")
        self.assertIn("</think>", row.parse_error)

    def test_f4_joint_review_retains_summary_and_forward_rejection(self):
        parsed = {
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
                    "detailed_summary": "Derived a new bound.",
                    "rationale": "The algebra is explicit.",
                    "core_result": "B <= 2.",
                },
                {
                    "candidate_id": "c2",
                    "retain": False,
                    "usable": True,
                    "faithful": True,
                    "obvious_flaw": False,
                    "contribution": "redundant",
                    "redundancy_cause": "direction_inherent",
                    "forward_rejection_supported": True,
                    "forward_rejection_reason": "The frontier already proves a stronger bound.",
                    "detailed_summary": "",
                    "rationale": "",
                    "core_result": "",
                },
            ]
        }
        router = FakeRouter([FakeResult(text="review", parsed=parsed)])
        record = asyncio.run(
            review_executions(
                router,
                key=_key(1),
                problem="problem",
                frontier="frontier",
                executions=_executions(),
                seed=41,
            )
        )
        self.assertIsNone(record.parse_error)
        self.assertEqual(len(record.retained_summaries()), 1)
        self.assertTrue(record.reviews[1].forward_rejection_supported)
        self.assertIsNone(record.reviews[1].summary)
        self.assertEqual(router.calls[0][2], 41)

    def test_f4_requires_all_e_summary_fields_for_retained_execution(self):
        base_review = {
            "candidate_id": "c1",
            "retain": True,
            "usable": True,
            "faithful": True,
            "obvious_flaw": False,
            "contribution": "new_information",
            "redundancy_cause": None,
            "forward_rejection_supported": False,
            "forward_rejection_reason": None,
            "detailed_summary": "Derived a new bound.",
            "rationale": "The stated calculation yields the bound.",
            "core_result": "B <= 2.",
        }
        rejected_review = {
            "candidate_id": "c2",
            "retain": False,
            "usable": True,
            "faithful": True,
            "obvious_flaw": False,
            "contribution": "redundant",
            "redundancy_cause": "direction_inherent",
            "forward_rejection_supported": True,
            "forward_rejection_reason": "The frontier already proves this claim.",
            "detailed_summary": "",
            "rationale": "",
            "core_result": "",
        }
        for field in ("detailed_summary", "rationale", "core_result"):
            retained_review = dict(base_review)
            retained_review[field] = ""
            record = asyncio.run(
                review_executions(
                    FakeRouter(
                        [
                            FakeResult(
                                text="review",
                                parsed={"reviews": [retained_review, rejected_review]},
                            )
                        ]
                    ),
                    key=_key(1),
                    problem="problem",
                    frontier="frontier",
                    executions=_executions(),
                )
            )
            self.assertEqual(record.reviews, [])
            self.assertIn(field.replace("_", " "), record.parse_error)

    def test_f4_never_converts_executor_failure_into_forward_rejection(self):
        parsed = {
            "reviews": [
                {
                    "candidate_id": candidate,
                    "retain": False,
                    "usable": True,
                    "faithful": False,
                    "obvious_flaw": False,
                    "contribution": "flawed_execution",
                    "redundancy_cause": "execution_failure",
                    "forward_rejection_supported": candidate == "c1",
                    "forward_rejection_reason": "invented" if candidate == "c1" else None,
                    "detailed_summary": "",
                    "rationale": "",
                    "core_result": "",
                }
                for candidate in ("c1", "c2")
            ]
        }
        record = asyncio.run(
            review_executions(
                FakeRouter([FakeResult(text="review", parsed=parsed)]),
                key=_key(1),
                problem="problem",
                frontier="frontier",
                executions=_executions(),
            )
        )
        self.assertEqual(record.reviews, [])
        self.assertIn("forward rejection", record.parse_error)

    def test_f4_unclassifiable_contribution_becomes_other_instead_of_failing(self):
        def _review(contribution: str):
            return {
                "reviews": [
                    {
                        "candidate_id": "c1",
                        "retain": True,
                        "usable": True,
                        "faithful": True,
                        "obvious_flaw": False,
                        "contribution": contribution,
                        "redundancy_cause": None,
                        "forward_rejection_supported": False,
                        "forward_rejection_reason": None,
                        "detailed_summary": "a detailed retained result",
                        "rationale": "why it follows",
                        "core_result": "the core result",
                    }
                ]
            }

        executions = [{"candidate_id": "c1"}]
        payload = _coerce_payload(
            _review("Provides a rigorous proof of the already-known classification.")
        )
        _validate_payload(payload, executions)
        self.assertEqual(payload.reviews[0].contribution, "other")

        known = _coerce_payload(_review("closes_gap"))
        _validate_payload(known, executions)
        self.assertEqual(known.reviews[0].contribution, "closes_gap")

    def test_f5_confirms_termination_with_privileged_checklist(self):
        assessment = _termination_payload("present")
        router = FakeRouter(
            [
                FakeResult(text="first", parsed=assessment),
                FakeResult(text="confirm", parsed=assessment),
            ]
        )
        record = asyncio.run(
            assess_termination(
                router,
                key=_key(2),
                problem="problem",
                f0=_f0_record(),
                frontier="frontier",
                confirmation_route="f5_confirm",
                seed=73,
            )
        )
        self.assertIs(record.decision, TerminationDecision.TERMINATE)
        self.assertEqual([call[0] for call in router.calls], ["f5", "f5_confirm"])
        self.assertEqual(record.model.route, "f5_confirm")
        self.assertEqual([call[2] for call in router.calls], [73, 74])
        self.assertIn("later frontier layer", router.calls[1][1])

    def test_f5_terminates_when_a_required_obligation_was_routed_around(self):
        payload = _termination_payload("not_applicable")
        router = FakeRouter(
            [
                FakeResult(text="first", parsed=payload),
                FakeResult(text="confirm", parsed=payload),
            ]
        )
        record = asyncio.run(
            assess_termination(
                router,
                key=_key(2),
                problem="problem",
                f0=_f0_record(),
                frontier="frontier",
                confirmation_route="f5_confirm",
                seed=73,
            )
        )
        self.assertIsNone(record.parse_error)
        self.assertIs(record.decision, TerminationDecision.TERMINATE)
        self.assertEqual(record.not_applicable_required_ids, ["k1"])

    def test_f5_still_refuses_to_terminate_on_an_unmet_obligation(self):
        payload = _termination_payload("missing")
        router = FakeRouter([FakeResult(text="first", parsed=payload)] * 8)
        record = asyncio.run(
            assess_termination(
                router,
                key=_key(2),
                problem="problem",
                f0=_f0_record(),
                frontier="frontier",
                confirmation_route=None,
                seed=73,
            )
        )
        self.assertIsNotNone(record.parse_error)
        self.assertIs(record.decision, TerminationDecision.CONTINUE)

    def test_f5_continues_for_major_claim_with_present_checklist(self):
        assessment = {
            "checklist": [
                {
                    "item_id": "k1",
                    "status": "present",
                    "supporting_exploration_ids": ["1a"],
                    "adequately_verified": True,
                    "explanation": "The result depends on a newly introduced lemma.",
                },
                {
                    "item_id": "k2",
                    "status": "present",
                    "supporting_exploration_ids": ["1b"],
                    "adequately_verified": True,
                    "explanation": "handled",
                },
            ],
            "major_unverified_claims": ["The newly introduced lemma is load-bearing."],
            "decision": "continue",
            "reason": "The new lemma still needs verification.",
            "priority_item_id": "k1",
        }
        router = FakeRouter([FakeResult(text="continue", parsed=assessment)])
        record = asyncio.run(
            assess_termination(
                router,
                key=_key(2),
                problem="problem",
                f0=_f0_record(),
                frontier="frontier",
                seed=91,
            )
        )
        self.assertIsNone(record.parse_error)
        self.assertIs(record.decision, TerminationDecision.CONTINUE)
        self.assertEqual(record.guided_item_id, "k1")
        self.assertEqual(router.calls[0][2], 91)

    def test_guided_call_sees_only_selected_obligation_and_status(self):
        teacher = F5Record(
            key=_key(2),
            checklist=[
                ChecklistAssessment(
                    item_id="k1",
                    status=ChecklistStatus.PRESENT,
                    explanation="0a establishes the bound but needs an independent check.",
                )
            ],
            major_unverified_claims=["the counting step in 0a carries the weight"],
            decision=TerminationDecision.CONTINUE,
            reason="no later-layer independent check yet",
            guided_item_id="k1",
            guided_diagnostic="the counting step in 0a carries the weight",
        )
        router = FakeRouter(
            [
                FakeResult(
                    text="guided",
                    parsed={
                        "direction": "Recount the configurations by a bijection.",
                        "candidate_type": "verify",
                        "target": "central bound",
                        "rationale": "an independent route to the same total",
                    },
                )
            ]
        )
        record = asyncio.run(
            generate_guided_direction(
                router,
                key=_key(2, 0),
                problem="problem",
                frontier="frontier",
                f0=_f0_record(),
                termination=teacher,
                retry_feedback="The earlier proposal merely repeated exploration 0a.",
            )
        )
        prompt = router.calls[0][1]
        self.assertIsNone(record.parse_error)
        self.assertTrue(record.candidate.guided)
        self.assertNotIn("SECRET_SECOND_OBLIGATION", prompt)
        self.assertIn("present", prompt)
        self.assertIn("merely repeated exploration 0a", prompt)
        self.assertEqual(
            record.retry_feedback,
            "The earlier proposal merely repeated exploration 0a.",
        )

    def test_final_answer_and_normalized_judgment(self):
        writer = FakeRouter([FakeResult(text="thinking</think>A complete answer")])
        answer = asyncio.run(
            generate_final_answer(
                writer,
                key=_key(3),
                problem="problem",
                frontier="frontier",
                terminated=False,
            )
        )
        self.assertEqual(answer.answer, "A complete answer")
        self.assertFalse(answer.terminated)

        judge = FakeRouter(
            [
                FakeResult(
                    text=(
                        "Most required ideas are correct.\n"
                        "<max_score>10</max_score>\n"
                        "<final_score>7.5</final_score>"
                    )
                )
            ]
        )
        judgment = asyncio.run(
            judge_final_answer(
                judge,
                key=_key(3),
                problem="problem",
                rubric="rubric",
                answer=answer,
                reference_solution="REFERENCE_MARKER",
            )
        )
        self.assertIsNone(judgment.parse_error)
        self.assertEqual(normalized_score(judgment), 0.75)
        self.assertIn("REFERENCE_MARKER", judge.calls[0][1])


class ResumePlanTests(unittest.TestCase):
    def _problem_and_f0(self):
        problem = ProblemRecord("p", "problem p", "rubric")
        f0 = _f0_record()
        f0.problem = problem.problem
        f0.rubric = problem.rubric
        return problem, f0

    def test_resume_is_per_trajectory_and_recognizes_deferred_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            problem, f0 = self._problem_and_f0()
            _write_resume_state(tmp, problem, f0)
            complete = _trajectory_bundle(
                "p", trajectory_id="trajectory-0000", f0=f0.to_dict()
            )
            missing_termination = _trajectory_bundle(
                "p",
                trajectory_id="trajectory-0001",
                f0=f0.to_dict(),
                termination_target="",
            )
            (tmp / "trajectories.jsonl").write_text(
                json.dumps(complete) + "\n" + json.dumps(missing_termination) + "\n",
                encoding="utf-8",
            )
            config = _resume_config(tmp, trajectories=3)
            plan = build_resume_plan(tmp, [problem], config)
            self.assertEqual(plan.trajectory_indices, {"p": {1, 2}})
            self.assertEqual(plan.skipped_by_verdict, {"complete": 1})
            self.assertEqual(plan.preserved_f0["p"].to_dict(), f0.to_dict())

            narrowed = build_resume_plan(tmp, [problem], config, {"low_final_score"})
            self.assertEqual(narrowed.trajectory_indices, {"p": {2}})
            self.assertEqual(
                narrowed.skipped_by_verdict,
                {"complete": 1, "invalid_termination_target": 1},
            )

    def test_resume_uses_latest_revision_of_each_exact_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            problem, f0 = self._problem_and_f0()
            _write_resume_state(tmp, problem, f0)
            rows = [
                _trajectory_bundle("p", "f4_generation_failed", f0=f0.to_dict()),
                _trajectory_bundle("p", f0=f0.to_dict()),
            ]
            (tmp / "trajectories.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            self.assertEqual(
                build_resume_plan(tmp, [problem], _resume_config(tmp)).rerunning, 0
            )

            rows.reverse()
            (tmp / "trajectories.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            self.assertEqual(
                build_resume_plan(tmp, [problem], _resume_config(tmp)).rerunning, 1
            )

    def test_resume_retries_a_failed_final_judge_even_if_it_contains_a_score(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            problem, f0 = self._problem_and_f0()
            _write_resume_state(tmp, problem, f0)
            failed = _trajectory_bundle(
                "p",
                f0=f0.to_dict(),
                score=1.0,
                judge_error="provider stream ended before the structured response",
            )
            (tmp / "trajectories.jsonl").write_text(
                json.dumps(failed) + "\n", encoding="utf-8"
            )
            plan = build_resume_plan(tmp, [problem], _resume_config(tmp))
            self.assertEqual(plan.trajectory_indices, {"p": {0}})
            self.assertEqual(plan.rerunning, 1)

    def test_empty_resume_refreshes_collection_state_without_f0_calls(self):
        class NoCallRouter:
            async def generate(self, *_args, **_kwargs):
                raise AssertionError("an unchanged skipped problem must not rerun F0")

        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            problem = ProblemRecord("kept", "current problem", "current rubric")
            f0 = _f0_record()
            f0.problem = problem.problem
            f0.rubric = problem.rubric
            config = _resume_config(tmp, trajectories=2)
            traces = asyncio.run(
                PipelineRunner(config, NoCallRouter()).run(
                    [problem],
                    trajectory_indices={"kept": set()},
                    preserved_f0={"kept": f0},
                )
            )
            self.assertEqual(traces, [])
            state = json.loads((tmp / "collection_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["schema_version"], 2)
            self.assertEqual(set(state["problems"]), {"kept"})
            active = state["problems"]["kept"]
            self.assertEqual(active["problem_hash"], stable_hash(problem.to_dict()))
            self.assertEqual(active["f0_record_hash"], stable_hash(f0.to_dict()))
            self.assertEqual(
                active["expected_trajectories"],
                [
                    {"trajectory_id": "trajectory-0000", "version_id": "main"},
                    {"trajectory_id": "trajectory-0001", "version_id": "main"},
                ],
            )


if __name__ == "__main__":
    unittest.main()
