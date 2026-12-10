"""Adaptive online v4 collector and deferred target materializer."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from .clients import AsyncModelRouter
from .config import RunConfig
from .parsing import stable_hash
from .phases.f0 import run_f0
from .phases.f1 import run_f1
from .phases.f2 import run_f2
from .phases.f3 import ExecutionRequest, execute_directions
from .phases.f4 import retry_candidate_ids, review_executions
from .phases.f5 import SATISFIED_STATUSES, assess_termination
from .phases.final_answer import (
    generate_final_answer,
    judge_final_answer,
    normalized_score,
)
from .phases.guided import generate_guided_direction
from .rendering import PROMPT_DIR, render_frontier
from .schema import (
    RECOVERABLE_INCOMPLETE_REASONS,
    ExecutionRecord,
    F0Record,
    F1Record,
    F2Record,
    F4Record,
    F5Record,
    FinalAnswerJudgeRecord,
    FinalAnswerRecord,
    FrontierSummary,
    JsonRecord,
    MRTargetRecord,
    ProblemRecord,
    RecordKey,
    TerminationDecision,
    TerminationTargetRecord,
    TrajectoryOutcome,
    Validity,
)
from .store import JsonlStore
from .synthesis import (
    MR_SYNTHESIS_VERSION,
    TERMINATION_SYNTHESIS_VERSION,
    synthesize_mr_target,
    synthesize_termination_target,
)

T = TypeVar("T", bound=JsonRecord)


BUDGETED_EXPLORATION_CONTEXT = (
    "The visible frontier now appears likely sufficient to assemble an answer, "
    "but useful search budget remains. Treat the current solution as provisional "
    "and spend this layer on the highest-information remaining work: independently "
    "challenge a load-bearing claim, investigate a genuinely distinct alternative, "
    "or resolve a concrete fragility. Do not invent cosmetic or redundant work merely "
    "to continue."
)


MATURE_FRONTIER_VERIFICATION_CONTEXT = (
    "The visible frontier now appears to establish a complete solution, and no "
    "remaining gap in it has been identified. Two kinds of work are valuable in "
    "this state, and ordinary incremental extension of the existing route is "
    "not. "
    "The first is an independent check. Every load-bearing claim still rests on "
    "the single argument that produced it. Challenge the claim the solution "
    "most depends on by a route that could actually disagree with it: a "
    "different method, a different representation, a boundary or extremal case, "
    "an exact instance computed end to end. Re-running the original argument in "
    "different words is not an independent check. "
    "The second is a genuinely different idea about the problem itself -- an "
    "approach that would reach the result another way, strengthen or generalise "
    "it, settle a case the current route handles awkwardly, or expose an "
    "assumption it quietly relies on. Already having one good approach is not a "
    "reason to leave a promising alternative unexplored; the strongest solutions "
    "usually survive contact with a second one. "
    "A confirmation reached either way is itself useful information here, and "
    "neither a well-aimed check of settled work nor a real alternative counts as "
    "redundant."
)


def _obligations_all_present(f0: Any, termination: Any) -> bool:
    """Whether the audit found every required obligation already satisfied.

    In that state F5 continues only for want of independent verification, which
    is a different instruction to the next layer than an ordinary open gap.

    "Satisfied" must mean exactly what it means to F5's own stop gate, which
    accepts `not_applicable` alongside `present`: an obligation the solution
    reached another way is as settled as one it met head-on. Counting only
    `present` here silently withheld the context from any trajectory with a
    single routed-around obligation -- which is common, and left those layers
    proposing ordinary exploration of a finished frontier.
    """

    required = {
        str(getattr(item, "item_id", ""))
        for item in getattr(f0, "checklist", ())
        if str(getattr(item, "importance", "required")) in ("required", "Importance.REQUIRED")
    }
    if not required:
        return False
    satisfied = {
        str(getattr(row, "item_id", ""))
        for row in getattr(termination, "checklist", ())
        if str(getattr(row.status, "value", row.status)) in SATISFIED_STATUSES
    }
    return required <= satisfied


PHASE_PROMPTS: dict[str, tuple[str, ...]] = {
    "f0": ("f0_problem_rubric.txt",),
    "f1": ("f1_direction_generation.txt",),
    "f2": ("f2_direction_assessment.txt",),
    "f3": ("f3_execute.txt",),
    "f4": ("f4_execution_review.txt",),
    "f5": ("f5_termination.txt",),
    "guided": ("guided_direction.txt",),
    "final_answer": ("final_answer.txt",),
    "final_judge": ("final_answer_judge.txt",),
    "mr_stocktake": ("mr_stocktake.txt",),
    "mr_deliberation": ("mr_deliberation.txt",),
    "termination_cot": ("termination_cot.txt",),
}


def _prompt_hash(phase: str) -> str:
    return stable_hash(
        {
            name: (PROMPT_DIR / name).read_text(encoding="utf-8")
            for name in PHASE_PROMPTS.get(phase, ())
        }
    )


def _seed(config: RunConfig, *parts: Any) -> int:
    digest = stable_hash([config.seed, *parts])
    return int(digest[:8], 16)


@dataclass
class LayerTrace:
    layer_idx: int
    guided: bool
    frontier_before: str
    f1: F1Record
    unguided_f1: F1Record
    f2: F2Record
    executions: list[ExecutionRecord]
    retry_executions: list[ExecutionRecord]
    f4: F4Record
    f5: F5Record
    productive: bool = False
    termination_deferred: bool = False
    search_context: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "guided": self.guided,
            "frontier_before": self.frontier_before,
            "f1": self.f1.to_dict(),
            "unguided_f1": self.unguided_f1.to_dict(),
            "f2": self.f2.to_dict(),
            "executions": [row.to_dict() for row in self.executions],
            "retry_executions": [row.to_dict() for row in self.retry_executions],
            "f4": self.f4.to_dict(),
            "f5": self.f5.to_dict(),
            "productive": self.productive,
            "termination_deferred": self.termination_deferred,
            "search_context": self.search_context,
        }


@dataclass
class TrajectoryTrace:
    problem: ProblemRecord
    f0: F0Record
    outcome: TrajectoryOutcome
    layers: list[LayerTrace]
    final_answer: FinalAnswerRecord
    final_judge: FinalAnswerJudgeRecord
    mr_targets: list[JsonRecord] = field(default_factory=list)
    termination_target: JsonRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "problem": self.problem.to_dict(),
            "f0": self.f0.to_dict(),
            "outcome": self.outcome.to_dict(),
            "layers": [row.to_dict() for row in self.layers],
            "final_answer": self.final_answer.to_dict(),
            "final_judge": self.final_judge.to_dict(),
            "mr_targets": [row.to_dict() for row in self.mr_targets],
            "termination_target": (
                self.termination_target.to_dict() if self.termination_target else None
            ),
        }


class PipelineRunner:
    def __init__(
        self, config: RunConfig, router: AsyncModelRouter | None = None
    ) -> None:
        self.config = config
        self.router = router or AsyncModelRouter(config)
        self.out_dir = Path(config.out_dir)
        self._stores: dict[str, JsonlStore] = {}

    def _store(self, phase: str) -> JsonlStore:
        if phase not in self._stores:
            self._stores[phase] = JsonlStore(self.out_dir, phase)
        return self._stores[phase]

    def _phase_config_hash(self, phase: str) -> str:
        payload: dict[str, Any] = {"schema": 1, "seed": self.config.seed}
        if phase == "f1":
            payload["max_candidates"] = self.config.max_candidates
        elif phase == "f2":
            payload["max_selected"] = self.config.max_selected
        return stable_hash(payload)

    async def _cached(
        self,
        phase: str,
        key: RecordKey,
        record_type: type[T],
        inputs: Any,
        call: Callable[[], Awaitable[T]],
    ) -> T:
        input_hash = stable_hash(inputs)
        prompt_hash = _prompt_hash(phase)
        route_hash = self.config.route(phase).generation_fingerprint()
        store = self._store(phase)
        old = store.find(
            key=key,
            input_hash=input_hash,
            config_hash=self._phase_config_hash(phase),
            prompt_hash=prompt_hash,
            route_hash=route_hash,
            record_type=record_type,
        )
        if old is not None and not getattr(old, "parse_error", None):
            return old
        record = await call()
        record.input_hash = input_hash
        store.append(
            record,
            key=key,
            input_hash=input_hash,
            config_hash=self._phase_config_hash(phase),
            prompt_hash=prompt_hash,
            route_hash=route_hash,
        )
        return record

    async def _cached_composite(
        self,
        storage_phase: str,
        route_phases: tuple[str, ...],
        key: RecordKey,
        record_type: type[T],
        inputs: Any,
        call: Callable[[], Awaitable[T]],
    ) -> T:
        """Cache one record produced by multiple sequential model routes."""

        input_hash = stable_hash(inputs)
        prompt_hash = stable_hash(
            {
                phase: {
                    name: (PROMPT_DIR / name).read_text(encoding="utf-8")
                    for name in PHASE_PROMPTS[phase]
                }
                for phase in route_phases
            }
        )
        route_hash = stable_hash(
            {
                phase: self.config.route(phase).generation_fingerprint()
                for phase in route_phases
            }
        )
        store = self._store(storage_phase)
        old = store.find(
            key=key,
            input_hash=input_hash,
            config_hash=self._phase_config_hash(storage_phase),
            prompt_hash=prompt_hash,
            route_hash=route_hash,
            record_type=record_type,
        )
        if old is not None and not getattr(old, "parse_error", None):
            return old
        record = await call()
        record.input_hash = input_hash
        store.append(
            record,
            key=key,
            input_hash=input_hash,
            config_hash=self._phase_config_hash(storage_phase),
            prompt_hash=prompt_hash,
            route_hash=route_hash,
        )
        return record

    async def _f0(self, problem: ProblemRecord) -> F0Record:
        key = RecordKey(problem.problem_id, "f0")
        return await self._cached(
            "f0",
            key,
            F0Record,
            {"problem": problem.to_dict()},
            lambda: run_f0(
                self.router,
                key=key,
                problem=problem.problem,
                rubric=problem.rubric,
                seed=_seed(self.config, problem.problem_id, "f0"),
            ),
        )

    async def _f1(
        self,
        problem: ProblemRecord,
        key: RecordKey,
        frontier: str,
        search_context: str = "",
    ) -> F1Record:
        return await self._cached(
            "f1",
            key,
            F1Record,
            {
                "problem": problem.problem,
                "frontier": frontier,
                "search_context": search_context,
            },
            lambda: run_f1(
                self.router,
                key=key,
                problem=problem.problem,
                frontier=frontier,
                max_candidates=self.config.max_candidates,
                search_context=search_context,
                seed=_seed(self.config, *key.as_tuple(), "f1"),
            ),
        )

    async def _f2(
        self,
        problem: ProblemRecord,
        key: RecordKey,
        frontier: str,
        f1: F1Record,
        search_context: str = "",
    ) -> F2Record:
        return await self._cached(
            "f2",
            key,
            F2Record,
            {
                "problem": problem.problem,
                "frontier": frontier,
                "f1": f1.to_dict(),
                "search_context": search_context,
            },
            lambda: run_f2(
                self.router,
                key=key,
                problem=problem.problem,
                frontier=frontier,
                direction_generation=f1,
                max_selected=self.config.max_selected,
                search_context=search_context,
                seed=_seed(self.config, *key.as_tuple(), "f2"),
            ),
        )

    async def _f3(
        self,
        problem: ProblemRecord,
        frontier: str,
        requests: list[ExecutionRequest],
    ) -> list[ExecutionRecord]:
        cached: dict[str, ExecutionRecord] = {}
        missing: list[ExecutionRequest] = []
        for request in requests:
            inputs = {
                "problem": problem.problem,
                "frontier": frontier,
                "direction": request.direction,
                "attempt": request.attempt,
            }
            input_hash = stable_hash(inputs)
            old = self._store("f3").find(
                key=request.key,
                input_hash=input_hash,
                config_hash=self._phase_config_hash("f3"),
                prompt_hash=_prompt_hash("f3"),
                route_hash=self.config.route("f3").generation_fingerprint(),
                record_type=ExecutionRecord,
            )
            if old is not None and not old.parse_error:
                cached[request.candidate_id] = old
            else:
                missing.append(request)
        if missing:
            generated = await execute_directions(
                self.router,
                requests=missing,
                problem=problem.problem,
                frontier=frontier,
            )
            for request, record in zip(missing, generated, strict=True):
                input_hash = stable_hash(
                    {
                        "problem": problem.problem,
                        "frontier": frontier,
                        "direction": request.direction,
                        "attempt": request.attempt,
                    }
                )
                record.input_hash = input_hash
                self._store("f3").append(
                    record,
                    key=request.key,
                    input_hash=input_hash,
                    config_hash=self._phase_config_hash("f3"),
                    prompt_hash=_prompt_hash("f3"),
                    route_hash=self.config.route("f3").generation_fingerprint(),
                )
                cached[request.candidate_id] = record
        return [cached[request.candidate_id] for request in requests]

    async def _f4(
        self,
        problem: ProblemRecord,
        key: RecordKey,
        frontier: str,
        executions: list[ExecutionRecord],
    ) -> F4Record:
        escalation = (
            "f4_escalate" if "f4_escalate" in self.config.phase_routes else None
        )
        return await self._cached(
            "f4",
            key,
            F4Record,
            {
                "problem": problem.problem,
                "frontier": frontier,
                "executions": [row.to_dict() for row in executions],
                "escalation_route": escalation,
                "escalation_config": (
                    self.config.route(escalation).generation_fingerprint()
                    if escalation
                    else None
                ),
            },
            lambda: review_executions(
                self.router,
                key=key,
                problem=problem.problem,
                frontier=frontier,
                executions=executions,
                escalation_route=escalation,
                seed=_seed(self.config, *key.as_tuple(), "f4"),
            ),
        )

    async def _f5(
        self,
        problem: ProblemRecord,
        f0: F0Record,
        key: RecordKey,
        frontier: str,
        *,
        confirm_termination: bool,
    ) -> F5Record:
        confirmation = None
        if confirm_termination and "f5_confirm" in self.config.phase_routes:
            confirmation = "f5_confirm"
        elif confirm_termination:
            # Custom route maps may omit the alias, but an actionable stop
            # still requires an independent second sample.
            confirmation = "f5"
        return await self._cached(
            "f5",
            key,
            F5Record,
            {
                "problem": problem.problem,
                "f0": f0.to_dict(),
                "frontier": frontier,
                "confirmation_route": confirmation,
                "confirmation_config": (
                    self.config.route(confirmation).generation_fingerprint()
                    if confirmation
                    else None
                ),
            },
            lambda: assess_termination(
                self.router,
                key=key,
                problem=problem.problem,
                f0=f0,
                frontier=frontier,
                confirmation_route=confirmation,
                seed=_seed(self.config, *key.as_tuple(), "f5"),
            ),
        )

    async def collect_trajectory(
        self,
        problem: ProblemRecord,
        f0: F0Record,
        trajectory_idx: int,
    ) -> TrajectoryTrace:
        trajectory_id = f"trajectory-{trajectory_idx:04d}"
        version_id = "main"
        frontier_entries: list[FrontierSummary] = []
        layers: list[LayerTrace] = []
        final_f5: F5Record | None = None
        terminated = False
        guided_mode = False
        ever_guided = False
        unguided_attempts = 0
        guided_attempts = 0
        budget_extension_attempts = 0
        productive_layers = 0
        layer_idx = 0
        excluded_reason = ""
        minimum_layers_waived = False
        minimum_waiver_reason = ""
        search_context = ""
        # Kept separate from `search_context`, which also means "in budget
        # extension" at the step cap. This one only tells F1 and F2 what kind of
        # layer this is, and must not change control flow.
        verification_context = ""
        pending_unguided_f1: F1Record | None = None
        pending_search_context: str | None = None
        guided_retry_feedback = ""

        while True:
            # A deferred stop gets bounded ordinary continuations even after
            # the normal cap. Productive ones can satisfy the minimum and a
            # no-pass pool can waive it; repeatedly purged executions exclude
            # the trajectory instead of manufacturing a stop or looping.
            if search_context and unguided_attempts >= self.config.max_steps:
                if budget_extension_attempts >= max(1, self.config.min_layers):
                    excluded_reason = "minimum_productive_layer_cap"
                    break
                budget_extension_attempts += 1
            else:
                if not guided_mode and unguided_attempts >= self.config.max_steps:
                    guided_mode = True
                if guided_mode and guided_attempts >= self.config.guided_max_steps:
                    excluded_reason = "guided_step_cap"
                    break

            if guided_mode:
                guided_attempts += 1
                ever_guided = True
            else:
                unguided_attempts += 1

            key = RecordKey(
                problem.problem_id,
                trajectory_id,
                version_id=version_id,
                layer_idx=layer_idx,
            )
            frontier_before = render_frontier(frontier_entries)
            layer_search_context = (
                pending_search_context
                if pending_unguided_f1 is not None
                else (search_context or verification_context)
            )
            ordinary_f1 = pending_unguided_f1 or await self._f1(
                problem, key, frontier_before, layer_search_context
            )
            if ordinary_f1.parse_error:
                excluded_reason = "f1_generation_failed"
                break
            f1_for_assessment = ordinary_f1

            if guided_mode:
                if final_f5 is None:
                    final_f5 = await self._f5(
                        problem,
                        f0,
                        key,
                        frontier_before,
                        confirm_termination=True,
                    )
                if final_f5.parse_error:
                    excluded_reason = "f5_generation_failed"
                    break
                if final_f5.decision is TerminationDecision.TERMINATE:
                    terminated = True
                    if productive_layers < self.config.min_layers:
                        minimum_layers_waived = True
                        minimum_waiver_reason = (
                            "no_passing_directions_after_confirmed_termination"
                        )
                    break
                if not final_f5.guided_item_id:
                    excluded_reason = "guided_without_priority_item"
                    break

            if guided_mode:
                from .schema import GuidedDirectionRecord

                guided_key = RecordKey(
                    problem.problem_id,
                    trajectory_id,
                    version_id=version_id,
                    layer_idx=layer_idx,
                    direction_idx=self.config.max_candidates,
                )
                guided_record = await self._cached(
                    "guided",
                    guided_key,
                    GuidedDirectionRecord,
                    {
                        "problem": problem.problem,
                        "frontier": frontier_before,
                        "f0": f0.to_dict(),
                        "termination": final_f5.to_dict(),
                        "retry_feedback": guided_retry_feedback,
                    },
                    lambda guided_key=guided_key, frontier_before=frontier_before, final_f5=final_f5, guided_retry_feedback=guided_retry_feedback: (
                        generate_guided_direction(
                            self.router,
                            key=guided_key,
                            problem=problem.problem,
                            frontier=frontier_before,
                            f0=f0,
                            termination=final_f5,
                            retry_feedback=guided_retry_feedback,
                            seed=_seed(self.config, *guided_key.as_tuple(), "guided"),
                        )
                    ),
                )
                if guided_record.parse_error:
                    excluded_reason = "guided_generation_failed"
                    break
                if not guided_record.parse_error and guided_record.candidate.direction:
                    candidate = guided_record.candidate
                    existing = {row.candidate_id for row in ordinary_f1.candidates}
                    if candidate.candidate_id in existing:
                        candidate.candidate_id = (
                            f"{candidate.candidate_id}-l{layer_idx}"
                        )
                    f1_for_assessment = F1Record(
                        key=ordinary_f1.key,
                        problem=ordinary_f1.problem,
                        frontier=ordinary_f1.frontier,
                        assessment=ordinary_f1.assessment,
                        candidates=[
                            *ordinary_f1.candidates[: self.config.max_candidates - 1],
                            candidate,
                        ],
                        raw_output=ordinary_f1.raw_output,
                        model=ordinary_f1.model,
                        parse_error=ordinary_f1.parse_error,
                        input_hash=stable_hash(
                            {
                                "ordinary_f1": ordinary_f1.to_dict(),
                                "guided": guided_record.to_dict(),
                            }
                        ),
                    )

            if f1_for_assessment.candidates:
                f2 = await self._f2(
                    problem,
                    key,
                    frontier_before,
                    f1_for_assessment,
                    layer_search_context,
                )
            else:
                # A clean explicit "no good directions" response needs no
                # separate GPT assessment call.
                f2 = F2Record(key=key, assessments=[])
            if f2.parse_error:
                excluded_reason = "f2_generation_failed"
                break
            passing = f2.passing_ids()
            candidate_by_id = {
                row.candidate_id: row for row in f1_for_assessment.candidates
            }
            guided_ids = [
                candidate_id
                for candidate_id in passing
                if candidate_by_id.get(candidate_id)
                and candidate_by_id[candidate_id].guided
            ]
            selected_ids: list[str] = []
            if guided_ids:
                selected_ids.append(guided_ids[0])
            selected_ids.extend(
                candidate_id
                for candidate_id in passing
                if candidate_id not in selected_ids
            )
            selected_ids = selected_ids[: self.config.max_selected]

            if not selected_ids:
                # With no passing direction, a stop is actionable even below
                # the ordinary minimum: there is no useful way to spend the
                # remaining budget.  Confirm it before waiving the minimum.
                final_f5 = await self._f5(
                    problem,
                    f0,
                    key,
                    frontier_before,
                    confirm_termination=True,
                )
                if final_f5.parse_error:
                    excluded_reason = "f5_generation_failed"
                    break
                if final_f5.decision is TerminationDecision.TERMINATE:
                    terminated = True
                    if productive_layers < self.config.min_layers:
                        minimum_layers_waived = True
                        minimum_waiver_reason = (
                            "no_passing_directions_after_confirmed_termination"
                        )
                    break
                # The latest assessment supersedes any earlier provisional
                # stop.  Its concrete gap now drives guided generation.
                search_context = ""
                # A layer that produced no passing direction is the observable
                # signature of a frontier that already looks finished to a
                # rubric-blind reader, whatever the audit still lists as open.
                # F5 has nonetheless asked to continue, so the rescue is
                # assessed against the wrong standard unless F2 is told that an
                # independent check of settled work is what is wanted here --
                # otherwise it fails the guided candidate as redundant, which
                # is the correct verdict under its default policy and the wrong
                # one for this layer.
                verification_context = MATURE_FRONTIER_VERIFICATION_CONTEXT
                if not guided_mode:
                    # Reassess these rejected candidates alongside exactly one
                    # privileged recovery candidate in the same logical layer.
                    pending_unguided_f1 = ordinary_f1
                    pending_search_context = (
                        layer_search_context or MATURE_FRONTIER_VERIFICATION_CONTEXT
                    )
                    guided_mode = True
                else:
                    # A guided pool also failed.  Spend the next guided attempt
                    # on a fresh ordinary sibling pool and a fresh diagnostic.
                    guided_assessment = next(
                        (
                            assessment
                            for assessment in f2.assessments
                            if candidate_by_id.get(assessment.candidate_id)
                            and candidate_by_id[assessment.candidate_id].guided
                        ),
                        None,
                    )
                    if guided_assessment is not None:
                        guided_retry_feedback = "\n".join(
                            part
                            for part in (
                                guided_assessment.critique.strip(),
                                guided_assessment.reasoning.strip(),
                            )
                            if part
                        )
                    pending_unguided_f1 = None
                    pending_search_context = None
                    final_f5 = None
                    layer_idx += 1
                continue

            guided_retry_feedback = ""
            requests = []
            for direction_idx, candidate_id in enumerate(selected_ids):
                candidate = candidate_by_id[candidate_id]
                execution_key = RecordKey(
                    problem.problem_id,
                    trajectory_id,
                    version_id=version_id,
                    layer_idx=layer_idx,
                    direction_idx=direction_idx,
                )
                requests.append(
                    ExecutionRequest(
                        key=execution_key,
                        candidate_id=candidate_id,
                        direction=candidate.direction,
                        seed=_seed(
                            self.config,
                            *execution_key.as_tuple(),
                            candidate_id,
                            "f3",
                        ),
                        guided=candidate.guided,
                    )
                )
            executions = await self._f3(problem, frontier_before, requests)
            pending_unguided_f1 = None
            pending_search_context = None
            f4 = await self._f4(problem, key, frontier_before, executions)
            if f4.parse_error:
                excluded_reason = "f4_generation_failed"
                break

            retries: list[ExecutionRecord] = []
            retry_ids = set(retry_candidate_ids(f4))
            if retry_ids and self.config.execution_retries > 0:
                retry_requests = []
                for request in requests:
                    if request.candidate_id not in retry_ids:
                        continue
                    retry_key = RecordKey(
                        request.key.problem_id,
                        request.key.trajectory_id,
                        version_id=request.key.version_id,
                        layer_idx=request.key.layer_idx,
                        direction_idx=request.key.direction_idx,
                        sample_idx=1,
                    )
                    retry_requests.append(
                        ExecutionRequest(
                            key=retry_key,
                            candidate_id=request.candidate_id,
                            direction=request.direction,
                            seed=_seed(
                                self.config,
                                *retry_key.as_tuple(),
                                request.candidate_id,
                                "f3_retry",
                            ),
                            guided=request.guided,
                            attempt=1,
                        )
                    )
                retries = await self._f3(problem, frontier_before, retry_requests)
                replacement = {row.candidate_id: row for row in retries}
                executions = [
                    replacement.get(row.candidate_id, row) for row in executions
                ]
                f4_key = RecordKey(
                    problem.problem_id,
                    trajectory_id,
                    version_id=version_id,
                    layer_idx=layer_idx,
                    sample_idx=1,
                )
                f4 = await self._f4(problem, f4_key, frontier_before, executions)
                if f4.parse_error:
                    excluded_reason = "f4_retry_review_failed"
                    break

            retained_summaries = f4.retained_summaries()
            productive = bool(retained_summaries)
            frontier_entries.extend(retained_summaries)
            if productive:
                productive_layers += 1
            frontier_after = render_frontier(frontier_entries)
            termination_actionable = productive_layers >= self.config.min_layers
            final_f5 = await self._f5(
                problem,
                f0,
                key,
                frontier_after,
                confirm_termination=termination_actionable,
            )
            termination_deferred = (
                final_f5.decision is TerminationDecision.TERMINATE
                and not termination_actionable
            )
            layers.append(
                LayerTrace(
                    layer_idx=layer_idx,
                    guided=guided_mode,
                    frontier_before=frontier_before,
                    f1=f1_for_assessment,
                    unguided_f1=ordinary_f1,
                    f2=f2,
                    executions=executions,
                    retry_executions=retries,
                    f4=f4,
                    f5=final_f5,
                    productive=productive,
                    termination_deferred=termination_deferred,
                    search_context=layer_search_context,
                )
            )
            layer_idx += 1
            if final_f5.parse_error:
                excluded_reason = "f5_generation_failed"
                break
            if final_f5.decision is TerminationDecision.TERMINATE:
                if termination_actionable:
                    terminated = True
                    break
                # This is deliberately provisional.  The next F5 assessment
                # may reverse it after seeing the new work, in which case its
                # latest `continue` decision clears this context.
                search_context = BUDGETED_EXPLORATION_CONTEXT
                guided_mode = False
                pending_unguided_f1 = None
                pending_search_context = None
                final_f5 = None
            else:
                # F5 refuses to stop until some later exploration has checked a
                # major claim independently. When every obligation is already
                # `present`, that is the *only* thing it is still waiting for --
                # but F1 and F2 are never told, so F1 proposes more exploration
                # and F2 correctly fails it as recomputation of settled work.
                # The layer produces no passing direction, the trajectory falls
                # into guided rescue, and the rescue asks for the same thing
                # again. Both phases already know how to handle a mature
                # frontier; they just need to be told they are looking at one.
                search_context = ""
                verification_context = (
                    MATURE_FRONTIER_VERIFICATION_CONTEXT
                    if _obligations_all_present(f0, final_f5)
                    else ""
                )

        final_frontier = render_frontier(frontier_entries)
        final_key = RecordKey(
            problem.problem_id,
            trajectory_id,
            version_id=version_id,
            layer_idx=layer_idx,
        )
        final_answer = await self._cached(
            "final_answer",
            final_key,
            FinalAnswerRecord,
            {
                "problem": problem.problem,
                "frontier": final_frontier,
                "terminated": terminated,
            },
            lambda: generate_final_answer(
                self.router,
                key=final_key,
                problem=problem.problem,
                frontier=final_frontier,
                terminated=terminated,
                seed=_seed(self.config, *final_key.as_tuple(), "final_answer"),
            ),
        )
        final_judge = await self._cached(
            "final_judge",
            final_key,
            FinalAnswerJudgeRecord,
            {
                "problem": problem.problem,
                "rubric": problem.rubric,
                "answer": final_answer.answer,
                "reference_solution": str(
                    problem.metadata.get(
                        "reference_solution",
                        problem.metadata.get("reference_answer", ""),
                    )
                ),
            },
            lambda: judge_final_answer(
                self.router,
                key=final_key,
                problem=problem.problem,
                rubric=problem.rubric,
                answer=final_answer,
                reference_solution=str(
                    problem.metadata.get(
                        "reference_solution",
                        problem.metadata.get("reference_answer", ""),
                    )
                ),
                seed=_seed(self.config, *final_key.as_tuple(), "final_judge"),
            ),
        )
        outcome = TrajectoryOutcome(
            problem_id=problem.problem_id,
            trajectory_id=trajectory_id,
            version_id=version_id,
            terminated=terminated,
            guided=ever_guided,
            final_layer=layer_idx,
            productive_layers=productive_layers,
            minimum_layers=self.config.min_layers,
            minimum_layers_waived=minimum_layers_waived,
            minimum_waiver_reason=minimum_waiver_reason,
            excluded_reason=excluded_reason if not terminated else "",
        )
        trace = TrajectoryTrace(
            problem=problem,
            f0=f0,
            outcome=outcome,
            layers=layers,
            final_answer=final_answer,
            final_judge=final_judge,
        )
        await self._deferred_targets(trace, final_f5)
        self._append_trace(trace)
        return trace

    async def _deferred_targets(
        self, trace: TrajectoryTrace, final_f5: F5Record | None
    ) -> None:
        score = normalized_score(trace.final_judge)
        if trace.outcome.excluded_reason and (
            self.config.require_termination_for_sft
            or trace.outcome.excluded_reason not in RECOVERABLE_INCOMPLETE_REASONS
        ):
            return
        if score is None or score < self.config.final_score_threshold:
            return
        if self.config.require_termination_for_sft and not trace.outcome.terminated:
            return
        for layer in trace.layers:
            if not layer.f4.retained_summaries():
                continue
            key = RecordKey(
                trace.problem.problem_id,
                trace.outcome.trajectory_id,
                version_id=trace.outcome.version_id,
                layer_idx=layer.layer_idx,
            )
            target = await self._cached_composite(
                "mr",
                ("mr_stocktake", "mr_deliberation"),
                key,
                MRTargetRecord,
                {
                    "synthesis_version": MR_SYNTHESIS_VERSION,
                    "problem": trace.problem.problem,
                    "frontier_before": layer.frontier_before,
                    "f1": layer.f1.to_dict(),
                    "f2": layer.f2.to_dict(),
                    "f4": layer.f4.to_dict(),
                    "search_context": layer.search_context,
                },
                lambda key=key, layer=layer: synthesize_mr_target(
                    self.router,
                    key=key,
                    problem=trace.problem.problem,
                    frontier_before=layer.frontier_before,
                    f1=layer.f1,
                    f2=layer.f2,
                    f4=layer.f4,
                    search_context=layer.search_context,
                    seed=_seed(self.config, *key.as_tuple(), "mr"),
                ),
            )
            trace.mr_targets.append(target)
        if trace.outcome.terminated and final_f5 is not None:
            frontier = trace.final_answer.frontier
            trace.termination_target = await self._cached(
                "termination_cot",
                final_f5.key,
                TerminationTargetRecord,
                {
                    "synthesis_version": TERMINATION_SYNTHESIS_VERSION,
                    "problem": trace.problem.problem,
                    "frontier": frontier,
                    "assessment": final_f5.to_dict(),
                },
                lambda: synthesize_termination_target(
                    self.router,
                    key=final_f5.key,
                    problem=trace.problem.problem,
                    frontier=frontier,
                    assessment=final_f5,
                    seed=_seed(self.config, *final_f5.key.as_tuple(), "termination"),
                ),
            )

    def _append_trace(self, trace: TrajectoryTrace) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / "trajectories.jsonl"
        line = json.dumps(trace.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)

    def _append_filtered_problem(
        self, problem: ProblemRecord, f0: F0Record, reason: str
    ) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / "filtered_problems.jsonl"
        line = (
            json.dumps(
                {
                    "problem": problem.to_dict(),
                    "f0": f0.to_dict(),
                    "reason": reason,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
        )
        fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)

    def _write_collection_state(
        self,
        assessed: list[tuple[ProblemRecord, F0Record, bool]],
    ) -> None:
        """Atomically record the exact corpus/F0 snapshot for safe assembly."""

        self.out_dir.mkdir(parents=True, exist_ok=True)
        problems: dict[str, dict[str, Any]] = {}
        for problem, f0, eligible in assessed:
            if problem.problem_id in problems:
                raise ValueError(
                    f"duplicate problem_id in collection input: {problem.problem_id!r}"
                )
            problems[problem.problem_id] = {
                "problem_hash": stable_hash(problem.to_dict()),
                "f0_input_hash": f0.input_hash,
                "f0_record_hash": stable_hash(f0.to_dict()),
                "eligible": eligible,
                "reason": "" if eligible else f"f0_{f0.validity.value}",
                "expected_trajectories": (
                    [
                        {
                            "trajectory_id": f"trajectory-{index:04d}",
                            "version_id": "main",
                        }
                        for index in range(self.config.trajectories_per_problem)
                    ]
                    if eligible
                    else []
                ),
            }
        state = {
            "schema_version": 2,
            "run_config_fingerprint": self.config.fingerprint(),
            "problems": problems,
        }
        path = self.out_dir / "collection_state.json"
        temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(state, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)

    async def run_problem(self, problem: ProblemRecord) -> list[TrajectoryTrace]:
        f0 = await self._f0(problem)
        allowed = f0.validity is Validity.VALID or (
            f0.validity is Validity.UNCERTAIN
            and self.config.allow_uncertain_f0
            and not f0.parse_error
            and bool(f0.checklist)
        )
        if not allowed:
            self._append_filtered_problem(
                problem,
                f0,
                f"f0_{f0.validity.value}",
            )
            return []
        return list(
            await asyncio.gather(
                *(
                    self.collect_trajectory(problem, f0, index)
                    for index in range(self.config.trajectories_per_problem)
                )
            )
        )

    async def run(
        self,
        problems: list[ProblemRecord],
        *,
        trajectory_indices: dict[str, set[int]] | None = None,
        preserved_f0: dict[str, F0Record] | None = None,
    ) -> list[TrajectoryTrace]:
        """Assess the full corpus and collect either all or selected trajectories.

        Resume passes a per-problem set of trajectory indices and the prior F0
        records that remain bound to unchanged input problems. Even when the
        selected sets are empty, every current problem is written to the active
        collection snapshot so skipped successes remain assemblable and removed
        problems do not.
        """

        preserved_f0 = preserved_f0 or {}

        async def prepare(
            problem: ProblemRecord,
        ) -> tuple[ProblemRecord, F0Record, bool]:
            f0 = preserved_f0.get(problem.problem_id)
            if f0 is None:
                f0 = await self._f0(problem)
            allowed = f0.validity is Validity.VALID or (
                f0.validity is Validity.UNCERTAIN
                and self.config.allow_uncertain_f0
                and not f0.parse_error
                and bool(f0.checklist)
            )
            if not allowed:
                self._append_filtered_problem(problem, f0, f"f0_{f0.validity.value}")
            return problem, f0, allowed

        assessed = list(await asyncio.gather(*(prepare(row) for row in problems)))
        self._write_collection_state(assessed)
        prepared = [(problem, f0) for problem, f0, allowed in assessed if allowed]
        jobs: list[tuple[ProblemRecord, F0Record, int]] = []
        for problem, f0 in prepared:
            indices = (
                range(self.config.trajectories_per_problem)
                if trajectory_indices is None
                else sorted(trajectory_indices.get(problem.problem_id, set()))
            )
            for index in indices:
                if not 0 <= index < self.config.trajectories_per_problem:
                    raise ValueError(
                        f"trajectory index {index} is outside configured range for "
                        f"problem {problem.problem_id!r}"
                    )
                jobs.append((problem, f0, index))
        limit = self.config.max_trajectories_in_flight
        if limit <= 0:
            return list(
                await asyncio.gather(
                    *(
                        self.collect_trajectory(problem, f0, index)
                        for problem, f0, index in jobs
                    )
                )
            )
        semaphore = asyncio.Semaphore(limit)

        async def limited(
            problem: ProblemRecord, f0: F0Record, index: int
        ) -> TrajectoryTrace:
            async with semaphore:
                return await self.collect_trajectory(problem, f0, index)

        return list(
            await asyncio.gather(
                *(limited(problem, f0, index) for problem, f0, index in jobs)
            )
        )


__all__ = ["LayerTrace", "PipelineRunner", "TrajectoryTrace"]
