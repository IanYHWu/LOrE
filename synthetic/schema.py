"""Versioned records shared by every midtraining-v4 phase."""

from __future__ import annotations

import types
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, ClassVar, TypeVar, Union, get_args, get_origin, get_type_hints

from typing_extensions import Self

SCHEMA_VERSION = 1
T = TypeVar("T", bound="JsonRecord")

# These are deliberate search-budget stops rather than provider, parsing, or
# validation failures.  They may be admitted only by an explicit incomplete
# SFT policy.
RECOVERABLE_INCOMPLETE_REASONS = frozenset({"guided_step_cap"})


class Validity(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    UNCERTAIN = "uncertain"


class CandidateType(str, Enum):
    EXPLORE = "explore"
    DEVELOP = "develop"
    VERIFY = "verify"


class PassFail(str, Enum):
    PASS = "pass"
    FAIL = "fail"


class ContributionClass(str, Enum):
    NEW_INFORMATION = "new_information"
    CLOSES_GAP = "closes_gap"
    CORRECTION_OR_STRONGER = "correction_or_stronger"
    INDEPENDENT_VERIFICATION = "independent_verification"
    USEFUL_NEGATIVE = "useful_negative"
    REDUNDANT = "redundant"
    NO_RESULT = "no_result"
    FLAWED_EXECUTION = "flawed_execution"
    # Assigned when F4 answers with something outside the closed set -- usually
    # prose explaining the contribution rather than naming it. Recorded as
    # unclassified rather than failing the layer, and treated as ineligible for
    # E training rows, since an unclassified result cannot be shown to be useful.
    OTHER = "other"


class RedundancyCause(str, Enum):
    DIRECTION_INHERENT = "direction_inherent"
    EXECUTION_FAILURE = "execution_failure"
    UNCERTAIN = "uncertain"
    NOT_APPLICABLE = "not_applicable"


class ChecklistStatus(str, Enum):
    PRESENT = "present"
    PARTIAL = "partial"
    MISSING = "missing"
    NOT_APPLICABLE = "not_applicable"


class TerminationDecision(str, Enum):
    TERMINATE = "terminate"
    CONTINUE = "continue"


def _to_json(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, JsonRecord):
        return value.to_dict()
    if is_dataclass(value):
        return {f.name: _to_json(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json(x) for x in value]
    return value


def _from_json(annotation: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (list, tuple, set):
        subtype = args[0] if args else Any
        converted = [_from_json(subtype, x) for x in value]
        return (
            tuple(converted)
            if origin is tuple
            else (set(converted) if origin is set else converted)
        )
    if origin is dict:
        key_type, value_type = args if len(args) == 2 else (Any, Any)
        return {
            _from_json(key_type, k): _from_json(value_type, v) for k, v in value.items()
        }
    if origin in (Union, types.UnionType):
        non_none = [x for x in args if x is not type(None)]
        if len(non_none) == 1:
            return _from_json(non_none[0], value)
        for subtype in non_none:
            try:
                return _from_json(subtype, value)
            except (TypeError, ValueError):
                continue
        return value
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation(value)
    if isinstance(annotation, type) and issubclass(annotation, JsonRecord):
        return annotation.from_dict(value)
    return value


@dataclass
class JsonRecord:
    """Dataclass mixin with nested, enum-aware JSON round trips."""

    schema_version: int = field(default=SCHEMA_VERSION, kw_only=True)
    RECORD_TYPE: ClassVar[str] = "record"

    def to_dict(self) -> dict[str, Any]:
        out = {f.name: _to_json(getattr(self, f.name)) for f in fields(self)}
        out["record_type"] = self.RECORD_TYPE
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        hints = get_type_hints(cls)
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            kwargs[f.name] = _from_json(hints.get(f.name, Any), data[f.name])
        return cls(**kwargs)


@dataclass
class RecordKey(JsonRecord):
    problem_id: str
    trajectory_id: str
    version_id: str = "main"
    layer_idx: int = 0
    direction_idx: int = -1
    sample_idx: int = 0
    RECORD_TYPE: ClassVar[str] = "key"

    def as_tuple(self) -> tuple[str, str, str, int, int, int]:
        return (
            self.problem_id,
            self.trajectory_id,
            self.version_id,
            self.layer_idx,
            self.direction_idx,
            self.sample_idx,
        )


@dataclass
class ProblemRecord(JsonRecord):
    problem_id: str
    problem: str
    rubric: str
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    RECORD_TYPE: ClassVar[str] = "problem"


@dataclass
class ChecklistItem(JsonRecord):
    item_id: str
    obligation: str
    importance: str = "required"
    acceptable_evidence: list[str] = field(default_factory=list)
    verification_needed: bool = False
    RECORD_TYPE: ClassVar[str] = "checklist_item"


@dataclass
class ModelMetadata(JsonRecord):
    call_id: str = ""
    route: str = ""
    provider: str = ""
    model: str = ""
    sampling_params: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1
    usage_available: bool = False
    usage_estimated: bool = False
    usage_incomplete: bool = False
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    latency_s: float = 0.0
    queue_time_s: float = 0.0
    attempt_latencies_s: list[float] = field(default_factory=list)
    RECORD_TYPE: ClassVar[str] = "model_metadata"


@dataclass
class F0Record(JsonRecord):
    key: RecordKey
    problem: str
    rubric: str
    validity: Validity
    validity_issues: list[str] = field(default_factory=list)
    checklist: list[ChecklistItem] = field(default_factory=list)
    raw_output: str = ""
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "f0"


@dataclass
class LayerAssessment(JsonRecord):
    last_layer_assessment: list[str] = field(default_factory=list)
    current_strategies: list[str] = field(default_factory=list)
    open_questions_and_unknowns: list[str] = field(default_factory=list)
    claims_needing_verification: list[str] = field(default_factory=list)
    RECORD_TYPE: ClassVar[str] = "layer_assessment"


@dataclass
class DirectionCandidate(JsonRecord):
    candidate_id: str
    direction: str
    candidate_type: CandidateType
    target: str
    why_valuable: str
    guided: bool = False
    source_item_id: str | None = None
    RECORD_TYPE: ClassVar[str] = "direction_candidate"

    def planning_dict(self) -> dict[str, Any]:
        """Return the natural candidate fields safe for planner/model prompts.

        ``guided`` and ``source_item_id`` are audit-only provenance.  They must
        never reveal teacher intervention to F2, execution, or deferred target
        writers.
        """

        return {
            "candidate_id": self.candidate_id,
            "direction": self.direction,
            "candidate_type": self.candidate_type.value,
            "target": self.target,
            "why_valuable": self.why_valuable,
        }


@dataclass
class F1Record(JsonRecord):
    key: RecordKey
    problem: str
    frontier: str
    assessment: LayerAssessment
    candidates: list[DirectionCandidate] = field(default_factory=list)
    raw_output: str = ""
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "f1"


@dataclass
class CandidateAssessment(JsonRecord):
    candidate_id: str
    decision: PassFail
    rank: int
    overlaps_with: list[str] = field(default_factory=list)
    expected_information_value: str = ""
    critique: str = ""
    reasoning: str = ""
    RECORD_TYPE: ClassVar[str] = "candidate_assessment"


@dataclass
class F2Record(JsonRecord):
    key: RecordKey
    assessments: list[CandidateAssessment] = field(default_factory=list)
    raw_output: str = ""
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "f2"

    def passing_ids(self, limit: int | None = None) -> list[str]:
        rows = sorted(
            (x for x in self.assessments if x.decision is PassFail.PASS),
            key=lambda x: x.rank,
        )
        ids = [x.candidate_id for x in rows]
        return ids if limit is None else ids[:limit]


@dataclass
class ExecutionRecord(JsonRecord):
    key: RecordKey
    candidate_id: str
    direction: str
    frontier: str
    raw_output: str
    report: str
    guided: bool = False
    attempt: int = 0
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "f3_execution"


@dataclass
class FrontierSummary(JsonRecord):
    exploration_id: str
    layer_idx: int
    direction_idx: int
    candidate_id: str
    direction: str
    detailed_summary: str
    rationale: str
    core_result: str
    RECORD_TYPE: ClassVar[str] = "frontier_summary"


@dataclass
class ExecutionReview(JsonRecord):
    candidate_id: str
    direction_idx: int
    usable: bool
    faithful: bool
    obvious_flaw: bool
    contribution: ContributionClass
    retain: bool
    redundancy_cause: RedundancyCause = RedundancyCause.NOT_APPLICABLE
    forward_rejection_supported: bool = False
    forward_rejection_reason: str = ""
    summary: FrontierSummary | None = None
    parse_error: str | None = None
    RECORD_TYPE: ClassVar[str] = "execution_review"


@dataclass
class F4Record(JsonRecord):
    key: RecordKey
    reviews: list[ExecutionReview] = field(default_factory=list)
    raw_output: str = ""
    initial_raw_output: str = ""
    escalated: bool = False
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "f4"

    def retained_summaries(self) -> list[FrontierSummary]:
        return [r.summary for r in self.reviews if r.retain and r.summary is not None]


@dataclass
class ChecklistAssessment(JsonRecord):
    item_id: str
    status: ChecklistStatus
    supporting_explorations: list[str] = field(default_factory=list)
    verification: str = ""
    explanation: str = ""
    RECORD_TYPE: ClassVar[str] = "checklist_assessment"


@dataclass
class F5Record(JsonRecord):
    key: RecordKey
    checklist: list[ChecklistAssessment]
    major_unverified_claims: list[str]
    decision: TerminationDecision
    reason: str
    guided_item_id: str | None = None
    guided_diagnostic: str = ""
    # Required obligations the audit ruled inapplicable.  Termination accepts
    # these, on the view that a solution reached by another route should not be
    # blocked by a rubric describing the route it did not take, so recording
    # them keeps the weaker claim visible to anyone filtering the corpus.
    not_applicable_required_ids: list[str] = field(default_factory=list)
    raw_output: str = ""
    initial_raw_output: str = ""
    confirmation_used: bool = False
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "f5"


@dataclass
class GuidedDirectionRecord(JsonRecord):
    key: RecordKey
    item_id: str
    diagnostic: str
    candidate: DirectionCandidate
    retry_feedback: str = ""
    raw_output: str = ""
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "guided_direction"


@dataclass
class FinalAnswerRecord(JsonRecord):
    key: RecordKey
    problem: str
    frontier: str
    answer: str
    terminated: bool
    raw_output: str = ""
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "final_answer"


@dataclass
class FinalAnswerJudgeRecord(JsonRecord):
    key: RecordKey
    score: float | None
    score_scale: str
    explanation: str
    raw_output: str = ""
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "final_answer_judge"


@dataclass
class MRTargetRecord(JsonRecord):
    key: RecordKey
    stocktake: str
    deliberation: str
    selected_candidate_ids: list[str]
    rejected_candidate_ids: list[str]
    assistant_target: str
    direction_fragments: list[dict[str, Any]] = field(default_factory=list)
    # Rejected candidates whose fragment could not be written after retries.
    # They are omitted from the CoT entirely rather than failing the layer, so
    # the passage reads as if they were never considered.  Retained here so the
    # omission stays auditable.
    dropped_candidate_ids: list[str] = field(default_factory=list)
    # Raw text of the call that failed, kept so a failure can be diagnosed at
    # all: without it a parse_error records that something went wrong and
    # nothing about what came back.
    failure_raw_output: str = ""
    # Raw responses of the *successful* synthesis calls, including the model's
    # private reasoning.  The fields above hold only the parsed JSON payload, so
    # without these the reasoning DeepSeek produced at effort=high for stocktake
    # and each deliberation fragment was generated, paid for, and discarded --
    # recoverable only by re-running.  `assistant_target` does carry <think>
    # tags, but those are our own template wrapping the parsed text, not the
    # model's trace.
    stocktake_raw_output: str = ""
    deliberation_raw_outputs: list[str] = field(default_factory=list)
    stocktake_model: ModelMetadata = field(default_factory=ModelMetadata)
    deliberation_model: ModelMetadata = field(default_factory=ModelMetadata)
    deliberation_models: list[ModelMetadata] = field(default_factory=list)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "mr_target"


@dataclass
class TerminationTargetRecord(JsonRecord):
    key: RecordKey
    cot: str
    rationale: str
    assistant_target: str
    # As on MRTargetRecord: `cot`/`rationale` are parsed JSON fields and
    # `assistant_target` is assembled from them, so the model's own reasoning
    # survives nowhere else.
    raw_output: str = ""
    model: ModelMetadata = field(default_factory=ModelMetadata)
    parse_error: str | None = None
    input_hash: str = ""
    RECORD_TYPE: ClassVar[str] = "termination_target"


@dataclass
class TrajectoryOutcome(JsonRecord):
    problem_id: str
    trajectory_id: str
    version_id: str
    terminated: bool
    guided: bool
    final_layer: int
    productive_layers: int = 0
    minimum_layers: int = 0
    minimum_layers_waived: bool = False
    minimum_waiver_reason: str = ""
    excluded_reason: str = ""
    RECORD_TYPE: ClassVar[str] = "trajectory_outcome"
