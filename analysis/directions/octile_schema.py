"""Schemas for two-pass, segment-level direction annotations.

The module keeps its historical "octile" names: eight segments is the default, but any number of
equal-token segments can be used (``--num-segments``).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


MoveRole = Literal[
    "new_approach",
    "continuation",
    "verification",
]


# ----- structured outputs of the two passes -------------------------------------------------
class Direction(StrictModel):
    """Pass 1: one direction of the current segment, with no role."""

    title: str = Field(min_length=3, max_length=100)
    summary: str = Field(min_length=10, max_length=600)


class Pass1Annotation(StrictModel):
    directions: list[Direction] = Field(min_length=1)


class Pass2Annotation(StrictModel):
    """Pass 2: exactly one role per pass-1 direction, in the same order."""

    roles: list[MoveRole] = Field(min_length=1)


# ----- stored annotation --------------------------------------------------------------------
class ProposedDirection(StrictModel):
    role: MoveRole
    title: str = Field(min_length=3, max_length=100)
    summary: str = Field(min_length=10, max_length=600)


class OctileAnnotation(StrictModel):
    directions: list[ProposedDirection] = Field(min_length=1)


class MoveEventNode(StrictModel):
    id: str = Field(pattern=r"^d[0-9]{3,}$")
    role: MoveRole
    title: str
    summary: str
    octile: int = Field(ge=1)


class OctileRecord(StrictModel):
    octile: int = Field(ge=1)
    start_token: int = Field(ge=0)
    end_token: int = Field(ge=0)
    annotation: OctileAnnotation


class OctileGraphMetadata(StrictModel):
    schema_version: int = 3
    prompt_version: str
    trajectory_id: str
    problem_id: str
    sample_idx: int
    judge_model: str
    reasoning_effort: str
    tokenizer_repo: str
    tokenizer_sha256: str
    num_segments: int = Field(ge=1)
    reasoning_tokens: int = Field(gt=0)
    reasoning_chars: int = Field(gt=0)
    overlap_tokens: int = Field(ge=0)
    think_closed: bool


class OctileEventGraph(StrictModel):
    metadata: OctileGraphMetadata
    problem: str
    nodes: list[MoveEventNode]
    octiles: list[OctileRecord] = Field(min_length=1)
