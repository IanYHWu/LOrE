"""Prompts for two-pass, segment-level direction annotation (and pass 2 alone for LOrE rounds).

The reasoning trace is split into consecutive equal-token segments (eight by default) and each
segment is annotated in two calls:

1. Pass 1 lists the directions in the segment, with no roles, given the directions found in
   earlier segments (also without roles).
2. Pass 2 gives exactly one role (``new_approach`` / ``continuation`` / ``verification``) to each
   pass-1 direction, given the segment text and the earlier directions with their roles.

Separating the passes stops the role an annotator has in mind from changing how finely it splits
the work.
"""

from __future__ import annotations

from typing import Any

DIRECTION_DEFINITION = r"""WHAT A DIRECTION IS
We define a direction as a distinct, high-level, single line of work toward solving the problem or
(more typically) a substantial subproblem. A direction has a single purpose: one thing the model is
trying to establish, construct, compute, or check. Examples of purposes: "prove that the greedy algorithm is
optimal", "find a counterexample with three vertices", "reduce the problem to the case n = 2^k",
"bound the error term by an integral", "check the claimed recurrence on n = 3".

- A direction starts when the model takes up a purpose and ends when it achieves it, abandons it, or
  switches to a different purpose.
- A direction is not an individual step of algebra or computation; such steps belong to the
  direction they serve and should not be split into directions of their own.
- One purpose per direction. If the purpose changes, start a new direction, even if the overall
  approach is the same. Do not merge two purposes because each is short, and do not split one
  purpose because it is long.
- If the model leaves a purpose and later comes back to it, list the return as a separate direction.
- Treat every kind of work the same way: trying something new, carrying on with earlier work, and
  checking earlier work are all split by the same rule."""


PASS1_SYSTEM_PROMPT = r"""You are outlining the high-level structure of a chain of thought on a mathematical problem.

The chain of thought is split into consecutive segments of equal length, given to you one at a
time. For the current segment, list the directions it contains, in the order they appear.

""" + DIRECTION_DEFINITION + r"""

EARLIER DIRECTIONS
You are given the directions found in earlier segments. Use them to keep names consistent: if work in
the current segment carries on an earlier direction, list it again for this segment and you may reuse
its title. Do not judge whether a direction is new, continued, or a check; only identify it.

Lines of the form <<< ... >>> mark the start of a new model call within a harness; they are not
reasoning, and a new call is not by itself a new direction.

The overlap from the previous segment is for context only: do not list directions from it.

For each direction give a short title and a one- or two-sentence summary of its purpose and what the
model does in this segment."""


PASS1_USER = """# PROBLEM
{problem}

# DIRECTIONS FROM EARLIER SEGMENTS
{earlier}

{overlap}# CURRENT SEGMENT ({k})
{chunk}

List the directions in the current segment, in order."""


# Role definitions and decision rule shared by pass 2 (CoT segments) and the LOrE round labeler
# (``make_round_prompt``), so both label directions by exactly the same standard.
ROLE_DEFINITIONS = r"""- new_approach: a new direction of work, aimed at tackling the problem from scratch with a new
  approach, or making progress on a subproblem using a new strategy or idea. Includes introducing new
  techniques, lemmas, problem-solving strategies and approaches, or introducing new subgoals.
- continuation: a direction that carries out or refines a previous direction and its results without
  introducing a new strategy, idea or technique. Includes directions for fixing errors, completing
  proofs, tightening arguments, or otherwise executing on the obvious next steps of an existing
  direction.
- verification: checking, stress-testing, validating, or refuting prior work."""


ROLE_DECISION_RULES = r"""HOW TO DECIDE
Ask these questions in order and stop at the first yes:
1. Is the direction checking, testing, or trying to refute a claim, construction, or calculation that
   already exists in earlier work? Then it is verification.
2. Does the direction bring in an idea that does not appear in any earlier direction: a technique,
   representation, construction, reduction, lemma, kind of argument, or subgoal? Then it is
   new_approach.
3. Otherwise it is continuation.

CLARIFICATIONS
- The test for new_approach is whether the idea is new, not whether the goal is new. A new idea used on
  the same subproblem, within the same overall strategy, is new_approach. Many directions in a row can
  target the same bottleneck with different ideas; each different idea is new_approach.
- Switching from trying to prove something to trying to refute it, or the reverse, is new_approach.
- Taking up a new subgoal is new_approach, including a subgoal handed over at the start of a new model
  call.
- Trying out a candidate approach for the first time, to see whether it can work, is not verification.
  It is new_approach if the approach is new, or continuation if it is already in play. Checking it after
  it has been developed is verification.
- If a direction contains several ideas and at least one of them is new, label it new_approach.
- When a direction both extends earlier work and brings in a genuinely new idea, label it new_approach."""


PASS2_SYSTEM_PROMPT = (
    r"""You are classifying the directions of a chain of thought on a mathematical problem.

The chain of thought is split into consecutive segments of equal length, given to you one at a time.
The directions in the current segment have already been identified and numbered. Give each numbered
direction exactly one of three roles. Do not add, remove, merge, or split directions.

"""
    + ROLE_DEFINITIONS
    + "\n\n"
    + ROLE_DECISION_RULES
    + r"""

EARLIER DIRECTIONS
You are given the directions from earlier segments with their roles. Use them, and the segment text,
to decide whether each idea is new or already in play. Returning to an earlier approach is
continuation, unless it comes back with a new idea; then it is new_approach. Apply the same standard
to every direction in the segment.

Lines of the form <<< ... >>> mark the start of a new model call within a harness; they are not
reasoning. A new call is not by itself a new direction: judge the work that follows it."""
)


PASS2_USER = """# PROBLEM
{problem}

# DIRECTIONS FROM EARLIER SEGMENTS (with roles)
{earlier_with_roles}

# CURRENT SEGMENT ({k})
{chunk}

# DIRECTIONS IN THE CURRENT SEGMENT
{numbered_directions}

Give one role for each numbered direction, in the same order."""


def format_earlier_directions(prior_nodes: list[Any], *, with_roles: bool) -> str:
    """Render the directions of earlier segments, one per line."""
    if not prior_nodes:
        return "(none: this is the first segment)"
    if with_roles:
        return "\n".join(
            f"- [segment {n.octile}, {n.role}] {n.title}: {n.summary}" for n in prior_nodes
        )
    return "\n".join(f"- [segment {n.octile}] {n.title}: {n.summary}" for n in prior_nodes)


def make_pass1_prompt(
    *, problem: str, prior_nodes: list[Any], segment: int, overlap_text: str, chunk_text: str
) -> str:
    overlap = (
        f"# END OF PREVIOUS SEGMENT (context only)\n{overlap_text}\n\n" if overlap_text else ""
    )
    return PASS1_USER.format(
        problem=problem,
        earlier=format_earlier_directions(prior_nodes, with_roles=False),
        overlap=overlap,
        k=segment,
        chunk=chunk_text,
    )


def make_pass2_prompt(
    *, problem: str, prior_nodes: list[Any], segment: int, chunk_text: str, directions: list[Any]
) -> str:
    numbered = "\n".join(f"{i}. {d.title}: {d.summary}" for i, d in enumerate(directions, 1))
    return PASS2_USER.format(
        problem=problem,
        earlier_with_roles=format_earlier_directions(prior_nodes, with_roles=True),
        k=segment,
        chunk=chunk_text,
        numbered_directions=numbered,
    )


# ----- LOrE orchestrator directions: pass 2 only ------------------------------------------------
# In a LOrE run the directions are explicit: in every round the orchestrator hands each executor one
# direction brief. Those briefs are the directions, so pass 1 (finding directions) is skipped and only
# pass 2 runs, one call per round, with the same role definitions and decision rule as above.
ROUND_SYSTEM_PROMPT = (
    r"""You are classifying the directions proposed by an orchestrator working on a mathematical problem.

The orchestrator works in rounds. In each round it assigns several directions, each a brief handed
to a separate executor; the executors of a round run in parallel. Directions are named
"Exploration Rx", where R is the round (starting from 0) and x is the slot (a, b, c, ...), and a brief
may refer to earlier explorations by these names. You see the briefs only, not the executors' work.

You are given one round at a time. Each brief in the current round is one direction; they have
already been numbered. Give each numbered direction exactly one of three roles. Do not add, remove,
merge, or split directions.

"""
    + ROLE_DEFINITIONS
    + "\n\n"
    + ROLE_DECISION_RULES
    + r"""

EARLIER DIRECTIONS
You are given the directions from earlier rounds with their roles. Use them to decide whether each
idea is new or already in play. Returning to an earlier approach is continuation, unless it comes back
with a new idea; then it is new_approach. Directions in the same round are proposed in parallel: judge
each one against the earlier rounds, not against the other directions of its round. Apply the same
standard to every direction in the round."""
)


ROUND_USER = """# PROBLEM
{problem}

# DIRECTIONS FROM EARLIER ROUNDS (with roles)
{earlier_with_roles}

# DIRECTIONS IN THE CURRENT ROUND (round {r})
{numbered_directions}

Give one role for each numbered direction, in the same order."""


def make_round_prompt(
    *, problem: str, prior: list[dict[str, Any]], round_idx: int, directions: list[dict[str, Any]]
) -> str:
    """User prompt for one LOrE round. ``prior`` and ``directions`` hold ``id``/``text`` (+ ``role``)."""
    earlier = (
        "\n\n".join(f"[{d['id']}, {d['role']}] {d['text']}" for d in prior)
        if prior
        else "(none: this is the first round)"
    )
    numbered = "\n\n".join(f"{i}. [{d['id']}] {d['text']}" for i, d in enumerate(directions, 1))
    return ROUND_USER.format(
        problem=problem, earlier_with_roles=earlier, r=round_idx, numbered_directions=numbered
    )
