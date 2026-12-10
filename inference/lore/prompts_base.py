"""Prompt layer for an UNTRAINED base model driving the v4 scaffold.

The v4 prompt set is a set of *triggers*: one-line reminders ("Take stock of the
exploration so far and decide what to investigate next") that work only because
the model was midtrained on tens of thousands of turns in exactly that shape. A
base Qwen3.5-9B has never seen it. Handed a v4 trigger it does not know that
``<direction>`` blocks are the control signal, that an empty direction list means
"stop", or that ``Rationale:``/``Core result:`` are parsed literals -- so every
layer dies with no_summary and the run measures nothing.

This module states the protocol instead of assuming it. Same scaffold, same
frontier rendering, same parsers -- only the instructions differ, which is what
makes "base model in the v4 scaffold" a control for "v4 midtrain in the v4
scaffold" rather than a different experiment.

Three facts about the base tokenizer shaped this file:

  * ``<direction>``/``<summary>`` are NOT tokens in the base vocabulary (v4 added
    4 special tokens on top; the base encodes ``<direction>`` as the three
    ordinary tokens ``<``/``direction``/``>``). That is fine: every parser is a
    regex over decoded text, so the literal string is all that is required. It
    does mean the model cannot lean on a single-token habit and must be told the
    exact spelling.
  * ``<think>``/``</think>`` ARE in the base vocabulary, and the base chat
    template already appends ``<think>\n`` after the assistant opener, so
    thinking is on by default and generation begins inside the think block.
    Crucially, the instructions NEVER SPELL EITHER TAG. An early version said
    "close the ``</think>`` tag"; the model then discussed the tag by name while
    reasoning about its instructions, and because ``post_think`` splits on the
    LAST occurrence, each incidental mention moved the split point. One smoke
    trajectory's parsed output was the fragment ``' tag". Usually I use `'`` --
    which parses as zero directions and so reads as a deliberate termination.
    That silently truncated exploration to 1-2 layers. The tags are a closed
    vocabulary the model already handles natively, so the instructions describe
    the phase ("end your reasoning") rather than naming it.
  * The parsers read only post-``</think>`` text, so a model that never closes
    the block emits nothing parseable no matter how good the reasoning was.
    Every role's instructions make closing it an explicit step.

Layout differs from v4 deliberately. v4 renders problem -> frontier -> trigger,
which is fine for a model that already knows its role. A base model needs to know
what it is reading BEFORE it reads a multi-thousand-token exploration record, so
each turn here is: orientation -> data -> precise output contract. Putting the
format contract last is also where it is most likely to be obeyed.

Implements the same *prompt-module protocol* as ``inference.lore.prompts``:
``MR/E/FA_TRIGGER``, ``NO_PREV``, ``Exploration``, ``LAYER_BASE``,
``SUMMARY_LABEL_RE``, ``summary_label``, ``render_frontier`` and
``render_user_{mr,e,fa}``.
"""
from __future__ import annotations

from inference.lore.prompts import Exploration
from inference.lore.prompts import (
    LAYER_BASE,
    NO_PREV,
    SUMMARY_LABEL_RE,
    render_frontier,
    summary_block,
    summary_label,
)

# Each role gets its own orientation before the problem and exploration record;
# the output contract remains last. There is no separate system preamble.
MR_PREAMBLE = """\
You are an orchestrator agent. You have been given a difficult reasoning
problem, and you can use execution subagents to explore possible approaches.

You may be given context about what was explored in earlier rounds and what
the subagents found. Use it to decide what remains to be established. Each turn
is independent: the context below is the only record of earlier work you can
rely on.

You do not have access to any tools, and you cannot call subagents directly.
Instead, propose directions for the subagents to explore, as specified below.
The system sends each direction to a separate subagent and adds its report to
the exploration record. When enough has been established for a complete
solution, you can stop exploring; a separate final-answer step will write it.

The context appears below as "Exploration so far". Each entry is labelled like
"Exploration 0a" (layer 0, first direction of that layer) and describes the
direction explored, what was found, why it mattered, and the core result. Use
these findings to guide the next decision, but check important claims rather
than assuming every subagent report is infallible.\
"""

E_PREAMBLE = """\
You are an execution agent. Your task is to help solve a difficult reasoning
problem. An orchestrator agent is coordinating execution agents and has tasked
you with exploring one specific direction.

You may be given context about earlier explorations and what other execution
agents found. Use it to inform your work, but focus on the direction assigned
to you. Other execution agents work independently. Your report will be added
to the exploration record for the orchestrator and later agents. Treat earlier
reports as useful context, not as infallible proofs.\
"""

FA_PREAMBLE = """\
You are a final-answer agent. An orchestrator agent and execution agents have
explored a difficult reasoning problem. You have been tasked with writing its
final answer using the problem and the exploration record below.

Use the earlier findings critically, but make your answer complete and
standalone: its reader will not see the exploration record.\
"""

# --------------------------------------------------------------------------
# Orchestrator (MR role).
#
# Two contract points carry the run. (1) Directions are explored in PARALLEL by
# workers who cannot see each other, so a direction that depends on a sibling's
# outcome is wasted compute -- the v4 corpus enforces this implicitly, here it
# has to be said. (2) Zero direction tags is the ONLY termination signal the
# orchestrator understands; a base model left to guess will write "we are done"
# *and* propose directions anyway, and the run then never terminates early.
#
# The stop instruction avoids naming the tag in a way that invites echoing it:
# parsers.directions_format_ok treats even a malformed "<direction " in the stop
# rationale as a failed tag rather than a clean termination.
# --------------------------------------------------------------------------
MR_TRIGGER = """\
YOUR JOB THIS TURN: decide whether to stop exploring or give the execution
subagents useful directions to explore next.

Take stock of the exploration so far and decide what to investigate next.

First reason privately: what has actually been established, what is still
missing to solve the problem, and which next moves are most promising. Reason
at a high level about the problem and the exploration strategy rather than
trying to solve it directly; delegate detailed proof attempts, calculations,
and checks to the execution subagents. When you have decided, end your
reasoning and write your decision after it. ONLY what you write after your
reasoning reaches the system; anything left inside it is discarded.

TO STOP EXPLORING, when the record already contains enough reliable information
to write a complete solution: after your reasoning, write one short paragraph
explaining why the exploration is sufficient. Do not write the full solution in
this turn, and do not write any tags at all. Output containing no direction
block is the signal to stop and move to the separate final-answer step, so use
it deliberately -- and do not use it while the problem is still open.

TO CONTINUE EXPLORING, write only direction blocks after your reasoning, in
this exact format:

<direction>
A self-contained description of one concrete line of attack.
</direction>
<direction>
A second, independent line of attack.
</direction>

Rules for directions:
  - Propose between 1 and 4 of them; 2 or 3 is usually right.
  - Each is handed to a SEPARATE worker who works ALONE and CANNOT see the other
    directions or their results. So each must stand on its own, and none may
    depend on what another one finds. Split by independent idea, never into
    sequential steps of one idea.
  - Be specific and actionable. Name the construction, lemma, bound, invariant,
    substitution, or case split to pursue, and say what to do with it. "Think
    about the geometry" is useless; "show the incentre lies on line XY by
    computing both in barycentric coordinates" is a direction.
  - Do not re-propose something the record already explored. Build on it or go
    somewhere new.
  - Spell both tags exactly as shown above, in lower case.
  - After your reasoning, write nothing except the direction blocks themselves:
    no preamble, no headings, no numbering, no commentary between or after them.\
"""

# --------------------------------------------------------------------------
# Executor.
#
# "Layer N:" is the v4 corpus label. SUMMARY_LABEL_RE strips any Layer <digits>
# prefix when the summary is parsed back into a frontier entry, so a wrong N is
# harmless -- worth saying, because a base model told to emit an index it cannot
# know will otherwise burn reasoning trying to derive it.
#
# The "Rationale:"/"Core result:" literals are NOT decoration: _split_summary_
# parts locates them by regex to cut the block into three fields. Miss them and
# the whole body collapses into `detailed` with empty rationale/core_result.
# --------------------------------------------------------------------------
E_TRIGGER = """\
YOUR JOB THIS TURN: explore exactly ONE direction, shown above under
"Direction to explore". Carry it out carefully and report the concrete result.

Stay focused on the assigned direction. If it fails, identify the specific
obstruction rather than substituting a different approach: a precise account of
why an approach breaks is genuinely useful to the system, and a silent change of
subject is not, because the orchestrator will believe your direction was tried.

First do the actual work privately: compute, construct, verify, attempt the
proof. When you are done, end your reasoning and write your report after it.
ONLY the report is kept; work left inside your reasoning is discarded, so
anything later layers need must be restated in the report.

After your reasoning, write exactly one summary block and nothing else:

<summary>
Layer N: A detailed, self-contained account of what you established. State
results precisely, together with the hypotheses they depend on. This is the ONLY
record of your work that later layers will see, so include what they would need
to build on it: explicit constructions, bounds, identities, counterexamples, or
the exact point where the argument breaks down.

Rationale: Why this matters for the original problem -- what it unlocks, what it
rules out, or what it suggests trying next.

Core result: One or two sentences giving the single most important takeaway.
</summary>

Rules:
  - Replace N with the layer this exploration belongs to: the layer after the
    last one shown in the record above, or 0 if the record is empty. If you are
    unsure, any number is acceptable -- the label is stripped when your summary
    is filed.
  - All three parts are required, in this order. The labels "Rationale:" and
    "Core result:" must appear exactly as written, each starting its own line:
    they are how the block is split into fields.
  - Spell both tags exactly as shown above, in lower case.
  - Report only what you actually established. If the direction failed or only
    partly worked, say so plainly and state where it stopped. Do not present a
    hoped-for result as a proved one -- later layers cannot check your work and
    will build on whatever you claim.\
"""

# --------------------------------------------------------------------------
# Final answer. Kept close to the v4 wording: the standalone requirement is a
# grading constraint (a judge sees only problem + answer), not a scaffold one,
# so it must survive the rewrite unchanged in substance.
# --------------------------------------------------------------------------
FA_TRIGGER = """\
YOUR JOB THIS TURN: write the FINAL ANSWER.

Exploration is over. Using the exploration above, write the complete and
detailed standalone answer to the original problem.

First reason privately: assemble the pieces into a single argument, check it is
complete, and fill any gaps yourself. When you are ready, end your reasoning and
write the answer after it. ONLY the answer is submitted.

Your answer will be read and graded on its own, by a reader who sees the problem
and your answer and nothing else. Therefore:
  - Do not refer to the exploration record, directions, layers, explorations, or
    any assistance, and do not mention that exploration happened. Phrases like
    "as found in Layer 1" are meaningless to the reader and will be marked wrong.
  - Give the complete argument, not a report on one. Define your notation, prove
    the intermediate claims you rely on, and carry the reasoning to a conclusion.
    A correct result with the proof left in the record scores as unproved.
  - Do not re-derive dead ends. Present the argument that works, cleanly.
  - If the exploration did not settle the problem, still write the strongest
    complete answer you can, and be clear about exactly what you have and have
    not proved rather than papering over the gap.\
"""


def render_user_mr(problem: str, frontier_text: str, trigger: str = MR_TRIGGER) -> str:
    return (
        f"{MR_PREAMBLE}\n\n"
        f"Problem:\n{problem.strip()}\n\n"
        f"Exploration so far:\n{frontier_text.strip()}\n\n"
        f"{trigger.strip()}"
    )


def render_user_e(problem: str, frontier_text: str, direction: str,
                  trigger: str = E_TRIGGER) -> str:
    return (
        f"{E_PREAMBLE}\n\n"
        f"Problem:\n{problem.strip()}\n\n"
        f"Exploration so far:\n{frontier_text.strip()}\n\n"
        f"Direction to explore:\n{direction.strip()}\n\n"
        f"{trigger.strip()}"
    )


def render_user_fa(problem: str, frontier_text: str, trigger: str = FA_TRIGGER) -> str:
    return (
        f"{FA_PREAMBLE}\n\n"
        f"Problem:\n{problem.strip()}\n\n"
        f"Exploration so far:\n{frontier_text.strip()}\n\n"
        f"{trigger.strip()}"
    )


__all__ = [
    "MR_TRIGGER", "E_TRIGGER", "FA_TRIGGER", "MR_PREAMBLE",
    "E_PREAMBLE", "FA_PREAMBLE", "NO_PREV",
    "Exploration", "LAYER_BASE", "SUMMARY_LABEL_RE", "summary_label",
    "summary_block", "render_frontier", "render_user_mr", "render_user_e",
    "render_user_fa",
]
