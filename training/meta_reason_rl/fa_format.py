"""Final-answer (FA) output parser and format validation for LOrE RL.

``read_fa`` turns a decoded FA generation into the text the judge grades, or names
the single reason it cannot:

``truncated``       no ``</think>``: the turn ran off its token budget.
``summary_tags``    a ``<summary>`` / ``</summary>`` tag after ``</think>``.
``empty_answer``    nothing to grade after ``</think>``.

Tag splitting delegates to ``inference.lore.parsers.split_fa_attribution`` so
RL reward parsing and offline evaluation judges stay consistent.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from inference.lore.parsers import split_fa_attribution

TRUNCATED = "truncated"
SUMMARY_TAGS = "summary_tags"
ATTRIBUTION_MISSING = "attribution_missing"
ATTRIBUTION_MALFORMED = "attribution_malformed"
EMPTY_ANSWER = "empty_answer"
FORMAT_FAULTS = (SUMMARY_TAGS, ATTRIBUTION_MISSING, ATTRIBUTION_MALFORMED, EMPTY_ANSWER)
FAULTS = (TRUNCATED, *FORMAT_FAULTS)

# ``<summary`` / ``</summary`` in any case, closed or not. Deliberately NOT the looser
# ``<\s*/?\s*summary`` of the direction check: the tags are single special tokens, so a
# confused policy emits them verbatim (241 of 241 hits in the v5 gather were canonical),
# whereas whitespace after ``<`` is what ordinary prose looks like ("n < summary
# statistic"). A wrongly zeroed sound answer costs more than a missed oddity, which the
# correctness judge still grades.
_SUMMARY_TAG_LIKE_RE = re.compile(r"</?summary\b", re.IGNORECASE)
# Rollouts decode with skip_special_tokens=False (the scaffold tags are special
# tokens), which also keeps Qwen's EOS. It is transport framing, not answer text.
_TRAILING_IM_END_RE = re.compile(r"\s*<\|im_end\|>\s*$")


@dataclass(frozen=True)
class FAReadout:
    """What an FA generation yielded. ``answer`` is set iff ``fault`` is ``None``."""

    answer: str | None
    attribution: str | None
    fault: str | None


def is_format_fault(fault: str | None) -> bool:
    return fault in FORMAT_FAULTS


def read_fa(fa_text: str, *, require_attribution: bool = False,
            forbid_summary_tags: bool = True) -> FAReadout:
    """Split a decoded FA generation into its public answer, or name its fault."""
    if "</think>" not in fa_text:
        return FAReadout(None, None, TRUNCATED)
    # Same boundary as ``split_think``: the think trace ends at the FIRST close tag.
    body = _TRAILING_IM_END_RE.sub("", fa_text.partition("</think>")[2]).strip()
    if forbid_summary_tags and _SUMMARY_TAG_LIKE_RE.search(body):
        return FAReadout(None, None, SUMMARY_TAGS)
    attribution, answer, status = split_fa_attribution(body)
    if status == "absent":
        if require_attribution:
            return FAReadout(None, None, ATTRIBUTION_MISSING)
    elif status != "ok":  # empty | misplaced | malformed
        return FAReadout(None, attribution, ATTRIBUTION_MALFORMED)
    if not answer:
        return FAReadout(None, attribution, EMPTY_ANSWER)
    return FAReadout(answer, attribution, None)


# --------------------------------------------------------------------------- #
# The lenient (parsing) readout
# --------------------------------------------------------------------------- #
# A paired block, then an unpaired opening tag and everything after it (the trailing
# recap that 523 of 529 depth-0 responses ended with), then a stray closing tag.
_SUMMARY_BLOCK_RE = re.compile(r"<summary\b[^>]*>.*?</summary\s*>", re.IGNORECASE | re.DOTALL)
_SUMMARY_OPEN_TO_END_RE = re.compile(r"<summary\b[^>]*>.*\Z", re.IGNORECASE | re.DOTALL)
_SUMMARY_STRAY_CLOSE_RE = re.compile(r"</summary\s*>", re.IGNORECASE)


@dataclass(frozen=True)
class LenientFAReadout:
    """``answer`` is set iff ``fault`` is ``None``."""

    answer: str | None
    attribution: str | None
    fault: str | None
    has_attribution: bool
    has_summary: bool


def strip_summary_blocks(text: str) -> str:
    text = _SUMMARY_BLOCK_RE.sub("", text)
    text = _SUMMARY_OPEN_TO_END_RE.sub("", text)
    return _SUMMARY_STRAY_CLOSE_RE.sub("", text).strip()


def read_fa_lenient(fa_text: str, *, require_attribution: bool = False,
                    forbid_summary_tags: bool = False) -> LenientFAReadout:
    """Find the public answer in an FA generation whose wrapper format is not scored.

    * no ``</think>``            the turn ran off its token budget -> ``truncated``
    * ``<attribution>`` present  parsed out (``split_fa_attribution``, as in ``read_fa``)
    * ``<summary>`` present      parsed out, including an unpaired opening tag and the recap
                                 that follows it
    * nothing left to grade      ``empty_answer``
    * otherwise                  everything after ``</think>`` goes to the judge

    ``has_attribution`` / ``has_summary`` come back on every readout so wrapper adherence
    stays measurable after it has stopped being punished. ``require_attribution`` /
    ``forbid_summary_tags`` still fault as in ``read_fa``, so this is a superset of it.
    """
    if "</think>" not in fa_text:
        return LenientFAReadout(None, None, TRUNCATED, False, False)
    # Same boundary as read_fa: the think trace ends at the FIRST close tag.
    body = _TRAILING_IM_END_RE.sub("", fa_text.partition("</think>")[2]).strip()
    has_summary = bool(_SUMMARY_TAG_LIKE_RE.search(body))
    if forbid_summary_tags and has_summary:
        return LenientFAReadout(None, None, SUMMARY_TAGS, False, True)

    # ``proof`` already has the block removed for every status; for a broken tag sequence
    # it is only the text BEFORE the first tag, so private reasoning never reaches a judge.
    attribution, proof, status = split_fa_attribution(body)
    has_attribution = status != "absent"
    if status == "absent" and require_attribution:
        return LenientFAReadout(None, None, ATTRIBUTION_MISSING, False, has_summary)
    if status not in ("absent", "ok") and (require_attribution or forbid_summary_tags):
        return LenientFAReadout(None, attribution, ATTRIBUTION_MALFORMED, True, has_summary)

    answer = strip_summary_blocks(proof)
    if not answer:
        return LenientFAReadout(None, attribution, EMPTY_ANSWER, has_attribution, has_summary)
    return LenientFAReadout(answer, attribution, None, has_attribution, has_summary)


__all__ = ["FAReadout", "FAULTS", "FORMAT_FAULTS", "TRUNCATED", "SUMMARY_TAGS",
           "ATTRIBUTION_MISSING", "ATTRIBUTION_MALFORMED", "EMPTY_ANSWER",
           "LenientFAReadout", "is_format_fault", "read_fa", "read_fa_lenient",
           "strip_summary_blocks"]
