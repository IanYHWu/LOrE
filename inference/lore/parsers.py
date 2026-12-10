"""Parsing for the midtrain_v3 meta-reasoning format.

Each SFT'd step is ``<think>...</think>`` followed by a post-think body whose
shape depends on the role:

  - **MR**:   post-think holds zero or more ``<direction>...</direction>`` blocks.
              *Zero directions is the termination signal* — the model has decided
              no further exploration is worthwhile.
  - **E**:    post-think holds one ``<summary>...</summary>`` block with three
              labelled parts (detailed / Rationale / Core result).
  - **FA / terminate**: post-think is free text (the solution, or the model's
              rationale for stopping).

IMPORTANT: ``<direction>``, ``</direction>``, ``<summary>``, ``</summary>`` are
SPECIAL TOKENS in the mrtags tokenizer. vLLM must decode with
``skip_special_tokens=False`` (see ``inference.lore.orchestrator``) or these tags vanish
from the decoded text and nothing here will match.
"""
from __future__ import annotations

import re

_DIRECTION_RE = re.compile(r"<direction>(.*?)</direction>", re.IGNORECASE | re.DOTALL)
_SUMMARY_RE = re.compile(r"<summary>(.*?)</summary>", re.IGNORECASE | re.DOTALL)
# The local Qwen tokenizer preserves this EOS because direction tags are also
# special tokens and decoding must use skip_special_tokens=False.  Accept exactly
# one genuine, case-sensitive terminal marker; duplicates or lookalikes remain
# model output and therefore fail exact coverage.
_TRAILING_IM_END_RE = re.compile(r"\s*<\|im_end\|>\s*$")
# A zero-tag post-think body is the intentional termination signal, but malformed
# attempts such as ``<direction >`` must not masquerade as a tag-free termination.
_DIRECTION_TAG_LIKE_RE = re.compile(r"<\s*/?\s*direction\b", re.IGNORECASE)
# 3-part summary labels, exactly as emitted in training:
#   "Step N: <detailed>\n\nRationale: <rationale>\n\nCore result: <core>"
# The leading label is CORPUS-SPECIFIC — v3 trains "Step N:", v4 trains
# "Layer N:" (synthetic/rendering.py:summary_block) — while earlier runs
# frontier renders the BARE detailed text after "Found:" in both. Callers pass
# their prompt module's ``SUMMARY_LABEL_RE``; the v3 pattern stays the default
# so every existing call site is unchanged.
_STEP_RE = re.compile(r"^\s*Step\s+\d+\s*:\s*", re.IGNORECASE)
_RATIONALE_RE = re.compile(r"\bRationale\s*:", re.IGNORECASE)
_CORE_RE = re.compile(r"\bCore result\s*:", re.IGNORECASE)
_ATTR_OPEN = "<attribution>"
_ATTR_CLOSE = "</attribution>"
_ATTR_TAG_LIKE_RE = re.compile(r"<\s*/?\s*attribution\b", re.IGNORECASE)


def post_think(text: str) -> str:
    """Content after the last ``</think>`` (the model's 'spoken' output)."""
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


def split_think(raw: str) -> tuple[str, str]:
    """Return ``(thinking, post_think)``. If no ``</think>``, thinking='' and
    post_think is the whole (stripped) string.

    Tolerates the opening ``<think>`` being absent (some chat templates emit it
    as part of the generation prompt, so it never appears in the completion).
    """
    if "</think>" not in raw:
        return "", raw.strip()
    head, _, tail = raw.partition("</think>")
    head = head.lstrip()
    if head.lower().startswith("<think>"):
        head = head[len("<think>"):]
    return head.strip(), tail.strip()


def split_fa_attribution(post_think_text: str) -> tuple[str | None, str, str]:
    """Return ``(attribution, proof, status)`` from an FA post-think body.

    V5 puts one attribution block before the public proof; V3/V4 have none.
    Only a single, properly paired block is accepted. Malformed blocks are
    conservatively excluded from the proof so their private reasoning never
    reaches an answer judge. With the default ``keep_raw=True``, the original
    output remains available in the trajectory for auditing.
    """
    body = post_think_text.strip()
    n_open = body.count(_ATTR_OPEN)
    n_close = body.count(_ATTR_CLOSE)
    tag_positions = [match.start() for match in _ATTR_TAG_LIKE_RE.finditer(body)]
    if not tag_positions:
        return None, body, "absent"

    opening = body.find(_ATTR_OPEN)
    closing = body.find(_ATTR_CLOSE)
    if n_open == n_close == 1 and opening < closing and tag_positions == [opening, closing]:
        before = body[:opening]
        attribution = body[opening + len(_ATTR_OPEN):closing].strip()
        after = body[closing + len(_ATTR_CLOSE):]
        proof = (before + after).strip()
        if not attribution:
            status = "empty"
        elif before.strip():
            status = "misplaced"
        else:
            status = "ok"
        return attribution, proof, status

    # A broken tag sequence has no trustworthy boundary. Keep only any proof
    # that preceded the first tag; never pass the ambiguous tail to a judge.
    return None, body[:tag_positions[0]].strip(), "malformed"


def extract_directions(raw: str) -> list[str]:
    """All ``<direction>...</direction>`` bodies in the post-think text, in order.

    An empty list is the *termination* signal: the MR step proposed no further
    directions, so exploration should stop and the final-answer step run.
    """
    return [m.strip() for m in _DIRECTION_RE.findall(post_think(raw))]


def directions_format_ok(raw: str) -> bool:
    """Whether the post-think text is an EXACTLY well-formed MR output.

    Valid MR outputs are exactly:
      - zero direction tags of either kind (voluntary termination — the
        post-think is then a free-text stop rationale), or
      - the post-think consists SOLELY of n >= 1 complete non-empty
        ``<direction>...</direction>`` blocks plus whitespace: matching
        open/close counts AND no text outside the blocks. This rejects the
        ``<direction><direction>...`` spam mode, stray/unclosed/nested tags,
        empty bodies, and prose wrapped around otherwise-valid blocks.

    Checked on the same region ``extract_directions`` reads (post-think), so tag
    text inside the think trace is ignored.
    """
    # Direction tags are special tokens, so callers intentionally decode with
    # ``skip_special_tokens=False``.  That also preserves Qwen's normal EOS
    # marker.  It is transport framing rather than post-think MR content and
    # must not make an otherwise exact direction-only response fail coverage.
    text = _TRAILING_IM_END_RE.sub("", post_think(raw))
    lower = text.lower()
    n_open = lower.count("<direction>")
    n_close = lower.count("</direction>")
    if n_open == 0 and n_close == 0:
        return _DIRECTION_TAG_LIKE_RE.search(text) is None
    matches = list(_DIRECTION_RE.finditer(text))
    # Count check catches what span coverage can't: a nested open INSIDE a
    # matched body (e.g. "<direction>a<direction>b</direction>") spans cleanly
    # but has 2 opens / 1 close.
    if n_open != n_close or len(matches) != n_open:
        return False
    if not all(m.group(1).strip() for m in matches):
        return False
    pos = 0
    for m in matches:
        if text[pos:m.start()].strip():
            return False
        pos = m.end()
    return not text[pos:].strip()


def extract_summary(raw: str, *, label_re: re.Pattern | None = None) -> dict | None:
    """Parse the last ``<summary>`` block into
    ``{"detailed", "rationale", "core_result"}``.

    Returns ``None`` if no ``<summary>`` tag is present. Sub-parts that can't be
    located fall back to empty strings (the detailed part absorbs the remainder),
    so a malformed-but-present summary still yields usable frontier content.

    ``label_re`` is the corpus's leading detailed-summary label (see
    ``_STEP_RE``); pass ``prompts.SUMMARY_LABEL_RE`` from the prompt module in
    use. ``None`` keeps the v3 ``Step N:`` default.
    """
    blocks = _SUMMARY_RE.findall(post_think(raw))
    if not blocks:
        return None
    return _split_summary_parts(blocks[-1].strip(), label_re=label_re)


def _split_summary_parts(body: str, *, label_re: re.Pattern | None = None) -> dict:
    detailed, rationale, core = body, "", ""
    m_rat = _RATIONALE_RE.search(body)
    m_core = _CORE_RE.search(body)
    if m_rat:
        detailed = body[: m_rat.start()]
        if m_core and m_core.start() > m_rat.end():
            rationale = body[m_rat.end() : m_core.start()]
            core = body[m_core.end() :]
        else:
            rationale = body[m_rat.end() :]
    elif m_core:
        detailed = body[: m_core.start()]
        core = body[m_core.end() :]
    detailed = (label_re or _STEP_RE).sub("", detailed.strip()).strip()
    return {
        "detailed": detailed,
        "rationale": rationale.strip(),
        "core_result": core.strip(),
    }


__all__ = ["post_think", "split_think", "extract_directions", "extract_summary"]
