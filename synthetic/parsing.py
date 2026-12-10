"""Small, provider-independent parsing and hashing helpers."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, is_dataclass
from typing import Any

_BAD_JSON_ESCAPE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')
_LATEX_CONTROL_WORD = re.compile(r"(?<!\\)\\([A-Za-z]+)")
_AMBIGUOUS_JSON_CONTROL_WORD = re.compile(r"(?<!\\)\\([bfnrt][A-Za-z]+)")

# These LaTeX control words begin with a character that JSON treats as a valid
# one-letter escape. Without an explicit repair, ``\\beta`` silently decodes as
# a backspace followed by ``eta`` and ``\\theta`` silently decodes as a tab
# followed by ``heta``. Commands beginning with any other letter are handled by
# ``_BAD_JSON_ESCAPE`` because they make the JSON invalid rather than silently
# changing its meaning.
_AMBIGUOUS_LATEX_COMMANDS = frozenset(
    {
        "backslash",
        "backepsilon",
        "backprime",
        "backsim",
        "backsimeq",
        "bar",
        "because",
        "begin",
        "beta",
        "beth",
        "between",
        "bf",
        "big",
        "bigcap",
        "bigcirc",
        "bigcup",
        "bigodot",
        "bigoplus",
        "bigotimes",
        "bigsqcup",
        "bigstar",
        "bigtriangledown",
        "bigtriangleup",
        "biguplus",
        "bigvee",
        "bigwedge",
        "binom",
        "bmod",
        "boldmath",
        "boldsymbol",
        "bot",
        "bowtie",
        "box",
        "boxed",
        "brace",
        "brack",
        "breve",
        "bullet",
        "bumpeq",
        "fbox",
        "fcolorbox",
        "flat",
        "forall",
        "frac",
        "frown",
        "nabla",
        "natural",
        "ne",
        "nearrow",
        "neg",
        "neq",
        "newcommand",
        "newline",
        "newpage",
        "ncong",
        "nexists",
        "ngeq",
        "ngeqslant",
        "ngtr",
        "ni",
        "nleftarrow",
        "nleftrightarrow",
        "nleq",
        "nleqslant",
        "nless",
        "nmid",
        "nocite",
        "noindent",
        "nolimits",
        "not",
        "notin",
        "notni",
        "nparallel",
        "nprec",
        "npreceq",
        "nrightarrow",
        "nsim",
        "nsubset",
        "nsubseteq",
        "nsucc",
        "nsucceq",
        "nsupset",
        "nsupseteq",
        "ntriangleleft",
        "ntrianglelefteq",
        "ntriangleright",
        "ntrianglerighteq",
        "nu",
        "numberwithin",
        "nvDash",
        "nvdash",
        "nVdash",
        "nVDash",
        "rangle",
        "rbrace",
        "rbrack",
        "rceil",
        "ref",
        "renewcommand",
        "rfloor",
        "rho",
        "right",
        "rightarrow",
        "rightharpoondown",
        "rightharpoonup",
        "rightleftarrows",
        "rightleftharpoons",
        "rightrightarrows",
        "rm",
        "rmod",
        "root",
        "rule",
        "tag",
        "tan",
        "tanh",
        "tau",
        "text",
        "textbf",
        "textit",
        "textrm",
        "textsf",
        "texttt",
        "tfrac",
        "therefore",
        "theta",
        "thickapprox",
        "thicksim",
        "thinspace",
        "tilde",
        "times",
        "tiny",
        "to",
        "top",
        "triangle",
        "triangledown",
        "triangleleft",
        "trianglelefteq",
        "triangleq",
        "triangleright",
        "trianglerighteq",
        "tt",
        "underbrace",
        "underline",
        "uparrow",
        "upsilon",
    }
)


def stable_json(value: Any) -> str:
    if is_dataclass(value):
        value = asdict(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def stable_hash(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


THINK_CLOSE = "</think>"


def extract_json(text: str) -> dict[str, Any]:
    """Extract the answer JSON object, tolerating unescaped LaTeX slashes.

    DeepSeek reports commonly contain prose or a fenced object, and mathematical
    strings often contain ``\\gamma`` rather than valid JSON ``\\\\gamma``.  The
    repair is deliberately limited to invalid JSON escapes.

    A reasoning model's response is stored as ``<think>...</think>answer``, and
    inside the reasoning it routinely sketches the object it is about to emit.
    Scanning the whole response returns the *first* balanced object, which is
    that draft rather than the answer — silently substituting a sketch for the
    real output wherever the draft happens to satisfy the schema.  So parse the
    durable post-``</think>`` answer first and only fall back to the whole
    response when it contains no JSON at all.
    """

    if THINK_CLOSE in text:
        answer = text.rsplit(THINK_CLOSE, 1)[1]
        # Falling back to the whole response is safe only when the durable
        # answer contains no object at all. If it contains a malformed or
        # truncated object, accepting a schema-valid draft from private
        # reasoning silently substitutes the wrong answer and prevents retry.
        if "{" in answer:
            return _extract_json_from(answer)
    return _extract_json_from(text)


def _repair_json_latex(candidate: str) -> str:
    """Escape likely LaTeX commands without guessing through ambiguity.

    JSON accepts ``\\b``, ``\\f``, ``\\n``, ``\\r`` and ``\\t`` as control
    escapes.  Consequently an unescaped TeX command such as ``\\tfrac`` is
    syntactically valid JSON but silently decodes to a tab followed by ``frac``.
    Known TeX control words are repaired.  An unknown lower-case control word
    beginning with one of those letters is rejected so the caller retries the
    model instead of storing changed mathematics.  Ordinary paragraph escapes
    such as ``\\nThe`` remain untouched.
    """

    def repair_ambiguous(match: re.Match[str]) -> str:
        command = match.group(1)
        if command in _AMBIGUOUS_LATEX_COMMANDS:
            return "\\\\" + command
        return match.group(0)

    repaired = _LATEX_CONTROL_WORD.sub(repair_ambiguous, candidate)
    repaired = _BAD_JSON_ESCAPE.sub(r"\\\\", repaired)
    ambiguous = next(
        (
            match.group(1)
            for match in _AMBIGUOUS_JSON_CONTROL_WORD.finditer(repaired)
            if len(match.group(1)) > 1 and match.group(1)[1].islower()
        ),
        None,
    )
    if ambiguous:
        raise ValueError(
            f"ambiguous JSON escape or unescaped LaTeX command: \\{ambiguous}"
        )
    return repaired


def _has_ambiguous_n_escape(candidate: str) -> bool:
    """Return whether raw JSON contains an unresolved lower-case ``\\n...``.

    Once decoded, this is indistinguishable from an intended JSON newline
    followed by lower-case prose.  Accepting it would silently corrupt unknown
    TeX commands, so the ambiguous raw fallback must fail closed.  Models can
    still encode an in-string line break unambiguously as ``\\u000a`` or start
    the text following ``\\n`` with an upper-case character.
    """

    return any(
        len(match.group(1)) > 1
        and match.group(1).startswith("n")
        and match.group(1)[1].islower()
        for match in _AMBIGUOUS_JSON_CONTROL_WORD.finditer(candidate)
    )


def _reject_decoded_controls(value: Any) -> None:
    """Reject control characters that signal a silently decoded TeX command."""

    if isinstance(value, str):
        controls = sorted({ord(char) for char in value if char in "\b\f\r\t"})
        if controls:
            raise ValueError(
                "decoded JSON contains suspicious control characters: "
                + ", ".join(f"U+{code:04X}" for code in controls)
            )
    elif isinstance(value, dict):
        for child in value.values():
            _reject_decoded_controls(child)
    elif isinstance(value, list):
        for child in value:
            _reject_decoded_controls(child)


def _extract_json_from(text: str) -> dict[str, Any]:
    stripped = text.strip()
    candidates = [stripped]
    for start, char in enumerate(text):
        if char != "{":
            continue
        depth = 0
        quoted = False
        escaped = False
        for end in range(start, len(text)):
            char = text[end]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : end + 1])
                    break

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            repaired = _repair_json_latex(candidate)
        except ValueError as exc:
            # Common n-prefixed TeX commands are repaired above. Unknown
            # lower-case n-prefixed sequences fail closed: syntax alone cannot
            # distinguish an intended ``\\nqueries`` from an unescaped command
            # such as ``\\notag`` without risking silent mathematical damage.
            last_error = exc
            if _has_ambiguous_n_escape(candidate):
                # ``json.loads`` would accept this by converting ``\\n`` to a
                # newline, destroying any unknown n-prefixed TeX control word.
                # There is no syntax-only way to distinguish the two intents.
                continue
            repaired = candidate
        # The targeted repair is safe to try first: unlike the old broad regex,
        # it leaves legitimate escapes such as ``\nThe`` untouched while
        # protecting common commands such as ``\beta`` that json.loads would
        # otherwise accept as control characters.
        for variant in dict.fromkeys((repaired, candidate)):
            try:
                parsed = json.loads(variant)
            except json.JSONDecodeError as exc:
                last_error = exc
                continue
            if isinstance(parsed, dict):
                try:
                    _reject_decoded_controls(parsed)
                except ValueError as exc:
                    last_error = exc
                    continue
                return parsed
    raise ValueError("no valid JSON object in model output") from last_error


def maybe_extract_json(text: str) -> dict[str, Any] | None:
    try:
        return extract_json(text)
    except ValueError:
        return None


# --- degenerate-repetition detection ------------------------------------------
#
# DeepSeek occasionally fails to enter reasoning at all: it closes the reasoning
# block after a few hundred characters, arrives in the answer channel with
# nothing worked out, and locks into a loop -- "Need Need Need...", ". \n. \n",
# "Now.\n\nNow." -- until it hits the token cap. Observed on ~5% of executions in
# a 32-problem run, at every layer including layer 0, and with perfectly healthy
# inputs, so it is not caused by context length or by degenerate upstream text.
#
# It matters because F3 has no structural requirement beyond a completed
# reasoning block and non-empty text, so a 449k-character loop is accepted,
# summarised by F4, and enters the visible frontier every later layer reads.
# The structured phases fail loudly instead, but only after burning the full
# retry budget on ~90k-token generations.
#
# Detection is alignment-free: count how many distinct fixed-length substrings a
# window contains. Natural prose repeats almost no exact 24-character window, so
# the ratio sits near 1.0; a loop reuses a handful, so it collapses toward 0.
# Measured over 624 real generations (F0/F3/F4/F5/MR/FA), every degenerate text
# scored below 0.01 and the most repetitive legitimate text scored 0.652, so the
# threshold has a wide margin on both sides and cost no false positives.
REPETITION_WINDOW = 4000
REPETITION_SHINGLE = 24
REPETITION_MIN_CHARS = 4000
REPETITION_MAX_RATIO = 0.15
# Windows overlap.  Scanning only windows aligned to multiples of
# ``REPETITION_WINDOW`` let a burst straddle a boundary and leave every aligned
# window half-clean, hence above the ratio: four degenerate F3 outputs were
# accepted this way in a 128-problem run, three of them carrying the loop into
# the durable report and on into the frontier.
#
# A window is flagged only when the whole of it is degenerate, so detection
# needs a run of at least ``REPETITION_WINDOW`` characters no matter how fine
# the stride; the stride decides only whether a window can be *placed* inside
# such a run.  Stepping by ``S`` catches every run of ``REPETITION_WINDOW + S``
# characters or more.  At 500 that is 4,500 -- measured to catch every known
# accepted degeneration, including one whose loop was narrow enough for a
# 1,000-character stride to step over it.
REPETITION_STRIDE = REPETITION_WINDOW // 8


def _distinct_ratio(window: str, shingle: int = REPETITION_SHINGLE) -> float:
    if len(window) <= shingle:
        return 1.0
    seen = {window[i : i + shingle] for i in range(len(window) - shingle)}
    return len(seen) / (len(window) - shingle)


def repetitive_tail(
    text: str,
    *,
    max_ratio: float = REPETITION_MAX_RATIO,
    window: int = REPETITION_WINDOW,
) -> str | None:
    """Return a sample when the *trailing* window looks degenerate.

    The batch check below scans aligned windows of a finished response.  A loop
    runs to the token cap, so waiting for the response wastes tens of thousands
    of tokens per attempt on a generation already known to be worthless.  This
    variant judges only the newest window so a streaming caller can abandon the
    request as soon as the loop is established.

    It is strictly an early exit, never a verdict: a stream that is not aborted
    still passes through ``find_repetition`` once complete, so aborting early
    can only save work and can never change which texts are rejected.  A false
    positive therefore costs one retry rather than a discarded good sample.
    """

    if len(text) < window:
        return None
    chunk = text[-window:]
    if _distinct_ratio(chunk) < max_ratio:
        return " ".join(chunk[:120].split())
    return None


def find_repetition(
    text: str,
    *,
    max_ratio: float = REPETITION_MAX_RATIO,
    min_chars: int = REPETITION_MIN_CHARS,
    window: int = REPETITION_WINDOW,
    stride: int = REPETITION_STRIDE,
) -> str | None:
    """Return a sample of the repeated text, or None if nothing looks degenerate.

    Short outputs are never judged: a loop always runs to the token cap, so
    requiring length costs no detections and removes any chance of flagging a
    legitimately terse answer.

    Windows overlap by ``stride`` and the final window is always the last
    ``window`` characters, so no position escapes examination.  Stepping by a
    whole window instead both missed bursts that straddled a boundary and left
    up to ``window - 1`` trailing characters unscanned -- and a loop that starts
    near the end lives entirely in that tail.
    """

    if not text or len(text) < min_chars:
        return None
    starts = list(range(0, max(len(text) - window, 0) + 1, stride))
    if starts[-1] != len(text) - window and len(text) > window:
        starts.append(len(text) - window)
    for start in starts:
        chunk = text[start : start + window]
        if _distinct_ratio(chunk) < max_ratio:
            return " ".join(chunk[:120].split())
    return None
