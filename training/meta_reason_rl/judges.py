"""Correctness judging routed on the dataset's ``score_type``.

The RL training dataset mixes two kinds of problem, and a single judge prompt
cannot grade both:

``rubric``  proof problems with a point rubric. Graded by ``CorrectnessJudge``
            using ``prompts/correctness_judge.txt``: reward = score / max_score.
``binary``  short-answer problems (ArxivMath) with a reference answer and no rubric.
            Graded Correct / Incorrect by ``BinaryAnswerJudge``: reward is 0.0 or 1.0.

The binary prompt is ``training/meta_reason_rl/prompts/binary_answer_judge.txt``.
``ScoreTypeJudge`` is the router the rollout manager holds in place of a bare
``CorrectnessJudge``: same ``score`` / ``aclose`` surface, plus ``score_type``.
"""
from __future__ import annotations

import asyncio
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from inference.judges.judge_binary import parse_verdict
from training.meta_reason_rl.judge import CorrectnessJudge

logger = logging.getLogger(__name__)

RUBRIC = "rubric"
BINARY = "binary"
SCORE_TYPES = (RUBRIC, BINARY)

BINARY_PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "binary_answer_judge.txt"
_PROMPT_FIELDS = ("question", "gold", "response")


def normalize_score_type(value: Any, default: str = RUBRIC) -> tuple[str, bool]:
    """``(score_type, recognised)``. A missing value is the default and recognised
    (older datasets have no such column); an unknown one is the default and NOT."""
    text = str(value or "").strip().lower()
    if not text:
        return default, True
    return (text, True) if text in SCORE_TYPES else (default, False)


class BinaryAnswerJudge(CorrectnessJudge):
    """Correct / Incorrect against a reference answer -> reward 1.0 / 0.0.

    Transport, retry and blocking behaviour are ``CorrectnessJudge``'s; only the
    prompt and the reply parser differ. ``prompt_path`` (not the rubric judge's
    ``correctness_prompt_path``) overrides the template, so a config that inherits
    the rubric judge's settings can never hand this judge the rubric prompt.
    """

    def __init__(self, judge_cfg: dict[str, Any]):
        cfg = dict(judge_cfg or {})
        cfg["correctness_prompt_path"] = cfg.pop("prompt_path", None) or str(BINARY_PROMPT_PATH)
        super().__init__(cfg)
        # The template is filled with str.format on every call. Prove NOW that it
        # takes exactly these fields: an unknown placeholder or an unescaped brace
        # would otherwise raise inside a rollout coroutine, which ends the
        # fully-async job with exit status 0.
        try:
            self.template.format(**dict.fromkeys(_PROMPT_FIELDS, ""))
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                f"binary judge prompt {cfg['correctness_prompt_path']} must use only the "
                f"placeholders {_PROMPT_FIELDS} and escape literal braces as {{{{ }}}}: {exc!r}"
            ) from exc

    def build_prompt(self, problem: str, rubric: str, reference: str, answer: str) -> str:
        # ``rubric`` is unused: a binary problem is graded on its final answer alone.
        return self.template.format(question=problem, gold=reference.strip(), response=answer)

    def parse_reply(self, content: str) -> dict[str, Any]:
        correct, reason = parse_verdict(content)
        if reason.startswith("unparsed:"):
            logger.warning("[binary-judge] could not parse verdict")
            return {"reward": self.on_error_score, "judge_score": 0.0, "judge_max_score": 1.0,
                    "ok": False, "content": content}
        score = 1.0 if correct else 0.0
        return {"reward": score, "judge_score": score, "judge_max_score": 1.0,
                "ok": True, "content": content}

    async def score(self, problem: str, rubric: str, reference: str, answer: str) -> dict[str, Any]:
        if not (reference or "").strip():
            # Nothing to compare against. Never raise from here: an exception escaping
            # a rollout coroutine ends the fully-async job with exit status 0.
            logger.error("[binary-judge] binary problem has no reference answer; scoring %s",
                         self.on_error_score)
            return {"reward": self.on_error_score, "judge_score": 0.0, "judge_max_score": 1.0,
                    "ok": False, "content": "<error: no reference answer>"}
        return await super().score(problem, rubric, reference, answer)


class ScoreTypeJudge:
    """Dispatch ``score`` to the judge registered for a problem's ``score_type``."""

    def __init__(self, judges: dict[str, CorrectnessJudge]):
        missing = [t for t in SCORE_TYPES if t not in judges]
        if missing:
            raise ValueError(f"no judge configured for score_type(s) {missing}")
        self.judges = dict(judges)

    @classmethod
    def from_config(cls, rubric_judge: CorrectnessJudge, base_cfg: dict[str, Any],
                    binary_cfg: dict[str, Any]) -> "ScoreTypeJudge":
        """``rubric_judge`` is reused as built by the base manager. The binary judge
        inherits ``base_cfg`` (endpoint, auth, retries, blocking) and overlays
        ``binary_cfg``; the rubric prompt path is dropped, not inherited."""
        cfg = {k: v for k, v in dict(base_cfg or {}).items() if k != "correctness_prompt_path"}
        cfg.update(dict(binary_cfg or {}))
        return cls({RUBRIC: rubric_judge, BINARY: BinaryAnswerJudge(cfg)})

    async def score(self, problem: str, rubric: str, reference: str, answer: str,
                    score_type: str = RUBRIC) -> dict[str, Any]:
        return await self.judges[score_type].score(problem, rubric, reference, answer)

    async def aclose(self) -> None:
        await asyncio.gather(*(j.aclose() for j in self.judges.values()), return_exceptions=True)


# ----------------------------------------------------------------------------
# Startup validation of a dataset's routing columns.
#
# Startup checks on the materialized RL dataset's judge-routing columns.
#
# ``meta_reason_rl.data`` copies ``score_type`` / ``source`` into each row's
# ``extra_info`` (``meta_reason_data.extra_info_columns``); the v5 manager routes the
# correctness judge on ``score_type``. A value it cannot route, or a problem its judge
# cannot grade, must stop the run at startup: raised from inside a rollout coroutine it
# would end the fully-async job with exit status 0 instead.
# ----------------------------------------------------------------------------


def _paths(files: Any) -> list[str]:
    if not files:
        return []
    if isinstance(files, str):
        return [files]
    return [str(f) for f in files]


def check_score_types(files: Any, *, default: str = RUBRIC, max_reported: int = 5) -> Counter:
    """Count problems per score type in verl-format parquet file(s); raise on a row the
    judges cannot serve. A row with no ``score_type`` takes ``default`` (datasets that
    predate the column, e.g. the rubric-only proofbench val set)."""
    import pyarrow.parquet as pq

    counts: Counter = Counter()
    problems: list[str] = []
    for path in _paths(files):
        table = pq.read_table(path, columns=["extra_info", "reward_model"])
        for i, row in enumerate(table.to_pylist()):
            info = row.get("extra_info") or {}
            score_type, recognised = normalize_score_type(info.get("score_type"), default)
            counts[score_type] += 1
            if not recognised:
                problems.append(f"{path} row {i}: unknown score_type {info.get('score_type')!r}")
            elif score_type == BINARY and not str(info.get("reference_answer") or "").strip():
                problems.append(f"{path} row {i}: binary problem without a reference answer")
            elif score_type == RUBRIC and not str(
                    (row.get("reward_model") or {}).get("ground_truth") or "").strip():
                problems.append(f"{path} row {i}: rubric problem without a rubric")
    if problems:
        shown = "; ".join(problems[:max_reported])
        raise ValueError(f"{len(problems)} problem(s) the v5 judges cannot grade: {shown}")
    return counts


__all__ = ["RUBRIC", "BINARY", "SCORE_TYPES", "BINARY_PROMPT_PATH", "normalize_score_type",
           "BinaryAnswerJudge", "ScoreTypeJudge", "check_score_types"]
