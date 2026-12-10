"""Layer judgments and bounded trajectory reward shaping; no process rewards."""
from __future__ import annotations

import asyncio
import json
import logging
import math
from pathlib import Path
from typing import Any

from training.meta_reason_rl.http_client import OutputLimitError
from training.meta_reason_rl.judge import CorrectnessJudge

LOG = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).parent / "prompts" / "direction_judge.txt"
# Everything the reward uses is now PER DIRECTION. The judge walks the directions
# in order and sets `progresses` from two tests: is the attempt credible, and is it
# already covered by an EARLIER direction in the same layer. Within-layer overlap is
# therefore folded into `progresses` instead of being a separate layer-level flag,
# and redundancy-vs-frontier is folded into test 1 ("gratuitous rechecking...").
# No layer-level booleans remain, so there are no penalty weights left either.
FLAGS = ()
REASONS = ()
CATEGORIES = ("new", "developing", "verification")
WEIGHTS = ()
BONUS = "progress_bonus_per_direction"
DIRECTION_KEYS = {"index", "category", "progresses", "reason"}
# Config keys whose judgments no longer exist. Fail closed rather than silently
# ignoring a weight someone set expecting it to bite.
REMOVED_WEIGHTS = ("unproductive_penalty", "frontier_redundancy_penalty",
                   "within_layer_redundancy_penalty")


def penalty_weights(config: dict) -> tuple[()]:
    """No judge-driven penalties remain; only the deterministic minimum-count one."""
    for key in REMOVED_WEIGHTS:
        if float(config.get(key, 0.0)):
            raise ValueError(
                f"{key} no longer has a judgment behind it: within-layer overlap and "
                f"frontier rechecking are folded into each direction's `progresses`, "
                f"which {BONUS} rewards. Set {key} to 0.0")
    return ()


def progress_bonus(config: dict) -> float:
    """Reward added per direction the judge marks as making progress."""
    value = float(config.get(BONUS, 0.0))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{BONUS} must be finite and nonnegative")
    if value and not config.get("enabled", False):
        raise ValueError(f"A nonzero {BONUS} requires direction_judge.enabled=true")
    return value


UNTIL = "progress_bonus_until_step"


def progress_bonus_until_step(config: dict) -> int | None:
    """Last policy step (exclusive) at which the progress bonus is paid; None = always.

    The step is the training step a rollout is being collected for, as reported by the
    backend (``manager.set_policy_step``)."""
    value = config.get(UNTIL)
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{UNTIL} must be a nonnegative integer or null")
    return value


def minimum_direction_config(config: dict) -> tuple[int, float]:
    minimum = config.get("min_directions", 2)
    weight = float(config.get("too_few_directions_penalty", 0.0))
    if type(minimum) is not int or minimum < 1:
        raise ValueError("min_directions must be a positive integer")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("too_few_directions_penalty must be finite and nonnegative")
    return minimum, weight


def too_few_directions_fraction(counts: list[int], minimum: int) -> float:
    """Generated valid nonempty layers only; independent of judge availability."""
    return sum(count < minimum for count in counts) / len(counts) if counts else 0.0


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate direction-judge JSON key: {key}")
        result[key] = value
    return result


def parse_direction_judgment(content: str, num_directions: int) -> dict[str, Any]:
    """Strict schema: invalid judge output must never become a policy penalty."""
    if num_directions < 1:
        raise ValueError("Only nonempty direction sets are judged")
    result = json.loads(content.strip(), object_pairs_hook=_unique_object)
    if not isinstance(result, dict) or set(result) != {"directions"}:
        raise ValueError("Direction judge returned the wrong top-level schema")
    directions = result["directions"]
    if not isinstance(directions, list) or len(directions) != num_directions:
        raise ValueError("Direction judge must classify every direction exactly once")
    indices = []
    for row in directions:
        if not isinstance(row, dict) or set(row) != DIRECTION_KEYS:
            raise ValueError("Invalid direction classification schema")
        if type(row["index"]) is not int or row["category"] not in CATEGORIES:
            raise ValueError("Invalid direction index/category")
        if type(row["progresses"]) is not bool:
            raise ValueError("Each direction requires a JSON boolean 'progresses'")
        if not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError("Each direction classification requires a reason")
        indices.append(row["index"])
    if sorted(indices) != list(range(1, num_directions + 1)):
        raise ValueError("Direction indices must cover 1..N exactly once")
    result["directions"] = sorted(directions, key=lambda row: row["index"])
    return result


def trajectory_penalties(judgments: list[dict], weights: tuple[float, float, float]) -> dict[str, float]:
    """Mean over scored generated layers, summing enabled components per layer.

    Frozen prefix, terminal empty MR, and malformed MR are not scored layers.
    Classifications never enter the reward. No division by enabled flag count:
    a configured weight keeps the same meaning when another component is enabled.
    """
    return {}


def trajectory_bonus(judgments: list[dict], bonus: float, max_directions: int = 0) -> float:
    """Mean over scored layers of (bonus x directions that progress in that layer).

    Bonuses ADD within a layer -- three progressing directions at 0.05 is 0.15 for
    that layer -- then average over layers, mirroring the penalty denominator so
    a deeper trajectory is neither rewarded nor punished for its length. Frozen
    prefixes, terminal empty MR and malformed MR are not scored layers.

    ``max_directions`` caps the PAYOUT at the directions that are actually executed
    (``meta_reasoning.max_directions_per_layer``), while the judge still SEES and
    scores the complete proposed set. Without the cap, proposals past it are free
    money: they cost MR tokens, are never executed, never enter the frontier, and
    so can be re-proposed in the next layer and paid a second time -- the judge's
    within-layer overlap test only looks inside one layer, and its frontier test
    cannot see an exploration that never happened. Judgments are index-sorted by
    the parser, so slicing takes the executed prefix.
    """
    if not judgments or not bonus:
        return 0.0

    def _count(judgment: dict) -> int:
        rows = judgment["directions"]
        if max_directions and max_directions > 0:
            rows = rows[:max_directions]
        return sum(d["progresses"] for d in rows)

    return bonus * sum(_count(j) for j in judgments) / len(judgments)


class DirectionJudge(CorrectnessJudge):
    """Reuse the existing loop-local HTTP client/lifecycle, with a strict new rubric.

    Normal operation uses one call per layer. Transport retries use JudgeClient;
    invalid structured output gets bounded retries, then raises. No failure is
    silently translated into a judgment, a reward, or a skipped denominator term.
    """

    def __init__(self, config: dict):
        config = dict(config)
        config["correctness_prompt_path"] = config.get("prompt_path") or str(PROMPT_PATH)
        super().__init__(config)
        self.parse_retries = int(config.get("parse_retries", 2))
        if self.parse_retries < 0:
            raise ValueError("direction_judge.parse_retries must be nonnegative")

    async def score(self, problem: str, frontier: str, directions: list[str]) -> dict[str, Any]:
        if not directions:
            raise ValueError("Do not call the direction judge for an empty terminal MR")
        payload = json.dumps({
            "problem": problem, "frontier": frontier,
            "directions": [{"index": i + 1, "text": text} for i, text in enumerate(directions)],
        }, ensure_ascii=False)
        parse_failures = 0
        backoff = self.block_retry_initial_s
        while True:
            try:
                response = await self._client_for_loop().chat_with_semaphore(
                    messages=[{"role": "system", "content": self.template},
                              {"role": "user", "content": payload}],
                    max_tokens=self.max_output_tokens,
                    temperature=self.temperature, top_p=self.top_p,
                    reasoning_effort=self.reasoning_effort,
                )
            except OutputLimitError as exc:
                # Ran out of output budget before the verdict: same as an unparseable reply.
                if parse_failures >= self.parse_retries:
                    raise ValueError("Direction judge output invalid after bounded retries") from exc
                parse_failures += 1
                continue
            except PermissionError:
                raise  # Authentication/configuration errors are not policy failures.
            except Exception:
                if not self.block_on_failure:
                    raise
                LOG.warning("Direction judge unavailable; retrying in %.1fs", backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self.block_retry_max_s)
                continue
            content = response.get("content", "") or ""
            try:
                judgment = parse_direction_judgment(content, len(directions))
            except (ValueError, TypeError) as exc:
                if parse_failures >= self.parse_retries:
                    raise ValueError("Direction judge output invalid after bounded retries") from exc
                parse_failures += 1
                continue
            return {"judgment": judgment, "content": content, "parse_retries": parse_failures}
