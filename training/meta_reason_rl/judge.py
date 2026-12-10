"""Reusable correctness-judge helper (shared by reward.py and flat_rollout.py).

Grades a candidate answer against a rubric via a hosted LLM judge: the judge
reports <max_score>M</max_score> + <score>N</score>; reward = N/M in [0,1].
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("LORE_LOGGING_LEVEL", "WARN"))

# Capture the whole block between the tags, then pull the first number out of it.
# Robust to the model echoing the prompt's literal placeholders (e.g. "<final_score>7N</final_score>"),
# units ("7 points"), or stray whitespace.
_FINALSCORE_RE = re.compile(r"<final_score>(.*?)</final_score>", re.IGNORECASE | re.DOTALL)
_MAXSCORE_RE = re.compile(r"<max_score>(.*?)</max_score>", re.IGNORECASE | re.DOTALL)
_NUM_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")

DEFAULT_PROMPT_PATH = Path(__file__).parent / "prompts" / "correctness_judge.txt"


def post_think(text: str) -> str | None:
    """Text after the LAST ``</think>`` (terminal answer). None if absent."""
    if "</think>" not in text:
        return None
    return text.rsplit("</think>", 1)[1].strip()


def parse_correctness(content: str) -> tuple[float | None, float, float]:
    """Parse <max_score>/<final_score> → (reward in [0,1], score, max_score).

    Returns (None, .., ..) if tags missing or max_score <= 0. Takes the FIRST
    match of each tag (the prompt instructs the judge that parsing uses the
    first instance of each block).
    """
    s = _FINALSCORE_RE.findall(content)
    m = _MAXSCORE_RE.findall(content)
    if not s or not m:
        return None, 0.0, 0.0
    s_num = _NUM_RE.search(s[0])   # first instance of each tag (per prompt), first number inside
    m_num = _NUM_RE.search(m[0])
    if not s_num or not m_num:
        return None, 0.0, 0.0
    score, max_score = float(s_num.group()), float(m_num.group())
    if max_score <= 0:
        return None, score, max_score
    return max(0.0, min(score / max_score, 1.0)), score, max_score


def build_correctness_prompt(template: str, problem: str, rubric: str,
                             reference: str, answer: str) -> str:
    """Fill the judge template. Sentinels:
      <<question>>       ← problem
      <<student_answer>> ← the model's terminal answer (graded)
      <<answer>>         ← reference solution (optional; "(none provided)" if empty)
      <<rubric>>         ← rubric
    """
    ref = reference.strip() if (reference and reference.strip()) else "(none provided)"
    return (template
            .replace("<<question>>", problem)
            .replace("<<student_answer>>", answer)
            .replace("<<answer>>", ref)
            .replace("<<rubric>>", rubric))


class CorrectnessJudge:
    """Thin async wrapper: prompt build → JudgeClient call → parse → reward."""

    def __init__(self, judge_cfg: dict[str, Any]):
        self.cfg = dict(judge_cfg or {})
        self.reasoning_effort = self.cfg.get("reasoning_effort", "medium")
        self.max_output_tokens = int(self.cfg.get("max_output_tokens", 4096))
        # temperature / top_p may be set to null in YAML to OMIT the param entirely
        # (some backends 400 on default 0.0; OpenAI reasoning models 400 on temp != 1).
        # JudgeClient.chat already treats None as "skip this kwarg in the body".
        _t = self.cfg.get("temperature", 0.0)
        self.temperature = float(_t) if _t is not None else None
        _p = self.cfg.get("top_p", 1.0)
        self.top_p = float(_p) if _p is not None else None
        self.on_error_score = float(self.cfg.get("on_error_score", 0.0))
        # When True, treat NO-RESPONSE failures (network / 5xx / 429 / timeout) as
        # recoverable: after JudgeClient's internal retries are exhausted, sleep with
        # capped exponential backoff and retry the whole call FOREVER. Each rollout
        # step's asyncio.gather then blocks until every branch's judge succeeds, so
        # training never progresses on poisoned (judge-error → reward 0) signal.
        #   - 4xx (auth/config) is still bubbled to on_error_score so a config bug
        #     doesn't infinite-loop.
        #   - Parse failures (judge responded but output isn't gradable) still go to
        #     on_error_score — that's a real model-side signal, not a judge outage.
        self.block_on_failure = bool(self.cfg.get("block_on_failure", False))
        self.block_retry_initial_s = float(self.cfg.get("block_retry_initial_s", 5.0))
        self.block_retry_max_s = float(self.cfg.get("block_retry_max_s", 60.0))
        prompt_path = self.cfg.get("correctness_prompt_path") or str(DEFAULT_PROMPT_PATH)
        self.template = Path(prompt_path).read_text()

        # JudgeClient owns an aiohttp session + asyncio.Semaphore, both bound to
        # the event loop they're first used in. verl's async rollout runs EACH
        # generate_sequences in a fresh event loop, so a client built once and
        # reused would hit "Event loop is closed" from step 2 onward. We therefore
        # (re)build the client lazily, bound to the *current* running loop, and
        # rebuild whenever the loop changes. See _client_for_loop.
        self._client_kwargs = dict(
            endpoint_url=self.cfg["endpoint_url"],
            model=self.cfg["model"],
            api_key_env=self.cfg.get("api_key_env", "LLM_JUDGE_API_KEY"),
            headers=dict(self.cfg.get("headers", {}) or {}),
            timeout_s=float(self.cfg.get("timeout_s", 180.0)),
            max_retries=int(self.cfg.get("max_retries", 3)),
            retry_backoff_s=float(self.cfg.get("retry_backoff_s", 2.0)),
            max_concurrency=int(self.cfg.get("max_concurrency", 64)),
            # OpenAI reasoning models (o-series / gpt-5-*) need "max_completion_tokens";
            # vLLM/gpt-oss use "max_tokens" (the default). Set per judge in config.
            max_tokens_param=str(self.cfg.get("max_tokens_param", "max_tokens")),
        )
        self._client = None
        self._client_loop = None

    def _client_for_loop(self):
        """Return a JudgeClient bound to the currently-running event loop,
        rebuilding it (fresh session + semaphore) if the loop has changed."""
        import asyncio as _asyncio

        from training.meta_reason_rl.http_client import JudgeClient

        try:
            loop = _asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._client is None or self._client_loop is not loop:
            # The old client's session/semaphore belong to a now-dead loop; drop
            # it (GC closes the socket; an "Unclosed session" warning is benign).
            self._client = JudgeClient(**self._client_kwargs)
            self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        """Close the current loop's client session *before* the loop ends, so the
        connector's keep-alive sockets don't get torn down later on a dead loop
        (which spews benign-but-noisy 'Event loop is closed' tracebacks). Call at
        the end of each generate_sequences while its loop is still running."""
        c, self._client, self._client_loop = self._client, None, None
        if c is not None:
            try:
                await c.close()
            except Exception:  # noqa: BLE001
                pass

    def build_prompt(self, problem: str, rubric: str, reference: str, answer: str) -> str:
        """The judge's user turn. Subclasses with another template override this."""
        return build_correctness_prompt(self.template, problem, rubric, reference, answer)

    def parse_reply(self, content: str) -> dict[str, Any]:
        """Judge reply -> result dict. An ungradable reply is ``on_error_score`` with
        ``ok=False`` (a real model-side signal, unlike a transport failure)."""
        reward, score, max_score = parse_correctness(content)
        if reward is None:
            logger.warning("[judge] could not parse score")
            return {"reward": self.on_error_score, "judge_score": score, "judge_max_score": max_score, "ok": False, "content": content}
        return {"reward": reward, "judge_score": score, "judge_max_score": max_score, "ok": True, "content": content}

    async def score(self, problem: str, rubric: str, reference: str, answer: str) -> dict[str, Any]:
        """Return {reward, judge_score, judge_max_score, ok}.

        Parse failures → on_error_score (real model-side signal). Network/5xx
        failures: when ``block_on_failure`` is True, sleep with capped exponential
        backoff and retry forever until the judge responds (rollout step blocks);
        when False (legacy), return on_error_score after JudgeClient's internal
        retries are exhausted.
        """
        prompt = self.build_prompt(problem, rubric, reference, answer)
        backoff = self.block_retry_initial_s
        while True:
            try:
                res = await self._client_for_loop().chat_with_semaphore(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_output_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    reasoning_effort=self.reasoning_effort,
                )
                content = res.get("content", "") or ""
                break
            except PermissionError as exc:
                # 4xx — never retry (auth/malformed). Surface as on_error_score so a
                # genuine config bug fails loudly instead of looping forever.
                logger.error("[judge] HTTP 4xx (non-retryable): %s", exc)
                return {"reward": self.on_error_score, "judge_score": 0.0, "judge_max_score": 0.0, "ok": False, "content": f"<error: {exc}>"}
            except Exception as exc:  # noqa: BLE001
                # Transient (5xx / 429 / timeout / conn refused). JudgeClient has
                # already exhausted its internal retries by now.
                if not self.block_on_failure:
                    logger.warning("[judge] call failed (block_on_failure=False): %s", exc)
                    return {"reward": self.on_error_score, "judge_score": 0.0, "judge_max_score": 0.0, "ok": False, "content": f"<error: {exc}>"}
                logger.warning(
                    "[judge] transient failure; sleeping %.0fs then retrying (block_on_failure=True): %s",
                    backoff, exc,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, self.block_retry_max_s)
                continue

        return self.parse_reply(content)
