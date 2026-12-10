"""Async logical routing across OpenAI Responses and hosted vLLM chat APIs."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ModelRoute, RunConfig
from .parsing import (
    REPETITION_WINDOW,
    THINK_CLOSE,
    find_repetition,
    maybe_extract_json,
    repetitive_tail,
)
from .structured import validate_schema

Messages = Sequence[Mapping[str, Any]]
Transport = Callable[..., Awaitable[Any]]


@dataclass
class GenerationResult:
    text: str = ""
    parsed: dict[str, Any] | None = None
    ok: bool = True
    attempts: int = 1
    call_id: str = ""
    route: str = ""
    provider: str = ""
    model: str = ""
    # "stop" | "length" | "" -- "length" means the cap was hit, so the response
    # is a fragment of the one the model intended to produce.
    finish_reason: str = ""
    sampling_params: dict[str, Any] = field(default_factory=dict)
    # ``usage_available`` means at least one provider returned an authoritative
    # usage block. ``usage_estimated`` means at least one attempt instead uses
    # the explicitly heuristic client-side estimate (currently an intentionally
    # aborted vLLM stream). ``usage_incomplete`` means some attempt has neither.
    # The flags can be combined, which makes retry aggregates honest: exact and
    # estimated attempts are distinguishable from a wholly exact call.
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
    # One category per *failed* attempt, in order.  A call that succeeds on its
    # second try records the reason the first try was rejected; without this the
    # cost of retries is visible (tokens, latency) but its cause is not, and
    # only the final error of a wholly failed call survives.  See
    # ``_failure_category`` for the closed set.
    attempt_errors: list[str] = field(default_factory=list)
    error: str | None = None
    # Text of the final attempt when every attempt failed.  Kept separate from
    # `text` so nothing mistakes a failure for a success, but kept at all so a
    # failure can be diagnosed: without it a record stores that something went
    # wrong and nothing about what came back.
    failed_text: str = ""


class _PartialGenerationError(ValueError):
    """Retryable failure that retains observable output and token accounting."""

    def __init__(self, message: str, partial: GenerationResult) -> None:
        super().__init__(message)
        self.partial = partial


def _messages(value: str | Messages) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    return [dict(message) for message in value]


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                parts.append(str(item.get("text", item.get("content", ""))))
            else:
                parts.append(str(getattr(item, "text", "")))
        return "".join(parts)
    return str(content or "")


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _usage(raw: Any) -> dict[str, int | bool]:
    """Extract the common Responses/chat token accounting contract.

    Output tokens include reasoning tokens for billing purposes. The separate
    reasoning count is a diagnostic subset and must not be added again when
    estimating cost.
    """

    if isinstance(raw, GenerationResult):
        return {
            "available": raw.usage_available,
            "estimated": raw.usage_estimated,
            "input": raw.input_tokens,
            "cached_input": raw.cached_input_tokens,
            "output": raw.output_tokens,
            "reasoning": raw.reasoning_tokens,
            "total": raw.total_tokens,
        }
    usage = _field(raw, "usage")
    if usage is None:
        return {
            "available": False,
            "estimated": False,
            "input": 0,
            "cached_input": 0,
            "output": 0,
            "reasoning": 0,
            "total": 0,
        }
    input_tokens = int(
        _field(usage, "input_tokens", _field(usage, "prompt_tokens", 0)) or 0
    )
    output_tokens = int(
        _field(usage, "output_tokens", _field(usage, "completion_tokens", 0)) or 0
    )
    input_details = _field(
        usage,
        "input_tokens_details",
        _field(usage, "prompt_tokens_details", {}),
    )
    output_details = _field(
        usage,
        "output_tokens_details",
        _field(usage, "completion_tokens_details", {}),
    )
    cached_input_tokens = int(_field(input_details, "cached_tokens", 0) or 0)
    reasoning_tokens = int(_field(output_details, "reasoning_tokens", 0) or 0)
    total_tokens = int(
        _field(usage, "total_tokens", input_tokens + output_tokens)
        or input_tokens + output_tokens
    )
    return {
        "available": True,
        "estimated": False,
        "input": input_tokens,
        "cached_input": cached_input_tokens,
        "output": output_tokens,
        "reasoning": reasoning_tokens,
        "total": total_tokens,
    }


def _estimate_tokens(text: str) -> int:
    """Return a dependency-free token estimate for an interrupted stream.

    vLLM reports usage only in the terminal stream chunk. An early cancellation
    deliberately never receives that chunk, and the OpenAI-compatible client
    does not expose the serving tokenizer. Character-counting is necessarily
    approximate, so callers must persist ``usage_estimated=True`` with it.
    """

    return (len(text) + 3) // 4 if text else 0


def _truncation_reason(result: GenerationResult, thinking: bool) -> str | None:
    """Return why a DeepSeek response is a fragment, or None if it is complete.

    A reasoning model emits its private thinking and then the durable answer.
    Hitting the output cap therefore costs the *answer* entirely: the response
    ends mid-thought, and what survives is a fragment of reasoning the model
    never meant anyone to read. Storing that is worse than retrying, because
    the fragment frequently still parses into something schema-shaped.

    ``finish_reason == "length"`` is authoritative, but it is not sufficient on
    its own: some transports omit it, and a response can also stop cleanly with
    nothing after the thinking block. The ``</think>`` checks cover those, and
    apply only when thinking was actually requested -- a route that never asked
    for reasoning has no reason to emit the tag.
    """

    if result.finish_reason == "length":
        return "response hit the output token cap before completing its answer"
    text = result.text or ""
    if not text.strip():
        return "empty response"
    if not thinking:
        return None
    if THINK_CLOSE not in text:
        return "response never closed its reasoning block (</think> absent)"
    if not text.rsplit(THINK_CLOSE, 1)[1].strip():
        return "response closed its reasoning block with an empty answer"
    return None


def _failure_category(exc: BaseException) -> str:
    """Bucket a failed attempt into a closed set, for aggregation.

    Retries are expensive -- on long prompts a quarter of all output tokens can
    be spent on attempts that were thrown away -- and the remedies differ
    completely: ``degenerate_repetition`` and ``truncation`` are properties of
    the server and the token caps, while ``schema`` and ``validator`` are
    properties of our prompts.  Recording only the aggregate cost cannot tell
    those apart, so this records which one was paid.

    Categories are matched on the exact strings raised in :meth:`generate`, so
    changing a message there means changing it here too; anything unrecognised
    falls through to ``other`` rather than being silently mislabelled.
    """

    if isinstance(exc, TimeoutError | asyncio.TimeoutError):
        return "timeout"
    message = str(exc)
    if "degenerate repetition" in message:
        return "degenerate_repetition"
    if message.startswith("response hit the output token cap") or message in (
        "empty response",
        "response never closed its reasoning block (</think> absent)",
        "response closed its reasoning block with an empty answer",
    ):
        return "truncation"
    if "did not contain a JSON object" in message:
        return "schema"
    # ``validate_schema`` raises plain ValueError prefixed with the JSON path it
    # failed at ("$", "$.items[0]"), which is what separates it from a
    # domain validator's own ValueError.
    if message.startswith("$"):
        return "schema"
    if isinstance(exc, ValueError):
        # Validators signal rejection with ValueError; transport faults do not.
        return "validator"
    return "other"


def _partial_stream_text(reasoning: str, content: str) -> str:
    """Preserve observed stream channels without inventing a completed think."""

    if reasoning and content:
        # Seeing answer-channel content establishes that the reasoning channel
        # did end, even though our display tags are synthesized client-side.
        return f"<think>\n{reasoning}\n</think>\n{content}"
    if reasoning:
        return f"<think>\n{reasoning}"
    return content


class AsyncModelRouter:
    """Route logical phase names without coupling phases to either provider.

    ``transports`` is primarily for offline tests.  A transport may return a
    string, :class:`GenerationResult`, mapping with ``text``, or an SDK object.
    """

    def __init__(
        self,
        config: RunConfig,
        *,
        transports: Mapping[str, Transport] | None = None,
    ) -> None:
        self.config = config
        self._transports = dict(transports or {})
        self._route_groups = {
            name: route.concurrency_group or name
            for name, route in config.routes.items()
        }
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        for name, route in config.routes.items():
            group = self._route_groups[name]
            self._semaphores.setdefault(group, asyncio.Semaphore(route.concurrency))
        self._clients: dict[tuple[str, str, str, float], Any] = {}
        self._metrics_path = Path(config.out_dir) / "generation_metrics.jsonl"
        self._metrics_lock = threading.Lock()

    async def generate(
        self,
        phase: str,
        messages_or_prompt: str | Messages,
        *,
        seed: int | None = None,
        response_schema: dict[str, Any] | None = None,
        validator: Callable[[dict[str, Any]], Any] | None = None,
        text_validator: Callable[[str], Any] | None = None,
    ) -> GenerationResult:
        route_name = self.config.route_name(phase)
        spec = self.config.route(phase)
        messages = _messages(messages_or_prompt)
        attempts = spec.retries + 1
        last_error: Exception | None = None
        last_text = ""
        call_id = uuid.uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        queue_time_s = 0.0
        attempt_latencies_s: list[float] = []
        attempt_errors: list[str] = []
        token_totals = {
            "input": 0,
            "cached_input": 0,
            "output": 0,
            "reasoning": 0,
            "total": 0,
        }
        usage_available = False
        usage_estimated = False
        usage_incomplete = False

        def add_usage(raw: Any) -> None:
            nonlocal usage_available, usage_estimated, usage_incomplete
            current = _usage(raw)
            usage_available = usage_available or bool(current["available"])
            usage_estimated = usage_estimated or bool(current["estimated"])
            usage_incomplete = usage_incomplete or not (
                bool(current["available"]) or bool(current["estimated"])
            )
            for name in token_totals:
                token_totals[name] += int(current[name])

        def finish(result: GenerationResult) -> GenerationResult:
            result.call_id = call_id
            result.usage_available = usage_available
            result.usage_estimated = usage_estimated
            result.usage_incomplete = usage_incomplete
            result.input_tokens = token_totals["input"]
            result.cached_input_tokens = token_totals["cached_input"]
            result.output_tokens = token_totals["output"]
            result.reasoning_tokens = token_totals["reasoning"]
            result.total_tokens = token_totals["total"]
            result.latency_s = time.perf_counter() - started
            result.queue_time_s = queue_time_s
            result.attempt_latencies_s = list(attempt_latencies_s)
            result.attempt_errors = list(attempt_errors)
            self._append_metric(
                result,
                phase=phase,
                route_name=route_name,
                spec=spec,
                started_at=started_at,
            )
            return result

        for attempt in range(1, attempts + 1):
            attempt_seed = None if seed is None else seed + attempt - 1
            attempt_usage_recorded = False
            try:
                queue_started = time.perf_counter()
                async with self._semaphores[self._route_groups[route_name]]:
                    queue_time_s += time.perf_counter() - queue_started
                    attempt_started = time.perf_counter()
                    try:
                        raw = await asyncio.wait_for(
                            self._call(
                                phase,
                                route_name,
                                spec,
                                messages,
                                attempt_seed,
                                response_schema,
                            ),
                            timeout=spec.timeout_s,
                        )
                    finally:
                        attempt_latencies_s.append(
                            time.perf_counter() - attempt_started
                        )
                add_usage(raw)
                attempt_usage_recorded = True
                result = self._normalize(raw, phase, spec, attempt_seed, attempt)
                last_text = result.text or last_text
                # Only DeepSeek: this is a failure mode of the local model, and
                # the check must not silently reshape provider behaviour we have
                # not measured.  Raising here puts the call back through the
                # normal retry path instead of storing a looped generation.
                if spec.provider == "deepseek":
                    truncated = _truncation_reason(
                        result,
                        bool(spec.reasoning_effort)
                        and spec.reasoning_effort not in ("none", "default"),
                    )
                    if truncated is not None:
                        raise ValueError(truncated)
                    repeated = find_repetition(result.text)
                    if repeated is not None:
                        raise ValueError(
                            "degenerate repetition in model output: " + repeated
                        )
                if text_validator is not None:
                    checked_text = text_validator(result.text)
                    if inspect.isawaitable(checked_text):
                        await checked_text
                if result.parsed is None:
                    result.parsed = maybe_extract_json(result.text)
                if response_schema is not None and result.parsed is None:
                    raise ValueError(
                        "structured response did not contain a JSON object"
                    )
                if response_schema is not None:
                    validate_schema(result.parsed, response_schema)
                if validator is not None:
                    if result.parsed is None:
                        raise ValueError("validator requires a parsed JSON object")
                    checked = validator(result.parsed)
                    if inspect.isawaitable(checked):
                        await checked
                return finish(result)
            except Exception as exc:  # noqa: BLE001 - retry provider/validator failures
                if isinstance(exc, _PartialGenerationError):
                    add_usage(exc.partial)
                    attempt_usage_recorded = True
                    last_text = exc.partial.failed_text or last_text
                if not attempt_usage_recorded:
                    usage_incomplete = True
                attempt_errors.append(_failure_category(exc))
                last_error = exc
                if attempt < attempts:
                    await asyncio.sleep(min(2 ** (attempt - 1), 8))

        return finish(
            GenerationResult(
                ok=False,
                attempts=attempts,
                route=phase,
                provider=spec.provider,
                model=spec.model,
                sampling_params=self._sampling(spec, seed),
                error=str(last_error) if last_error else "generation failed",
                failed_text=last_text,
            )
        )

    def _append_metric(
        self,
        result: GenerationResult,
        *,
        phase: str,
        route_name: str,
        spec: ModelRoute,
        started_at: str,
    ) -> None:
        record = {
            "schema_version": 1,
            "call_id": result.call_id,
            "started_at": started_at,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "route_name": route_name,
            "provider": spec.provider,
            "model": spec.model,
            "reasoning_effort": spec.reasoning_effort,
            "success": result.ok,
            "attempts": result.attempts,
            "usage_available": result.usage_available,
            "usage_estimated": result.usage_estimated,
            "usage_incomplete": result.usage_incomplete,
            "input_tokens": result.input_tokens,
            "cached_input_tokens": result.cached_input_tokens,
            "output_tokens": result.output_tokens,
            "reasoning_tokens": result.reasoning_tokens,
            "total_tokens": result.total_tokens,
            "latency_s": result.latency_s,
            "queue_time_s": result.queue_time_s,
            "attempt_latencies_s": result.attempt_latencies_s,
            "attempt_errors": result.attempt_errors,
            "error": result.error,
        }
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        self._metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with self._metrics_lock:
            fd = os.open(
                self._metrics_path,
                os.O_APPEND | os.O_CREAT | os.O_WRONLY,
                0o644,
            )
            try:
                os.write(fd, line.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)

    async def generate_many(
        self,
        phase: str,
        prompts: Sequence[str | Messages],
        *,
        seeds: Sequence[int | None] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> list[GenerationResult]:
        if seeds is None:
            seeds = [None] * len(prompts)
        if len(seeds) != len(prompts):
            raise ValueError("seeds and prompts must have the same length")
        return list(
            await asyncio.gather(
                *(
                    self.generate(
                        phase,
                        prompt,
                        seed=seed,
                        response_schema=response_schema,
                    )
                    for prompt, seed in zip(prompts, seeds, strict=True)
                )
            )
        )

    async def _call(
        self,
        phase: str,
        route_name: str,
        spec: ModelRoute,
        messages: list[dict[str, Any]],
        seed: int | None,
        response_schema: dict[str, Any] | None,
    ) -> Any:
        transport = self._transports.get(route_name) or self._transports.get(
            spec.provider
        )
        if transport is not None:
            return await transport(
                phase=phase,
                route=spec,
                messages=messages,
                seed=seed,
                response_schema=response_schema,
            )
        if spec.provider == "openai":
            return await self._call_openai(spec, messages, seed, response_schema)
        return await self._call_deepseek(spec, messages, seed, response_schema)

    @staticmethod
    def _client_cache_key(spec: ModelRoute) -> tuple[str, str, str, float]:
        credential_env = spec.api_key_env or (
            "OPENAI_API_KEY" if spec.provider == "openai" else "<local-placeholder>"
        )
        return (
            spec.provider,
            spec.endpoint or "<default>",
            credential_env,
            spec.timeout_s,
        )

    def _client(self, spec: ModelRoute) -> Any:
        cache_key = self._client_cache_key(spec)
        if cache_key in self._clients:
            return self._clients[cache_key]
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - deployment dependency
            raise RuntimeError(
                "install the openai package to use live model routes"
            ) from exc
        if spec.provider == "deepseek":
            # Never forward an unrelated OpenAI credential to a hosted vLLM
            # endpoint.  Most local servers accept a non-secret placeholder.
            api_key = os.getenv(spec.api_key_env) if spec.api_key_env else "EMPTY"
            api_key = api_key or "EMPTY"
        else:
            api_key = os.getenv(spec.api_key_env or "OPENAI_API_KEY")
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=spec.endpoint,
            timeout=spec.timeout_s,
            max_retries=0,
        )
        self._clients[cache_key] = client
        return client

    async def _call_openai(
        self,
        spec: ModelRoute,
        messages: list[dict[str, Any]],
        seed: int | None,
        response_schema: dict[str, Any] | None,
    ) -> Any:
        client = self._client(spec)
        kwargs: dict[str, Any] = {
            "model": spec.model,
            "input": messages,
            "max_output_tokens": spec.max_tokens,
        }
        if spec.reasoning_effort:
            kwargs["reasoning"] = {"effort": spec.reasoning_effort}
        if response_schema:
            schema_name = re.sub(r"[^A-Za-z0-9_-]", "_", spec.model)[:55]
            kwargs["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": f"{schema_name}_output",
                    "schema": response_schema,
                    "strict": True,
                }
            }
        # Responses reasoning models do not uniformly accept sampling controls,
        # so only send them when a route deliberately changes the defaults.
        if spec.temperature != 1.0:
            kwargs["temperature"] = spec.temperature
        if spec.top_p != 1.0:
            kwargs["top_p"] = spec.top_p
        if not spec.stream:
            return await client.responses.create(**kwargs)
        kwargs["stream"] = True
        stream = await client.responses.create(**kwargs)
        parts: list[str] = []
        usage: Any = None
        async for event in stream:
            if getattr(event, "type", "") == "response.output_text.delta":
                parts.append(str(getattr(event, "delta", "")))
            # The terminal event carries the only usage block in the stream;
            # returning bare text would zero this route's token accounting.
            response = getattr(event, "response", None)
            if response is not None and getattr(response, "usage", None):
                usage = response.usage
        return {"text": "".join(parts), "usage": usage}

    async def _call_deepseek(
        self,
        spec: ModelRoute,
        messages: list[dict[str, Any]],
        seed: int | None,
        response_schema: dict[str, Any] | None,
    ) -> Any:
        client = self._client(spec)
        kwargs: dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
            "top_p": spec.top_p,
            "seed": seed,
        }
        if response_schema:
            kwargs["response_format"] = {"type": "json_object"}
        if spec.reasoning_effort:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {
                    "thinking": True,
                    "reasoning_effort": spec.reasoning_effort,
                }
            }
        if not spec.stream:
            return await client.chat.completions.create(**kwargs)
        kwargs["stream"] = True
        # Without this the streamed response carries no usage block at all, and
        # every token count silently reads zero -- which would quietly falsify
        # the cost accounting rather than fail.
        kwargs["stream_options"] = {"include_usage": True}
        stream = await client.chat.completions.create(**kwargs)
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        usage: Any = None
        pending = 0
        aborted: str | None = None
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = chunk.usage
            if not getattr(chunk, "choices", None):
                continue
            delta = chunk.choices[0].delta
            reasoning = (
                getattr(delta, "reasoning_content", None)
                or getattr(delta, "reasoning", None)
                or ""
            )
            if reasoning:
                reasoning_parts.append(str(reasoning))
                pending += len(str(reasoning))
            content = getattr(delta, "content", None)
            if content:
                text = _content_text(content)
                content_parts.append(text)
                pending += len(text)
            # Re-examining the tail on every delta would rescan the same window
            # thousands of times, so only look once per window of new text.
            if pending >= REPETITION_WINDOW:
                pending = 0
                seen = "".join(reasoning_parts) + "".join(content_parts)
                aborted = repetitive_tail(seen)
                if aborted is not None:
                    break
        if aborted is not None:
            # Closing the response releases the slot on the server instead of
            # letting a known-worthless generation run to the token cap.
            with suppress(Exception):
                await stream.close()
            reasoning_text = "".join(reasoning_parts)
            content_text = "".join(content_parts)
            partial_text = _partial_stream_text(reasoning_text, content_text)
            observed_usage = _usage({"usage": usage})
            if observed_usage["available"]:
                partial = GenerationResult(
                    ok=False,
                    provider=spec.provider,
                    model=spec.model,
                    usage_available=True,
                    input_tokens=int(observed_usage["input"]),
                    cached_input_tokens=int(observed_usage["cached_input"]),
                    output_tokens=int(observed_usage["output"]),
                    reasoning_tokens=int(observed_usage["reasoning"]),
                    total_tokens=int(observed_usage["total"]),
                    failed_text=partial_text,
                )
            else:
                # The terminal usage chunk is unavailable precisely because we
                # cancel early. Estimate each visible channel separately so E
                # and cost diagnostics retain the reasoning/output distinction.
                estimated_input = _estimate_tokens(
                    json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
                )
                estimated_reasoning = _estimate_tokens(reasoning_text)
                estimated_content = _estimate_tokens(content_text)
                estimated_output = estimated_reasoning + estimated_content
                partial = GenerationResult(
                    ok=False,
                    provider=spec.provider,
                    model=spec.model,
                    usage_estimated=True,
                    input_tokens=estimated_input,
                    output_tokens=estimated_output,
                    reasoning_tokens=estimated_reasoning,
                    total_tokens=estimated_input + estimated_output,
                    failed_text=partial_text,
                )
            raise _PartialGenerationError(
                "degenerate repetition in model output: " + aborted,
                partial,
            )
        content = "".join(content_parts)
        if reasoning_parts:
            text = f"<think>\n{''.join(reasoning_parts)}\n</think>\n{content}"
        else:
            text = content
        return {"text": text, "usage": usage}

    def _normalize(
        self,
        raw: Any,
        phase: str,
        spec: ModelRoute,
        seed: int | None,
        attempt: int,
    ) -> GenerationResult:
        if isinstance(raw, GenerationResult):
            raw.attempts = attempt
            raw.route = raw.route or phase
            raw.provider = raw.provider or spec.provider
            raw.model = raw.model or spec.model
            raw.sampling_params = raw.sampling_params or self._sampling(spec, seed)
            return raw
        # ``finish_reason`` is the authoritative truncation signal. It cannot be
        # inferred from the text, because a reasoning response is returned as
        # separate channels and reassembled below with a ``</think>`` this code
        # inserts -- so a generation cut off mid-reasoning still *looks* like it
        # closed its thinking.
        finish_reason = ""
        if isinstance(raw, Mapping):
            finish_reason = str(raw.get("finish_reason", "") or "")
        elif getattr(raw, "choices", None):
            finish_reason = str(getattr(raw.choices[0], "finish_reason", "") or "")

        if isinstance(raw, str):
            text = raw
        elif isinstance(raw, Mapping):
            text = str(raw.get("text", raw.get("output_text", "")))
        elif hasattr(raw, "output_text"):
            text = str(raw.output_text or "")
        elif getattr(raw, "choices", None):
            message = raw.choices[0].message
            content = _content_text(getattr(message, "content", ""))
            reasoning = (
                getattr(message, "reasoning_content", None)
                or getattr(message, "reasoning", None)
                or ""
            )
            text = (
                f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content
            )
        else:
            text = str(raw)
        return GenerationResult(
            text=text,
            parsed=maybe_extract_json(text),
            ok=True,
            attempts=attempt,
            route=phase,
            provider=spec.provider,
            model=spec.model,
            finish_reason=finish_reason,
            sampling_params=self._sampling(spec, seed),
        )

    @staticmethod
    def _sampling(spec: ModelRoute, seed: int | None) -> dict[str, Any]:
        return {
            "max_tokens": spec.max_tokens,
            "temperature": spec.temperature,
            "top_p": spec.top_p,
            "reasoning_effort": spec.reasoning_effort,
            "seed": seed,
        }
