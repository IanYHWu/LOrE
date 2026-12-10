"""API-based LLM clients for OpenAI (ChatGPT/GPT), Google (Gemini), and Anthropic (Claude).

Each client exposes model-specific sampling parameters and supports both synchronous
and asynchronous (concurrent) inference.

Install with:
    pip install openai google-genai anthropic tqdm

---------------------------------------------------------------------------
OpenAI (ChatGPT / GPT-5 / o-series)
---------------------------------------------------------------------------

    from inference.model.api import OpenAIClient

    # Standard generation model
    client = OpenAIClient(model="gpt-5.2", temperature=0.7)
    response = client.generate("What is 2+2?")

    # Reasoning model (o-series) — use reasoning_effort instead of temperature
    client = OpenAIClient(model="o3", reasoning_effort="medium")
    response = client.generate("Prove that sqrt(2) is irrational.")

    # Async batch
    responses = await client.async_batch_generate(["Q1", "Q2", "Q3"])

---------------------------------------------------------------------------
Google Gemini
---------------------------------------------------------------------------

    from inference.model.api import GeminiClient

    # Gemini 3 — thinking_level controls reasoning verbosity ("low"/"medium"/"high")
    client = GeminiClient(model="gemini-3-flash-preview", thinking_level="low")
    response = client.generate("List 3 famous physicists and their contributions.")

    # Gemini 3 without explicit thinking config (uses model default)
    client = GeminiClient(model="gemini-3-flash-preview")
    response = client.generate("Summarise the French Revolution in 3 sentences.")

    # Gemini 2.5 — thinking_budget controls the token budget for thinking
    client = GeminiClient(model="gemini-2.5-flash", thinking_budget=1024)
    response = client.generate("Explain backpropagation.")

    # Gemini 2.5 with dynamic thinking (model decides how much to think)
    client = GeminiClient(model="gemini-2.5-flash", thinking_budget=-1)

    # Gemini 2.5 with thinking disabled
    client = GeminiClient(model="gemini-2.5-flash", thinking_budget=0)

    # Async batch
    responses = await client.async_batch_generate(["Q1", "Q2", "Q3"])

---------------------------------------------------------------------------
Anthropic Claude
---------------------------------------------------------------------------

    from inference.model.api import AnthropicClient

    # Standard usage
    client = AnthropicClient(model="claude-opus-4-6", max_tokens=2048)
    response = client.generate("What is 2+2?")

    # Extended thinking (temperature is implicitly 1.0 when thinking is enabled)
    client = AnthropicClient(
        model="claude-opus-4-6",
        max_tokens=16384,
        thinking_budget_tokens=10000,
    )
    response = client.generate("Solve this step-by-step: ...")

    # Async batch (inside a running event loop, e.g. Jupyter)
    responses = await client.async_batch_generate(["Q1", "Q2", "Q3"])

    # Async batch (from a plain script)
    import asyncio
    responses = asyncio.run(client.async_batch_generate(["Q1", "Q2", "Q3"]))

---------------------------------------------------------------------------
API key resolution order (all providers)
---------------------------------------------------------------------------
    1. Environment variable  OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY
    2. Interactive prompt     (if the env var is not set)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
from abc import ABC, abstractmethod
from typing import Optional

from tqdm.asyncio import tqdm as async_tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_api_key(env_var: str) -> str:
    """Return the API key from an environment variable, or ask the user."""
    key = os.environ.get(env_var, "").strip()
    if not key:
        key = input(f"Environment variable '{env_var}' is not set. " "Please enter your API key: ").strip()
    if not key:
        raise ValueError(f"An API key is required but was not provided " f"(expected environment variable: {env_var}).")
    return key


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseLLMClient(ABC):
    """Shared interface for all API-based LLM clients.

    Subclasses must implement ``_async_generate_single``.  Everything else
    (batching, sync wrappers) is handled here.
    """

    #: Override in subclasses with the corresponding env-var name.
    ENV_VAR: str = ""

    def __init__(self, model: str) -> None:
        self.model = model
        self.api_key = _get_api_key(self.ENV_VAR)

    # ------------------------------------------------------------------
    # Core method — implement in subclasses
    # ------------------------------------------------------------------

    @abstractmethod
    async def _async_generate_single(self, prompt: str) -> str:
        """Return the model's text response to *prompt* (async)."""
        ...

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def async_generate(self, prompt: str) -> str:
        """Async generation for a single prompt."""
        return await self._async_generate_single(prompt)

    async def async_batch_generate(
        self,
        prompts: list[str],
        desc: str = "Generating...",
        max_concurrency: int | None = None,
    ) -> list[str]:
        """Concurrently generate responses for *prompts* with a progress bar.

        Parameters
        ----------
        max_concurrency:
            Maximum number of requests in flight at once.  ``None`` means
            unlimited (all prompts launched concurrently).
        """
        if max_concurrency is not None:
            sem = asyncio.Semaphore(max_concurrency)

            async def _limited(p: str) -> str:
                async with sem:
                    return await self._async_generate_single(p)

            tasks = [_limited(p) for p in prompts]
        else:
            tasks = [self._async_generate_single(p) for p in prompts]
        return list(await async_tqdm.gather(*tasks, desc=desc))

    # ------------------------------------------------------------------
    # Sync wrappers (convenience for scripts / notebooks)
    # ------------------------------------------------------------------

    @staticmethod
    def _run(coro):
        """Run *coro* whether or not an event loop is already running.

        Plain ``asyncio.run()`` raises ``RuntimeError`` inside Jupyter because
        Jupyter keeps its own event loop alive.  When a loop is already
        running we submit the coroutine to a fresh thread that has its own
        loop, which avoids the conflict.

        We also avoid calling ``asyncio.run()`` directly because it closes the
        event loop immediately after the coroutine finishes.  On Python 3.10,
        async HTTP clients (e.g. the Google genai SDK) keep SSL connections
        alive and need one extra event-loop iteration to flush pending
        ``close_notify`` writes before the loop is torn down.  Without this
        flush, those writes fire *after* the loop is closed and raise
        ``RuntimeError: Event loop is closed`` intermittently.
        """

        def _run_safe(c):
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            def _exc_handler(loop, context):
                # Suppress SSL/socket cleanup noise on Python ≤ 3.11.
                # After the main coroutine finishes, async HTTP clients (e.g.
                # the Google genai SDK) try to send SSL close_notify on
                # connections whose file descriptors are already closed, which
                # raises OSError(EBADF) / RuntimeError("Event loop is closed").
                # These are harmless; real in-flight errors propagate normally
                # as exceptions before reaching this handler.
                exc = context.get("exception")
                if isinstance(exc, (RuntimeError, OSError)) and (
                    "Event loop is closed" in str(exc) or "Bad file descriptor" in str(exc)
                ):
                    return
                loop.default_exception_handler(context)

            loop.set_exception_handler(_exc_handler)
            try:
                result = loop.run_until_complete(c)
                # One extra tick so pending SSL close_notify callbacks finish
                # before the loop is closed (Python 3.10 workaround).
                loop.run_until_complete(asyncio.sleep(0))
                return result
            finally:
                asyncio.set_event_loop(None)
                loop.close()

        try:
            asyncio.get_running_loop()
            # Inside a running loop (e.g. Jupyter) — run in a new thread.
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(_run_safe, coro).result()
        except RuntimeError:
            # No running loop — safe to run directly.
            return _run_safe(coro)

    def generate(self, prompt: str) -> str:
        """Blocking wrapper around :meth:`async_generate`."""
        return self._run(self.async_generate(prompt))

    def batch_generate(
        self,
        prompts: list[str],
        desc: str = "Generating...",
        max_concurrency: int | None = None,
    ) -> list[str]:
        """Blocking wrapper around :meth:`async_batch_generate`."""
        return self._run(self.async_batch_generate(prompts, desc=desc, max_concurrency=max_concurrency))


# ---------------------------------------------------------------------------
# OpenAI  (ChatGPT, GPT-4o, o-series, GPT-5, …)
# ---------------------------------------------------------------------------


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI models using the Responses API.

    Supports both standard generation models (GPT-4o, GPT-5, …) and reasoning
    models (o1, o3, o4-mini, …).

    Parameters
    ----------
    model:
        OpenAI model name, e.g. ``"gpt-4o"``, ``"o3"``, ``"gpt-5.2"``.
    temperature:
        Sampling temperature in [0, 2].  Not applicable to o-series models.
    max_output_tokens:
        Maximum number of tokens to generate.
    top_p:
        Nucleus-sampling probability in [0, 1].  Not applicable to o-series models.
    reasoning_effort:
        For o-series reasoning models: ``"low"``, ``"medium"``, or ``"high"``.
    system_prompt:
        System / instructions text sent alongside every request.
    """

    ENV_VAR = "OPENAI_API_KEY"

    def __init__(
        self,
        model: str = "gpt-5.2",
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        reasoning_effort: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        super().__init__(model)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.system_prompt = system_prompt

        from openai import AsyncOpenAI  # lazy import keeps dependency optional

        self._client = AsyncOpenAI(api_key=self.api_key)

    async def _async_generate_single(self, prompt: str) -> str:
        kwargs: dict = {"model": self.model, "input": prompt}

        if self.system_prompt is not None:
            kwargs["instructions"] = self.system_prompt
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_output_tokens is not None:
            kwargs["max_output_tokens"] = self.max_output_tokens
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}

        response = await self._client.responses.create(**kwargs)
        return response.output_text


# ---------------------------------------------------------------------------
# Google Gemini
# ---------------------------------------------------------------------------


class GeminiClient(BaseLLMClient):
    """Client for Google Gemini models using the ``google-genai`` SDK.

    Parameters
    ----------
    model:
        Gemini model name, e.g. ``"gemini-3-flash-preview"``,
        ``"gemini-2.5-flash"``, ``"gemini-2.5-pro-preview-05-06"``.
    temperature:
        Sampling temperature in [0, 2].
    max_output_tokens:
        Maximum number of tokens to generate.
    top_p:
        Nucleus-sampling probability in [0, 1].
    top_k:
        Top-k sampling value.
    thinking_level:
        Thinking verbosity for **Gemini 3** models: ``"low"``, ``"medium"``,
        or ``"high"``.  Mutually exclusive with ``thinking_budget``.
    thinking_budget:
        Token budget for thinking on **Gemini 2.5** models.  Set to ``0`` to
        disable, ``-1`` for dynamic thinking, or a positive integer for a fixed
        budget.  Mutually exclusive with ``thinking_level``.
    system_prompt:
        System instruction sent alongside every request.
    """

    ENV_VAR = "GEMINI_API_KEY"

    def __init__(
        self,
        model: str = "gemini-3-flash-preview",
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        if thinking_level is not None and thinking_budget is not None:
            raise ValueError(
                "thinking_level and thinking_budget are mutually exclusive. "
                "Use thinking_level for Gemini 3 models and thinking_budget for Gemini 2.5 models."
            )
        super().__init__(model)
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.thinking_level = thinking_level
        self.thinking_budget = thinking_budget
        self.system_prompt = system_prompt

        import google.genai as genai  # lazy import

        self._client = genai.Client(api_key=self.api_key)
        self._genai = genai

    def _build_config(self):
        """Build a ``GenerateContentConfig`` from the stored parameters."""
        import google.genai.types as genai_types

        kwargs: dict = {}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_output_tokens is not None:
            kwargs["max_output_tokens"] = self.max_output_tokens
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.top_k is not None:
            kwargs["top_k"] = self.top_k
        if self.system_prompt is not None:
            kwargs["system_instruction"] = self.system_prompt
        if self.thinking_level is not None:
            kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_level=self.thinking_level)
        elif self.thinking_budget is not None:
            kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=self.thinking_budget)

        return genai_types.GenerateContentConfig(**kwargs) if kwargs else None

    async def _async_generate_single(self, prompt: str) -> str:
        kwargs: dict = {"model": self.model, "contents": prompt}
        config = self._build_config()
        if config is not None:
            kwargs["config"] = config

        response = await self._client.aio.models.generate_content(**kwargs)
        return response.text


# ---------------------------------------------------------------------------
# Anthropic Claude
# ---------------------------------------------------------------------------


class AnthropicClient(BaseLLMClient):
    """Client for Anthropic Claude models.

    Parameters
    ----------
    model:
        Claude model name, e.g. ``"claude-opus-4-6"``, ``"claude-sonnet-4-6"``,
        ``"claude-haiku-4-5-20251001"``.
    max_tokens:
        Maximum number of tokens to generate.  **Required** by the Anthropic API.
    temperature:
        Sampling temperature in [0, 1].  When extended thinking is enabled,
        this must be ``1.0`` (the API enforces this).
    top_p:
        Nucleus-sampling probability in [0, 1].
    top_k:
        Top-k sampling value.
    thinking_budget_tokens:
        Enable extended thinking and set the token budget (minimum 1 024).
        When set, temperature is implicitly 1.0 per Anthropic's requirements.
    system_prompt:
        System message sent alongside every request.
    """

    ENV_VAR = "ANTHROPIC_API_KEY"

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 16384,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        thinking_budget_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> None:
        super().__init__(model)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.thinking_budget_tokens = thinking_budget_tokens
        self.system_prompt = system_prompt

        import anthropic  # lazy import

        self._client = anthropic.AsyncAnthropic(api_key=self.api_key)

    async def _async_generate_single(self, prompt: str) -> str:
        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }

        if self.system_prompt is not None:
            kwargs["system"] = self.system_prompt
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.top_k is not None:
            kwargs["top_k"] = self.top_k
        if self.thinking_budget_tokens is not None:
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget_tokens,
            }

        response = await self._client.messages.create(**kwargs)

        # When extended thinking is on, the content list contains both
        # <thinking> blocks and <text> blocks; we return only the text.
        return next(block.text for block in response.content if block.type == "text")
