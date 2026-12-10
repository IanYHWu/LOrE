"""OpenAI chat-completions engine adapter for inference scaffolds.

The scaffold normally formats prompts with a local Hugging Face tokenizer.
Models such as DeepSeek-V4 instead require vLLM's server-side tokenizer mode.
This adapter lets the server format each chat turn and reconstructs the
reasoning/public-answer boundary expected by downstream scaffold parsers.
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
import json
import os

import aiohttp


def _scaffold_text(
    reasoning: str,
    content: str,
    finish_reason: str | None,
    *,
    thinking_disabled: bool = False,
) -> str:
    """Rejoin API fields without mistaking a capped think for a voluntary stop."""
    if thinking_disabled and reasoning and not content and finish_reason == "stop":
        # With Qwen's reasoning parser, streamed no-thinking output is emitted
        # through reasoning_content even though the equivalent non-streaming
        # response is public content. The template switch is authoritative:
        # this is a completed public summary, not an unclosed reasoning block.
        return f"</think>\n{reasoning}"
    if not content and finish_reason == "stop":
        # A model can end its turn while still in the reasoning channel.
        # Preserve that incomplete response for the scaffold's normal
        # no-summary / blank-final handling instead of aborting the shard.
        return f"<think>{reasoning}" if reasoning else ""
    if reasoning and content:
        return f"<think>{reasoning}</think>\n{content}"
    if reasoning:
        return f"<think>{reasoning}"
    if content and finish_reason == "stop" and "</think>" not in content:
        # The server may omit an empty reasoning field. The completed public
        # response still crossed the think boundary; MR needs that distinction.
        return f"</think>\n{content}"
    return content


class ChatEndpointEngine:
    """Minimal AsyncVLLM-shaped client for a streamed chat-completions endpoint."""

    def __init__(self, endpoint: str, model: str, *, reasoning_effort: str = "high",
                 thinking: bool = False, explicit_thinking: bool = False,
                 thinking_kwarg: str = "thinking", timeout_s: float = 21600,
                 sock_read_s: float = 600, max_retries: int = 1):
        if not endpoint or not model:
            raise ValueError("endpoint and served model name are required")
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint += "/v1/chat/completions"
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.thinking = thinking
        self.explicit_thinking = explicit_thinking
        if thinking_kwarg not in ("thinking", "enable_thinking"):
            raise ValueError(
                "thinking_kwarg must be 'thinking' or 'enable_thinking'"
            )
        self.thinking_kwarg = thinking_kwarg
        self.timeout_s = timeout_s
        self.sock_read_s = float(os.environ.get(
            "SCAFFOLD_ENDPOINT_SOCK_READ_S", sock_read_s))
        self.max_retries = max_retries
        # A served model with a fixed context window must reserve prompt tokens
        # before applying the scaffold's per-call generation cap.
        self.context_limit = int(os.environ.get(
            "SCAFFOLD_ENDPOINT_CONTEXT_LIMIT", "0"))
        self.tokenize_endpoint = self.endpoint.removesuffix(
            "/v1/chat/completions") + "/tokenize"
        self._session: aiohttp.ClientSession | None = None

    def format_chat(self, messages: Sequence[dict],
                    add_generation_prompt: bool = True,
                    enable_thinking: bool | None = None) -> list[dict]:
        if not add_generation_prompt:
            raise ValueError("chat endpoint always generates an assistant turn")
        return list(messages)

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.timeout_s,
                                            sock_read=self.sock_read_s)
            self._session = aiohttp.ClientSession(
                timeout=timeout, connector=aiohttp.TCPConnector(limit=256))
        return self._session

    async def count_tokens(self, text: str) -> int:
        """Count raw-text tokens with the tokenizer hosted by vLLM."""
        body = {
            "model": self.model,
            "prompt": text,
            "add_special_tokens": False,
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                session = await self._get_session()
                async with session.post(self.tokenize_endpoint, json=body) as response:
                    if response.status != 200:
                        detail = (await response.text())[:500]
                        raise RuntimeError(
                            f"text tokenization HTTP {response.status}: {detail}"
                        )
                    data = await response.json()
                if "count" in data:
                    return int(data["count"])
                if isinstance(data.get("tokens"), list):
                    return len(data["tokens"])
                raise RuntimeError("text tokenization response has no token count")
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                await asyncio.sleep(5 * (attempt + 1))
        raise RuntimeError(
            f"text tokenization failed after retries: {last_error}"
        ) from last_error

    async def generate(self, prompt: Sequence[dict], sampling,
                       request_id: str | None = None) -> str:
        template_kwargs = {"reasoning_effort": self.reasoning_effort}
        if self.thinking or self.explicit_thinking:
            template_kwargs[self.thinking_kwarg] = self.thinking
        body = {
            "model": self.model,
            "messages": list(prompt),
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
            "skip_special_tokens": False,
            "stream": True,
            "chat_template_kwargs": template_kwargs,
        }
        if sampling.seed is not None:
            body["seed"] = sampling.seed
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                session = await self._get_session()
                if self.context_limit:
                    token_body = {
                        "model": self.model,
                        "messages": list(prompt),
                        "chat_template_kwargs": template_kwargs,
                    }
                    async with session.post(self.tokenize_endpoint,
                                            json=token_body) as token_response:
                        if token_response.status != 200:
                            detail = (await token_response.text())[:500]
                            raise RuntimeError(
                                f"chat tokenization HTTP {token_response.status}: "
                                f"{detail}")
                        token_data = await token_response.json()
                    prompt_tokens = int(token_data["count"])
                    remaining = self.context_limit - prompt_tokens
                    if remaining <= 0:
                        raise ValueError(
                            f"chat prompt has {prompt_tokens} tokens, exceeding "
                            f"context limit {self.context_limit}")
                    body["max_tokens"] = min(sampling.max_tokens, remaining)
                async with session.post(self.endpoint, json=body) as response:
                    if response.status != 200:
                        detail = (await response.text())[:500]
                        raise RuntimeError(f"chat HTTP {response.status}: {detail}")
                    reasoning: list[str] = []
                    content: list[str] = []
                    finish_reason = None
                    saw_done = False
                    async for raw_line in response.content:
                        line = raw_line.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            saw_done = True
                            break
                        event = json.loads(payload)
                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        r = delta.get("reasoning") or delta.get("reasoning_content")
                        c = delta.get("content")
                        if isinstance(r, str):
                            reasoning.append(r)
                        if isinstance(c, str):
                            content.append(c)
                        finish_reason = choice.get("finish_reason") or finish_reason
                    if not saw_done or finish_reason is None:
                        raise RuntimeError("incomplete chat stream")
                    return _scaffold_text(
                        "".join(reasoning),
                        "".join(content),
                        finish_reason,
                        thinking_disabled=self.explicit_thinking and not self.thinking,
                    )
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                await asyncio.sleep(5 * (attempt + 1))
        raise RuntimeError(f"chat generation failed after retries: {last_error}") from last_error

    async def shutdown(self) -> None:
        if self._session is not None:
            await self._session.close()
