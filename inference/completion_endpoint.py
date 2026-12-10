"""AsyncVLLM-shaped client for a served vLLM model via raw-text /v1/completions.

Use this, not ChatEndpointEngine, when the served model is the SAME checkpoint the
scaffold would otherwise run in-process. The prompt is rendered locally with the
checkpoint's own tokenizer exactly as AsyncVLLM.format_chat does, sent verbatim,
and the raw completion text is returned with special tokens kept -- so MR, E and
FA see byte-identical prompts and return the same text an in-process engine
would, with no server-side chat template or reasoning-field reconstruction.

Requests stream so a long generation keeps the connection alive; the idle-read
timeout is generous because a request may legitimately wait in the server queue.
"""
from __future__ import annotations

import asyncio
import json
from typing import Sequence

import aiohttp
from transformers import AutoTokenizer


class CompletionEndpointEngine:
    def __init__(self, endpoint: str, model: str, tokenizer: str, *,
                 timeout_s: float = 21600.0, sock_read_s: float = 3600.0,
                 max_retries: int = 3, max_connections: int = 1024):
        if not endpoint or not model or not tokenizer:
            raise ValueError("endpoint, served model name and tokenizer are required")
        base = endpoint.rstrip("/")
        for suffix in ("/v1/chat/completions", "/v1/completions", "/v1"):
            base = base.removesuffix(suffix)
        self.url = base + "/v1/completions"
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
        self.timeout_s = timeout_s
        self.sock_read_s = sock_read_s
        self.max_retries = max_retries
        self.max_connections = max_connections
        self._session: aiohttp.ClientSession | None = None

    # Same rendering as inference.engine.AsyncVLLM.format_chat.
    def format_chat(self, messages: Sequence[dict], add_generation_prompt: bool = True,
                    enable_thinking: bool | None = None) -> str:
        kwargs = dict(tokenize=False, add_generation_prompt=add_generation_prompt)
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return self.tokenizer.apply_chat_template(list(messages), **kwargs)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout_s, sock_read=self.sock_read_s),
                connector=aiohttp.TCPConnector(limit=self.max_connections))
        return self._session

    def _body(self, prompt: str, sampling) -> dict:
        body = {
            "model": self.model,
            "prompt": prompt,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
            "skip_special_tokens": False,
            "stream": True,
        }
        if getattr(sampling, "seed", None) is not None:
            body["seed"] = sampling.seed
        if getattr(sampling, "stop", None):
            body["stop"] = list(sampling.stop)
        return body

    async def generate(self, prompt: str, sampling, request_id: str | None = None) -> str:
        if not isinstance(prompt, str):
            raise TypeError("CompletionEndpointEngine expects a rendered prompt string")
        body = self._body(prompt, sampling)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                session = await self._get_session()
                async with session.post(self.url, json=body) as response:
                    if response.status != 200:
                        detail = (await response.text())[:500]
                        error = RuntimeError(f"completions HTTP {response.status}: {detail}")
                        if response.status < 500 and response.status != 429:
                            raise ValueError(str(error))   # not retryable
                        raise error
                    parts: list[str] = []
                    finished = False
                    async for raw_line in response.content:
                        line = raw_line.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            finished = True
                            break
                        choices = json.loads(payload).get("choices") or []
                        if choices and isinstance(choices[0].get("text"), str):
                            parts.append(choices[0]["text"])
                    if not finished:
                        raise RuntimeError("incomplete completions stream")
                    return "".join(parts)
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                await asyncio.sleep(5 * 2 ** attempt)
        raise RuntimeError(f"completions failed after retries: {last_error}") from last_error

    async def shutdown(self) -> None:
        if self._session is not None:
            await self._session.close()


__all__ = ["CompletionEndpointEngine"]
