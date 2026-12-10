"""Async HTTP client for a remote E (executor) model served at an
OpenAI-compatible ``/v1/chat/completions`` endpoint.

Used by ``inference.lore.run_dual`` when run with separate orchestrator (local
vLLM) and executor (remote vLLM serve) models — e.g. evaluating the trained
orchestrator policy with the same training-time executor, or pairing it with a
stronger generalist executor.

Higher-level mirror of ``training.meta_reason_rl.e_model.client``: eval runs in a
single asyncio loop so the per-event-loop session-rebuild dance isn't needed.
"""
from __future__ import annotations

import asyncio
import logging
import os
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


class ERemoteClient:
    """Thin async wrapper around a remote OpenAI-compatible chat-completions
    endpoint. One client instance per eval run, reused across all branches.

    On terminal failure (4xx or exhausted retries) ``generate`` returns the
    empty string — downstream ``extract_summary_block`` returns ``None``, which
    cleanly terminates the branch as ``no_summary`` without crashing the eval.
    """

    def __init__(
        self,
        endpoint_url: str,
        model: str,
        *,
        api_key_env: str = "E_REMOTE_API_KEY",
        system_prompt: Optional[str] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 40000,
        max_concurrency: int = 64,
        timeout_s: float = 1800.0,
        max_retries: int = 3,
        retry_backoff_s: float = 4.0,
        skip_special_tokens: bool = False,
        sock_read_s: float = 240.0,
        reasoning_effort: str | None = None,
        thinking: bool | None = None,
        thinking_kwarg: str = "thinking",
        context_limit: int = 0,
    ):
        if not endpoint_url:
            raise ValueError("endpoint_url required")
        if not model:
            raise ValueError("model required")
        # Allow the user to pass just the host (we append the chat path).
        if not endpoint_url.rstrip("/").endswith("/chat/completions"):
            endpoint_url = endpoint_url.rstrip("/") + "/v1/chat/completions"
        self.endpoint_url = endpoint_url
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.skip_special_tokens = skip_special_tokens
        self.timeout_s = timeout_s
        self.sock_read_s = sock_read_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.reasoning_effort = reasoning_effort
        self.thinking = thinking
        if thinking_kwarg not in ("thinking", "enable_thinking"):
            raise ValueError(
                "thinking_kwarg must be 'thinking' or 'enable_thinking'"
            )
        self.thinking_kwarg = thinking_kwarg
        self.context_limit = int(context_limit)
        self.tokenize_url = self.endpoint_url.removesuffix(
            "/v1/chat/completions"
        ) + "/tokenize"
        api_key = os.environ.get(api_key_env, "unused")
        self._headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        self._sem = asyncio.Semaphore(max_concurrency)
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            # total caps the whole (streamed) generation; sock_read caps the idle
            # gap BETWEEN SSE chunks — as long as tokens keep arriving the request
            # stays alive past the Cloudflare named-tunnel ~252s buffered cutoff.
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout_s,
                                              sock_read=self.sock_read_s),
                headers=self._headers,
                connector=aiohttp.TCPConnector(limit=512, force_close=True, enable_cleanup_closed=True),
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def generate(self, user_content: str, *, max_tokens: Optional[int] = None) -> str:
        """Send one chat-completions call. Returns the assistant content text.

        Empty string on terminal failure (logged at ERROR; the rollout treats
        empty as ``no_summary``). ``max_tokens`` replaces the client's E budget for
        this call only, for a non-E turn served by the same model
        (``inference.lore.e_backends.RemoteRoleEngine``).
        """
        budget = int(max_tokens) if max_tokens else self.max_tokens
        messages: list[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_content})
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": budget,
            # Keep the model's custom tags (<direction>/<summary>/</think>) in the
            # decoded text — they are special tokens and the v3 parsers need them.
            # vLLM defaults skip_special_tokens=True, which would strip them and
            # make every E step parse as no_summary.
            "skip_special_tokens": self.skip_special_tokens,
            # STREAM: a buffered read of a long (>~252s) generation gets a 524
            # from the Cloudflare named tunnel. SSE keeps the connection alive.
            "stream": True,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.thinking is not None:
            body["chat_template_kwargs"] = {
                self.thinking_kwarg: self.thinking,
            }
        last_exc: Optional[Exception] = None
        async with self._sem:
            for attempt in range(self.max_retries + 1):
                try:
                    session = await self._get_session()
                    if self.context_limit > 0:
                        token_body = {
                            "model": self.model,
                            "messages": messages,
                        }
                        if "chat_template_kwargs" in body:
                            token_body["chat_template_kwargs"] = body[
                                "chat_template_kwargs"
                            ]
                        async with session.post(
                            self.tokenize_url, json=token_body
                        ) as token_response:
                            if token_response.status != 200:
                                detail = (await token_response.text())[:300]
                                raise RuntimeError(
                                    "E tokenization HTTP "
                                    f"{token_response.status}: {detail}"
                                )
                            prompt_tokens = int((await token_response.json())["count"])
                        remaining = self.context_limit - prompt_tokens
                        if remaining <= 0:
                            logger.error(
                                "[e_remote] prompt tokens %d exceed context %d",
                                prompt_tokens,
                                self.context_limit,
                            )
                            return ""
                        body["max_tokens"] = min(budget, remaining)
                    async with session.post(self.endpoint_url, json=body) as resp:
                        if resp.status >= 500 or resp.status == 429:
                            text = await resp.text()
                            raise RuntimeError(f"HTTP {resp.status}: {text[:300]}")
                        if resp.status >= 400:
                            text = await resp.text()
                            logger.error("[e_remote] HTTP %d (non-retryable): %s",
                                         resp.status, text[:400])
                            return ""
                        # Parse the SSE stream: accumulate choices[0].delta.content
                        # across chunks until [DONE]. Each chunk resets sock_read,
                        # so a multi-minute generation survives the tunnel timeout.
                        import json as _json
                        parts: list[str] = []
                        async for raw in resp.content:
                            line = raw.decode("utf-8", "ignore").strip()
                            if not line or not line.startswith("data:"):
                                continue
                            payload = line[5:].strip()
                            if payload == "[DONE]":
                                break
                            try:
                                obj = _json.loads(payload)
                            except Exception:
                                continue
                            choices = obj.get("choices") or []
                            if not choices:
                                continue
                            piece = (choices[0].get("delta") or {}).get("content")
                            if piece:
                                parts.append(piece)
                        return "".join(parts)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    if attempt < self.max_retries:
                        backoff = self.retry_backoff_s * (2 ** attempt)
                        logger.warning("[e_remote] retry %d/%d after %.1fs: %s",
                                       attempt + 1, self.max_retries, backoff, exc)
                        await asyncio.sleep(backoff)
        logger.error("[e_remote] exhausted retries: %s", last_exc)
        return ""


__all__ = ["ERemoteClient"]
