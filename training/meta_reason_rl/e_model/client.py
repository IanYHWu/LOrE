"""Async client for an EXTERNAL E (executor) model hosted on a remote
OpenAI-compatible ``/v1/chat/completions`` endpoint (e.g. Cloudflare AI
Gateway → vLLM, OpenAI, Together, etc.).

Used by ``MetaReasoningFlatManager`` when ``meta_reasoning.e_model.endpoint_url``
is configured. The E step is rendered to a user prompt (``render_user_e``), sent
to the remote model, and the response text replaces what would otherwise be a
local vLLM E generation. Summary extraction (``extract_summary_block``) runs on
the response text exactly as in the local path.

Only valid under ``train_on='mr'`` — the remote model has its own tokenizer and
we get no per-token logprobs back, so E rows can't be trained on-policy.

HTTP-layer lifecycle mirrors ``CorrectnessJudge`` in ``judge.py``: a
``JudgeClient`` (aiohttp session + semaphore) is bound to the event loop it
was first used in, so we rebuild lazily whenever the running loop changes
(verl's colocate path runs each ``generate_sequences`` in a fresh loop; the
fully-async rollouter shares one long-lived loop).
"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))
# Own stderr handler, no propagation -- same reason as fleet.py: the rollouter's root handler
# drops this module's warnings after bring-up, so the 2026-09-23 fleet collapses (jobs 2411128 /
# 2411280) left "transport failure" counters and no exception text. Ray captures actor stderr.
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(levelname)s:%(asctime)s:%(message)s"))
    logger.addHandler(_h)
    logger.propagate = False


@dataclass(frozen=True)
class GenResult:
    """Typed outcome of one external-E call (returned by ``ExternalEClient.generate_ex``).

    ``text`` is the model content on success, ``""`` on failure (no ``on_error_text``
    substitution — that's ``generate``/the caller's choice). ``ok`` is True only for real
    non-empty content. ``hard`` marks a non-retryable 4xx (config/liveness) vs. a
    transient failure. The multi-endpoint router uses ``ok``/``hard`` so a configured
    ``on_error_text`` fallback can't be mistaken for a healthy success."""

    text: str
    ok: bool
    hard: bool

# --- lightweight E-step instrumentation (sanity-check telemetry) -------------
# Tracks in-flight external-E calls (concurrency) and, if E_STEP_STATS_FILE is set,
# appends one JSON line per call: {t: latency_s, n: response chars, cc: concurrency
# at call time, ok: bool}. No-op if the env var is unset. asyncio is single-threaded
# per rollout loop, so the plain int counter is race-free.
import json as _json
import time as _time

_E_INFLIGHT = 0


def _e_stat_log(latency_s: float, n_chars: int, inflight: int, ok: bool = True, err=None) -> None:
    path = os.environ.get("E_STEP_STATS_FILE")
    if not path:
        return
    try:
        rec = {"t": round(latency_s, 1), "n": n_chars, "cc": inflight, "ok": ok}
        if err:
            rec["err"] = err
        with open(path, "a") as f:
            f.write(_json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001 — telemetry must never break a rollout
        pass


class ExternalEClient:
    """Thin async wrapper around ``JudgeClient.chat_with_semaphore`` for the
    remote E model. Single public method: ``generate(prompt) -> str``."""

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg or {})
        # Refuse to construct in an unusable state: endpoint_url and model are both
        # required (an empty model would 4xx on every call → no_summary on every E).
        # The v3 manager also checks this for a clearer startup message, but guard here
        # too so the client never silently no-ops for any caller.
        if not str(self.cfg.get("endpoint_url") or "").strip():
            raise ValueError("ExternalEClient: endpoint_url is required.")
        if not str(self.cfg.get("model") or "").strip():
            raise ValueError(
                "ExternalEClient: model is required (got empty); set e_model.model / E_MODEL_NAME."
            )
        # Sampling params (sent on every call). temperature / top_p may be set
        # to null in YAML to OMIT the param (some backends 400 on default 0.0;
        # OpenAI reasoning models 400 on temp != 1). JudgeClient.chat treats
        # None as "skip this kwarg in the request body".
        _t = self.cfg.get("temperature", 0.7)
        self.temperature = float(_t) if _t is not None else None
        _p = self.cfg.get("top_p", 1.0)
        self.top_p = float(_p) if _p is not None else None
        self.max_output_tokens = int(self.cfg.get("max_output_tokens", 8192))
        # Optional reasoning_effort (low|medium|high) for OpenAI reasoning-model
        # E backends; None for plain vLLM / completion models.
        self.reasoning_effort = self.cfg.get("reasoning_effort", None)
        # On terminal failure (4xx, or transient failure when block_on_failure
        # is off) we return this text. Empty string → extract_summary_block
        # returns None → the branch ends as 'no_summary' (clean fallback).
        self.on_error_text = str(self.cfg.get("on_error_text", ""))
        # When True, transient HTTP failures (5xx / 429 / timeout / network)
        # sleep with capped exponential backoff and retry FOREVER. Off by
        # default because an E failure is not catastrophic — 'no_summary' is a
        # defined termination, so the cheaper move is to fall through. (Compare
        # to the judge, where every failed call wastes a GPU-step's rollout.)
        self.block_on_failure = bool(self.cfg.get("block_on_failure", False))
        self.block_retry_initial_s = float(self.cfg.get("block_retry_initial_s", 5.0))
        self.block_retry_max_s = float(self.cfg.get("block_retry_max_s", 60.0))
        # stream: how the completion comes back. OFF by default: one JSON response per call.
        #
        #   false  The server generates the whole completion and returns it in one body.
        #          The rollouter's event loop does one read per E call, so ~1,500 concurrent
        #          generations cost it nothing while they run. Correct for any endpoint
        #          reached directly (the ABCI in-job vLLM fleet, a LAN server), which is
        #          every deployment this recipe has run on since 2026-09-23.
        #   true   SSE streaming: the server emits every token as a chunk, and each chunk is
        #          parsed in Python on the caller's event loop. At fleet scale that is
        #          ~75k chunks/s on the rollouter's ONE loop; the freeze watchdog caught it
        #          saturated 20-128 s at a time (job 2417411), during which aiohttp's timers
        #          fired late and healthy servers were failed over and regenerated (15k
        #          re-generations in 37 h). Switching to false gave 0 transport failures and
        #          ~2x steps/hour (job 2418869). Streaming exists for ONE reason: an
        #          intermediary with a response deadline shorter than a generation --
        #          Cloudflare tunnels cut a non-streaming response at ~252 s while a stream
        #          stays open. Set stream: true only on such a leaf, and then also consider
        #          sock_read_s (an inter-chunk idle bound the stall watchdog otherwise makes
        #          unnecessary). It is per endpoint, so a fleet can mix.
        #
        # The choice is transport-only: same request, same sampling, same text either way.
        self.stream = bool(self.cfg.get("stream", False))

        self._client_kwargs = dict(
            endpoint_url=self.cfg["endpoint_url"],
            model=self.cfg["model"],
            api_key_env=self.cfg.get("api_key_env", "E_MODEL_API_KEY"),
            headers=dict(self.cfg.get("headers", {}) or {}),
            timeout_s=float(self.cfg.get("timeout_s", 180.0)),
            max_retries=int(self.cfg.get("max_retries", 3)),
            retry_backoff_s=float(self.cfg.get("retry_backoff_s", 2.0)),
            max_concurrency=int(self.cfg.get("max_concurrency", 128)),
            # OpenAI reasoning models (o-series / gpt-5-*) need
            # `max_completion_tokens`; vLLM/gpt-oss use `max_tokens` (the
            # default). Set per backend in config.
            max_tokens_param=str(self.cfg.get("max_tokens_param", "max_tokens")),
            # sock_connect: bounds the TCP connect only. 120 s, not 15: at a dispatch-wave
            # onset ~512 connects per node hit ONE vLLM API-server process that is also
            # ingesting ~512 x 400 KB request bodies, and at 15 s the client logged
            # "Connection timeout to host" on healthy servers (job 2413941, 2026-09-23).
            # A dead host still fails fast at the TCP layer (RST / no route).
            # sock_read (inter-chunk idle bound on the SSE stream) is OFF by default. It
            # cannot tell "dead tunnel" from "queued behind minutes of prefill": vLLM sends
            # no byte before the first token, and at a dispatch-wave onset an engine takes
            # ~64 fresh ~100k-token prompts. At the old 240s every replica in the 12-node
            # v5 runs (2026-09-23) timed out >=3 queued requests per wave, the breaker
            # tripped the whole fleet exactly 240s after each wave, and the run stalled
            # ~13 min per sync. Dead transports are now caught by the fleet's stall
            # watchdog (a semaphore-free ping to any engine silent with work in flight);
            # timeout_s (3600s, > any max_output_tokens generation) stays as the hard cap.
            sock_connect_s=float(self.cfg.get("sock_connect_s", 120.0)),
            sock_read_s=(None if self.cfg.get("sock_read_s") in (None, 0, "0", "")
                         else float(self.cfg["sock_read_s"])),
        )
        self._client = None
        self._client_loop = None

    def _client_for_loop(self):
        """Return a ``JudgeClient`` bound to the currently-running event loop,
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
        """Close the current loop's client session BEFORE the loop ends, so
        keep-alive sockets aren't torn down later on a dead loop. Mirrors
        ``CorrectnessJudge.aclose``."""
        c, self._client, self._client_loop = self._client, None, None
        if c is not None:
            try:
                await c.close()
            except Exception:  # noqa: BLE001
                pass

    async def probe(self, prompt: str, *, max_tokens: int = 16) -> GenResult:
        """One cheap liveness call that BYPASSES the per-endpoint semaphore and the
        internal retry loop: ``JudgeClient.chat`` directly, ``max_tokens`` small, no
        streaming. The fleet's recovery probe uses this so a tripped replica that is
        still draining 64 in-flight generations (the semaphore is full for ~15 min)
        can be re-admitted without waiting for a slot -- with the semaphored path the
        serial probe loop sat behind saturated replicas and re-admission took ~13 min
        after every wave. Never raises; a failure is ``ok=False``."""
        try:
            res = await self._client_for_loop().chat(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=int(max_tokens),
                temperature=self.temperature,
                top_p=self.top_p,
                skip_special_tokens=False,
            )
            content = res.get("content", "") or ""
            return GenResult(text=content, ok=bool(content), hard=False)
        except PermissionError as exc:
            logger.error("[e_model] probe HTTP 4xx (non-retryable): %s", exc)
            return GenResult(text="", ok=False, hard=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[e_model] probe failed: %s", exc)
            return GenResult(text="", ok=False, hard=False)

    async def generate(self, prompt: str, *, validate=None, max_output_tokens: int | None = None) -> str:
        """Send ``prompt`` as a single user message; return the assistant content
        text. On terminal failure returns ``on_error_text`` so the rollout produces a
        clean 'no_summary' termination instead of crashing the whole step. Thin wrapper
        over :meth:`generate_ex` — see there for the success/failure classification the
        multi-endpoint router relies on.

        ``validate`` is accepted for signature-parity with ``MultiEndpointEClient.generate``
        (the manager's ``self._ext_e`` may be either) but has nothing to affect here: a single
        endpoint has no sibling to fail over to, so a malformed-but-non-empty response still just
        returns its text and the caller's ``extract_summary`` turns it into a ``no_summary`` drop.
        Ignored deliberately."""
        res = await self.generate_ex(prompt, **({"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}))
        # Preserve the historical contract: a failure substitutes on_error_text (so a
        # configured diagnostic fallback still reaches the rollout); a success returns
        # the real model content (possibly empty if the model genuinely emitted "").
        return res.text if res.ok else self.on_error_text

    async def generate_ex(self, prompt: str, *, max_output_tokens: int | None = None) -> "GenResult":
        """Send ``prompt`` and return a typed :class:`GenResult` ``(text, ok, hard)``.

        - ``ok``  — True iff the call returned real, non-empty model content. A 4xx /
          transient failure, or an empty completion, is ``ok=False`` (an empty
          completion can't yield a ``<summary>`` so it's a non-result either way).
        - ``hard``— True for a non-retryable 4xx (auth / malformed / bad model id):
          a configuration/liveness signal the multi-endpoint router trips the breaker on
          immediately. Transient 5xx/429/timeout is ``hard=False`` (accumulates toward
          the consecutive-failure threshold instead).
        - ``text``— the model content on success; ``""`` on failure (the router/
          ``generate`` decides what to surface — it does NOT bake in ``on_error_text``,
          so the router can tell real text from a configured fallback).

        ``generate`` wraps this for the single-endpoint string contract; the fleet
        router calls it directly so a configured ``on_error_text`` can't masquerade as a
        healthy success (see ``docs/multi_endpoint_external_e.md`` §5).

        ``max_tokens`` (optional) replaces ``max_output_tokens`` for this one call: the same
        served model can be asked for a turn with a different budget than an E step."""
        global _E_INFLIGHT
        backoff = self.block_retry_initial_s
        while True:
            _E_INFLIGHT += 1
            _cc = _E_INFLIGHT          # concurrency at the moment this call fires
            _t0 = _time.monotonic()
            try:
                res = await self._client_for_loop().chat_with_semaphore(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_output_tokens if max_output_tokens is None else max_output_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    reasoning_effort=self.reasoning_effort,
                    # External E is an SFT'd policy whose <summary>/<direction> are
                    # special tokens; a vLLM OpenAI server strips them by default,
                    # which would make extract_summary fail and drop every E branch.
                    # Keep them (top-level; nested extra_body is ignored by vLLM).
                    skip_special_tokens=False,
                    # See self.stream: SSE only where a tunnel needs it.
                    stream=self.stream,
                )
                content = res.get("content", "") or ""
                _e_stat_log(_time.monotonic() - _t0, len(content), _cc, ok=bool(content))
                # Empty content is not a usable E result (no <summary> possible); flag it
                # as not-ok so the router doesn't count an empty completion as a success.
                return GenResult(text=content, ok=bool(content), hard=False)
            except PermissionError as exc:
                # 4xx — never retry (auth / malformed). HARD failure: a config/liveness
                # signal, not load. (generate() surfaces on_error_text so a genuine
                # config bug fails as no_summary rather than silently retrying forever.)
                _e_stat_log(_time.monotonic() - _t0, 0, _cc, ok=False, err="4xx")
                logger.error("[e_model] HTTP 4xx (non-retryable): %s", exc)
                return GenResult(text="", ok=False, hard=True)
            except Exception as exc:  # noqa: BLE001
                # Transient (5xx / 429 / timeout / connection refused).
                # JudgeClient has already exhausted its internal retries.
                _e_stat_log(_time.monotonic() - _t0, 0, _cc, ok=False, err="transient")
                if not self.block_on_failure:
                    logger.warning("[e_model] call failed (block_on_failure=False): %s", exc)
                    return GenResult(text="", ok=False, hard=False)
                logger.warning(
                    "[e_model] transient failure; sleeping %.0fs then retrying (block_on_failure=True): %s",
                    backoff, exc,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, self.block_retry_max_s)
                continue
            finally:
                _E_INFLIGHT -= 1
