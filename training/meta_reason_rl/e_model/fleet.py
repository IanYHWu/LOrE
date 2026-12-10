"""Multi-endpoint router for the EXTERNAL E (executor) model.

``MetaReasoningFlatManagerV3`` drives every E exploration through a single object held in
``self._ext_e`` — it only ever calls ``await self._ext_e.generate(prompt)`` and (at cleanup)
``await self._ext_e.aclose()`` (see ``flat_rollout_v3.py``). This module is a drop-in
replacement for that object that fans out across a fleet of remote E engines, so one RL job
can use many E backends at once.

The router satisfies the *exact* two-method contract of ``ExternalEClient``
(``generate`` / ``aclose``), so ``_run_e``, the content-retry loop, the length diagnostics,
and the cleanup path are all UNCHANGED — the only edit to the manager is in ``__init__``:
build a ``MultiEndpointEClient`` when an ``endpoints:`` list is configured, else the single
``ExternalEClient`` as before.

Applies ONLY when E is served externally and is NOT a trained row (``train_on='mr'`` —
external E already forces this at init). A fleet of remote models with different tokenizers
can never produce trainable on-policy E rows.

Design doc: ``docs/multi_endpoint_external_e.md``.

Routing is a SINGLE TIER: **least-connections over engine endpoints** (``§3``). Each configured
node is expanded (``dp_size``) into one endpoint per DP engine, pinned with a fixed
``X-data-parallel-rank`` header; the router sends each E call to the routable engine with the
fewest in-flight calls (ties broken by name). This is load-aware — a busy engine still mid-decode
is skipped, so a startup burst of concurrent inputs fans out across distinct engines rather than
piling onto one — and implicitly speed-adaptive: a slower engine drains slower, holds a higher
in-flight count, and so receives proportionally less traffic, with no weights, EWMA, or affinity to
tune. Set ``dp_size: 1`` to instead expose one endpoint per node and let vLLM's internal DP balancer
spread within the node (``routing`` is otherwise identical).

Everything else is resilience (all state is plain ints mutated single-threaded on the one rollout
event loop — no locks, mirroring ``ExternalEClient._E_INFLIGHT``):

- **Health / circuit breaker + recovery probe** (``§5``): consecutive failures (or a hard 4xx) mark
  an engine unhealthy and drop it from the pick; a background probe re-admits it once it responds
  again. An engine going offline therefore degrades to ``no_summary`` on its in-flight calls, never a
  job crash. Failures are typed TRANSPORT vs. APPLICATION-level (a validator rejected non-empty text —
  right transport, wrong content) and **counted separately**: transport failures trip at
  ``health_fail_threshold`` (3); validator rejections have their own per-replica counter and trip at
  ``validator_fail_threshold`` (5). The split matters because every replica serves the same weights,
  so a format miss is a property of the prompt, not the engine — a shared threshold let prompts that
  could not produce a summary anywhere quarantine 63 of 80 replicas in the 14-node v5 run. A
  transport-tripped engine recovers on a plain liveness ping, but a validator-tripped one needs a
  CANARY prompt (``probe_prompt_validate``) whose output re-passes the parser, else it can never heal
  by ping alone (``flat_rollout_v3`` renders a default canary from the active prompt set when none is
  configured). So an all-validator-down fleet blocks only for an always-finite validator deadline
  (``block_all_down_validator_max_wait_s``; 0 without a canary) and then falls through to
  ``no_summary``.
- **Sibling failover** (always on): a call that fails at the TRANSPORT level fails over to each OTHER
  routable engine once within the same ``generate`` (E is stateless/idempotent), turning a lost
  ``no_summary`` into a delayed-but-completed sample. A VALIDATOR rejection fails over too, but only
  ``validator_failover_max`` (3) times: three engines with identical weights all missing means the
  prompt is the problem, and each further attempt is a full generation that charges one more
  replica. The call then falls through for that direction; the branch continues on its others.
- **Block on total outage** (``block_when_all_down``, default on): once every routable engine has
  failed/tripped and none remain routable, wait for the recovery probe to re-admit one (capped
  exponential backoff), rather than returning ``""`` into the all-branches-dropped crash.

Hot-swap: each node sits behind a loopback ``e_fleet_proxy`` slot; repoint/BLACKHOLE a slot to
add/drop/swap a node with no run restart. The router only weight-frees least-connections state, so a
re-admitted engine simply re-enters the pick. See ``docs/multi_endpoint_external_e.md`` §6.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import threading
import time as _time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))
# Own stderr handler, no propagation. In the 14-node run (job 2394278) NOT ONE of this
# module's warnings reached trainer.log in 44 h -- the rollouter's root handler stops passing
# WARNING after bring-up -- so the fleet quarantined 63 of 80 replicas and the only evidence was
# a counter. Ray captures actor stderr, so a dedicated handler lands in trainer.log regardless
# of what the root handler is doing. propagate=False keeps it from printing twice where the
# root handler does work.
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(levelname)s:%(asctime)s:%(message)s"))
    logger.addHandler(_h)
    logger.propagate = False

_RANK_SUFFIX = re.compile(r"\.r\d+$")


def _node_of(name: str) -> str:
    """Node identity of an endpoint. ``from_config`` expands a ``dp_size > 1`` node into
    per-engine endpoints named ``{node}.r{k}``; a single-engine node keeps its bare name.
    So the node is the endpoint name with any trailing ``.r<rank>`` stripped."""
    return _RANK_SUFFIX.sub("", name)


# --------------------------------------------------------------------------- #
# Per-endpoint state
# --------------------------------------------------------------------------- #
@dataclass
class _Endpoint:
    """Mutable per-endpoint (per-engine) routing state. ``client`` is anything satisfying the
    ``ExternalEClient`` contract (``async generate(prompt) -> str`` / ``async aclose()``);
    injected directly in tests, an ``ExternalEClient`` in production."""

    name: str
    client: Any
    # Node this engine lives on. Set explicitly by ``from_config`` (all dp engines of one
    # node share it) so telemetry groups by node WITHOUT parsing the display name. Empty
    # for directly-constructed endpoints (tests); ``stats()`` then falls back to _node_of.
    node: str = ""
    # --- live routing state (mutated on the rollout loop, single-threaded) ---
    # in-flight (active) request count — the ONLY signal least-connections routes on.
    # Increments at dispatch (before the await) and decrements in a finally, so two
    # near-simultaneous picks never both assume this engine is idle.
    inflight: int = 0
    # Monotonic time of the last completed call (success or failure) on this engine, or of the
    # last watchdog ping that answered. Drives the stall watchdog: a HEALTHY engine with work in
    # flight and nothing completed for ``stall_probe_after_s`` gets a semaphore-free ping, and is
    # tripped only if THAT fails. This replaced the client's inter-chunk socket timeout as the
    # dead-transport detector -- a socket timeout cannot tell "busy prefilling 64 fresh 100k-token
    # prompts" from "dead", and at 240 s it tripped the whole fleet at every dispatch wave.
    last_activity_t: float = 0.0
    # --- health / circuit breaker ---
    healthy: bool = True
    draining: bool = False          # planned takedown: no new work, let inflight clear
    # TRANSPORT failures in a row (timeouts, 5xx, connection errors). Trips at
    # health_fail_threshold. Reset by a success.
    consecutive_failures: int = 0
    # VALIDATOR rejections in a row on THIS replica (non-empty text with no parseable
    # <summary>). Kept apart from the transport counter on purpose: every replica serves the
    # same weights, so a format miss is a property of the prompt and the sample, not the
    # engine, and one number for both would let a run of unanswerable prompts read as a dead
    # box. Trips only at validator_fail_threshold (default 5, vs 3 for transport), and only if
    # that many DIFFERENT prompts miss back-to-back with no success in between -- a single
    # prompt can charge a replica at most once, because generate() never retries a validator
    # rejection on the replica that produced it. Reset by a success on this replica.
    validator_failures: int = 0
    consecutive_probe_ok: int = 0
    # Consecutive failed stall-watchdog pings (see _watch_stalled); reset by any completed call.
    stall_ping_failures: int = 0
    breaker_trips: int = 0
    # True only while this engine is quarantined BECAUSE OF the validator (application-level:
    # right transport, wrong content). A transport-only recovery probe would re-admit such a
    # "bad-but-responsive" engine, which then re-fails the real validator immediately — an
    # unbounded recover/re-trip loop under block_when_all_down. So the recovery probe applies the
    # same validator to these endpoints (see _probe_unhealthy) and keeps them quarantined until
    # they produce parseable output. Set at the trip, cleared on recovery or any success.
    # (Before this was set on EVERY validator rejection and cleared on every success, so the
    # e_fleet/n_validator_tripped metric counted "last event was a miss", not "tripped".)
    validator_tripped: bool = False
    # --- telemetry ---
    calls: int = 0
    failures: int = 0
    _latencies: list = field(default_factory=list)   # recent successful latencies (capped) for p50

    def routable(self) -> bool:
        return self.healthy and not self.draining


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #
class MultiEndpointEClient:
    """Drop-in replacement for ``ExternalEClient`` that fans out across a fleet with
    least-connections routing.

    Parameters
    ----------
    endpoints:
        list of ``_Endpoint`` (already constructed with their leaf clients). Use
        :meth:`from_config` to build them from a YAML ``e_model`` block in production
        (which also expands each node into ``dp_size`` per-engine endpoints); tests inject
        fakes directly.
    routing:
        the ``meta_reasoning.e_model.routing`` dict (see the config / design doc).
    monotonic:
        injectable clock (defaults to ``time.monotonic``) so tests can drive the block/probe
        deadlines deterministically without real sleeps.
    """

    def __init__(
        self,
        endpoints: list[_Endpoint],
        routing: Optional[dict[str, Any]] = None,
        *,
        monotonic: Callable[[], float] = _time.monotonic,
    ):
        if not endpoints:
            raise ValueError("MultiEndpointEClient: at least one endpoint is required.")
        names = [e.name for e in endpoints]
        if len(set(names)) != len(names):
            raise ValueError(f"MultiEndpointEClient: duplicate endpoint names: {names}")

        self._eps: dict[str, _Endpoint] = {e.name: e for e in endpoints}
        r = dict(routing or {})
        # --- health / circuit breaker ---
        # Transport failures in a row before a replica is quarantined.
        self.health_fail_threshold = int(r.get("health_fail_threshold", 3))
        # Validator rejections in a row ON ONE REPLICA before it is quarantined. Higher than the
        # transport threshold because a miss says little about the engine (identical weights on
        # every replica); reaching it means several DIFFERENT prompts all failed there with no
        # success between -- which is real evidence the box is sick. Live-run history: with one
        # shared threshold of 3 and a fleet-wide failover sweep, 63 of 80 replicas were
        # quarantined by prompts that could not produce a summary anywhere.
        self.validator_fail_threshold = int(r.get("validator_fail_threshold", 5))
        # How many DISTINCT replicas one call may try after validator rejections before giving
        # up on the prompt (fall-through -> that direction is dropped, the branch continues).
        # If three engines with the same weights all fail to produce a summary, the prompt is
        # the problem; the remaining 77 would only repeat the failure, each at the cost of a
        # full generation (a 2-4 h branch stall) and each charging one more replica. Transport
        # failures are NOT capped -- they keep the whole-fleet sweep, which is what makes "an
        # engine dies, the job survives" true. <= 0 restores the unbounded sweep.
        self.validator_failover_max = int(r.get("validator_failover_max", 3))
        # Hedged retry. A validator miss is almost always a runaway generation that ran to the
        # output cap, i.e. one of the slowest calls, and its retry used to start only after it
        # failed. With hedging, a call still running after the hedge_quantile of recent
        # successful latencies gets a BACKUP on another engine. The backup's answer is used ONLY
        # if the original fails; when the original succeeds the backup is cancelled. The answer
        # distribution is therefore exactly that of plain sequential retry -- only the retry
        # starts earlier. Each backup is one of the validator_failover_max attempts.
        self.hedge_enabled = bool(r.get("hedge_enabled", False))
        self.hedge_quantile = float(r.get("hedge_quantile", 0.8))
        self.hedge_min_delay_s = float(r.get("hedge_min_delay_s", 60.0))
        self.hedge_min_samples = int(r.get("hedge_min_samples", 200))
        # A backup only goes to an engine with fewer in-flight calls than this (spare capacity).
        self.hedge_max_inflight = int(r.get("hedge_max_inflight", 64))
        self.hedges_launched_total = 0
        self.hedges_used_total = 0
        self.hedges_cancelled_total = 0
        self._hedge_delay_cache: tuple[float, Optional[float]] = (-1e18, None)
        self.health_probe_interval_s = float(r.get("health_probe_interval_s", 15.0))
        self.health_recovery_successes = int(r.get("health_recovery_successes", 2))
        # Stall watchdog (see _Endpoint.last_activity_t): a healthy engine with in-flight work and
        # no completion for this long is pinged; the ping failing trips it. <= 0 disables.
        self.stall_probe_after_s = float(r.get("stall_probe_after_s", 600.0))
        self.stall_probes_total = 0
        self.stall_trips_total = 0
        # Event-loop freeze detector. The fully-async rollouter runs this router on its single
        # generation loop, and that loop was frozen for minutes at every checkpoint/sync (job
        # 2413941, 2026-09-23: no rollouter output 14:01-14:11). Every aiohttp timer that expired
        # during a freeze fires at once on resume, so healthy engines collected 3+ "failures" in a
        # few ms and tripped. A 1 s heartbeat notices a gap > freeze_threshold_s; a transport
        # failure whose call overlapped the last detected freeze still fails over but is NOT
        # counted toward the breaker. <= 0 disables the detector.
        self.freeze_threshold_s = float(r.get("freeze_threshold_s", 20.0))
        self._freeze_start = -1.0
        self._freeze_end = -1.0
        self.freezes_total = 0
        self.freeze_ignored_failures_total = 0
        # Wall-clock view of the heartbeat for the stack-dumping watchdog THREAD (a thread keeps
        # running while the loop is blocked in Python code, since the GIL is released between
        # bytecodes): when the loop has not ticked for freeze_threshold_s it logs the loop
        # thread's current stack, so the next freeze names its cause instead of leaving mtimes
        # and log gaps to argue over. Disabled with freeze_threshold_s <= 0.
        self._hb_wall = 0.0
        self._hb_thread_id: Optional[int] = None
        self._stack_thread: Optional[threading.Thread] = None
        self.drain_grace_s = float(r.get("drain_grace_s", 0.0))
        # When the WHOLE fleet is unroutable (every engine unhealthy/draining), a single
        # generate() returning "" would drop that E -> no_summary; if EVERY branch in a step
        # hits this, _assemble_rows raises ("no MR rows produced") and the step crashes.
        # block_when_all_down (default True) instead sleeps with capped exponential backoff and
        # retries, giving the concurrent recovery probe time to re-admit a recovered engine — so
        # a transient total outage stalls the rollout rather than killing the job. Set False to
        # fall through to "" immediately. block_all_down_max_wait_s=0 => wait forever.
        self.block_when_all_down = bool(r.get("block_when_all_down", True))
        self.block_retry_initial_s = float(r.get("block_retry_initial_s", 5.0))
        self.block_retry_max_s = float(r.get("block_retry_max_s", 60.0))
        self.block_all_down_max_wait_s = float(r.get("block_all_down_max_wait_s", 0.0))
        # Probe prompt: tiny, cheap; only used to test liveness of an unhealthy endpoint.
        self.probe_prompt = str(r.get("probe_prompt", "ping") or "ping")
        # Optional CANARY prompt for validator-tripped endpoints (application-level, not transport,
        # failures — see _Endpoint.validator_tripped). A generic liveness "ping" won't elicit a
        # parseable <summary>, so recovery for a validator-tripped engine uses THIS prompt (a real E
        # prompt whose expected answer parses) and gates re-admission on the validator. Absent
        # (default), the recovery probe stays transport-only for validator-tripped endpoints and the
        # all-validator-down fall-through below is the safety net against an unbounded hang.
        pp_v = r.get("probe_prompt_validate")
        self.probe_prompt_validate: Optional[str] = str(pp_v) if pp_v else None
        # A validator-only total outage can never be rescued by blocking THIS call (a re-sweep
        # re-dispatches the same real prompt to the same malformed engine, which re-rejects), so it
        # uses its OWN always-finite deadline instead of the possibly-unbounded block deadline:
        #   - No canary: no transport re-admission path -> wait 0s and fall through immediately.
        #   - Canary: give a genuinely transient malformed engine a bounded window (default a few
        #     probe intervals) for the canary to re-admit it AND a re-sweep to succeed; still
        #     validator-down at the deadline => fall through (no_summary). 0 disables the wait.
        default_val_wait = 3.0 * self.health_probe_interval_s if self.probe_prompt_validate else 0.0
        val_wait = r.get("block_all_down_validator_max_wait_s")
        self.block_all_down_validator_max_wait_s = (
            default_val_wait if val_wait is None else float(val_wait))

        self._monotonic = monotonic
        # Rotating counter for the least-connections tie-break (round-robin among equally-idle
        # engines) so serial load spreads too, not just concurrent bursts. Deterministic (no RNG),
        # so dummy/test runs stay reproducible. Mirrors the inference-side RouterEBackend.
        self._rr = 0
        # The most recent application-level acceptance test seen on a generate() call, so the
        # background recovery probe can gate a validator-tripped endpoint on the SAME parser that
        # tripped it. External E always passes the same `lambda t: extract_summary(t) is not None`,
        # so pinning the latest is sufficient; None until the first validated call.
        self._last_validate: Optional[Callable[[str], bool]] = None
        # Fleet-wide validator telemetry (cumulative for the process, like calls/failures):
        # every rejection, and every call that hit validator_failover_max and gave up.
        self.validator_rejections_total = 0
        self.validator_sweep_exhausted_total = 0
        # background probe task, created lazily per-loop (colocate rebinds loops); aclose() cancels
        # +drops it but the fleet stays reusable (next generate recreates it).
        self._bg_task: Optional[asyncio.Task] = None
        self._bg_loop = None

    # ---- construction from config -------------------------------------------- #
    @classmethod
    def from_config(cls, e_model: dict[str, Any], *, client_factory=None) -> "MultiEndpointEClient":
        """Build a router from a ``meta_reasoning.e_model`` dict that carries an ``endpoints:``
        list. Each endpoint inherits the top-level ``e_model`` fields as defaults, overridden by
        its own keys. ``client_factory(cfg) -> client`` defaults to constructing an
        ``ExternalEClient`` (imported lazily so this module — and its tests — don't require verl).

        Each endpoint may set ``dp_size`` (default 1). ``dp_size > 1`` expands the entry into that
        many per-engine endpoints named ``{name}.r{k}``, each a leaf client whose ``headers`` carry a
        fixed ``X-data-parallel-rank: k`` so vLLM routes it to engine ``k`` — this is the default
        "our load-balancer" mode, where least-connections balances across every engine. ``dp_size:
        1`` leaves one endpoint per node (no rank header) and lets vLLM's internal DP balancer spread
        within the node."""
        if client_factory is None:
            def client_factory(cfg):  # noqa: ANN001
                from training.meta_reason_rl.e_model.client import ExternalEClient

                return ExternalEClient(cfg)

        eps_cfg = e_model.get("endpoints") or []
        if not eps_cfg:
            raise ValueError("e_model.endpoints is empty; use ExternalEClient for a single endpoint.")
        # Shared defaults = the top-level e_model block minus the fleet-only keys.
        shared = {k: v for k, v in e_model.items() if k not in ("endpoints", "routing")}
        endpoints: list[_Endpoint] = []
        for i, ep in enumerate(eps_cfg):
            ep = dict(ep or {})
            name = str(ep.get("name") or f"e{i}")
            url = str(ep.get("endpoint_url") or "").strip()
            if not url:
                raise ValueError(f"e_model.endpoints[{name}]: endpoint_url is required.")
            dp = int(ep.get("dp_size", 1))
            if dp < 1:
                raise ValueError(
                    f"e_model.endpoints[{name}]: dp_size must be >= 1 (got {dp}); use 1 for a "
                    "single per-node endpoint (vLLM balances internally) or N for N DP engines."
                )
            base_cfg = {**shared, **ep, "endpoint_url": url}  # per-endpoint overrides win
            for k in ("dp_size", "name", "weight"):
                base_cfg.pop(k, None)
            # The fleet owns the block-when-all-down semantics; a leaf must NOT internally retry a
            # DEAD engine forever (block_on_failure), or the breaker/failover can never reroute and
            # the branch hangs. Force it OFF on every leaf.
            base_cfg["block_on_failure"] = False
            base_headers = dict(base_cfg.get("headers", {}) or {})
            if dp > 1:
                # Expand a node into one endpoint per DP engine, pinned by X-data-parallel-rank.
                # All engines carry node=name so telemetry groups them without name parsing.
                for k in range(dp):
                    cfg = dict(base_cfg)
                    cfg["headers"] = {**base_headers, "X-data-parallel-rank": str(k)}
                    endpoints.append(_Endpoint(name=f"{name}.r{k}", node=name, client=client_factory(cfg)))
            else:
                endpoints.append(_Endpoint(name=name, node=name, client=client_factory(base_cfg)))
        return cls(endpoints, routing=e_model.get("routing"))

    # ---- health bookkeeping -------------------------------------------------- #
    def _record_success(self, e: _Endpoint, latency_s: float, *, validated: bool = True) -> None:
        """``validated=False``: a call made with no acceptance test (a frozen MR / FA turn,
        meta_reason_rl/v5/role_ablation.py). It proves the transport, not the output, so it
        must not clear the replica's validator streak -- otherwise a replica emitting garbage
        would keep resetting its E rejections with unchecked calls and never be quarantined."""
        e.calls += 1
        e.consecutive_failures = 0
        if validated:
            e.validator_failures = 0
            e.validator_tripped = False
        # capped recent-latency ring for p50 telemetry
        e._latencies.append(latency_s)
        if len(e._latencies) > 256:
            e._latencies = e._latencies[-256:]

    def _record_failure(self, e: _Endpoint, *, hard: bool, validator: bool = False,
                        started_at: Optional[float] = None) -> None:
        e.calls += 1
        e.failures += 1
        if validator:
            # Application-level: the engine answered, the answer has no parseable <summary>.
            # Its own counter, its own (higher) threshold -- see _Endpoint.validator_failures.
            self.validator_rejections_total += 1
            e.validator_failures += 1
            if e.validator_failures >= self.validator_fail_threshold:
                # Mark the CAUSE before tripping so the recovery probe gates on the parser.
                e.validator_tripped = True
                self._trip(e, cause="validator")
            return
        # Transport-level (timeout / 5xx / connection). A hard 4xx (misconfig/down) trips
        # immediately; transient failures accumulate. Clears any validator quarantine cause so
        # an engine that dies at the network layer recovers on a plain liveness probe again.
        e.validator_tripped = False
        if not hard and self._spanned_freeze(started_at):
            # The loop, not the engine, was unresponsive: the call timed out on a timer that
            # could not fire until the loop resumed. Failed over already; no strike.
            self.freeze_ignored_failures_total += 1
            return
        e.consecutive_failures += 1
        if hard or e.consecutive_failures >= self.health_fail_threshold:
            self._trip(e, cause="hard-4xx" if hard else "transport")

    def _spanned_freeze(self, started_at: Optional[float]) -> bool:
        """True iff a call started at ``started_at`` overlapped the last detected loop freeze."""
        if started_at is None or self._freeze_end < 0:
            return False
        return started_at <= self._freeze_end and self._monotonic() >= self._freeze_start

    def _trip(self, e: _Endpoint, *, cause: str = "transport") -> None:
        if e.healthy:
            e.healthy = False
            e.consecutive_probe_ok = 0
            e.breaker_trips += 1
            # No reweight needed: least-connections simply stops considering an unroutable engine;
            # survivors absorb its share by virtue of the pick skipping it.
            logger.warning("[e_fleet] endpoint %r marked UNHEALTHY (breaker tripped: %s; "
                           "transport_fails=%d validator_fails=%d) -- %d/%d routable.",
                           e.name, cause, e.consecutive_failures, e.validator_failures,
                           sum(1 for x in self._eps.values() if x.routable()), len(self._eps))

    def _recover(self, e: _Endpoint) -> None:
        if not e.healthy:
            e.healthy = True
            e.consecutive_failures = 0
            e.validator_failures = 0
            e.validator_tripped = False  # re-admitted (canary/transport probe passed)
            # Re-enters the pick immediately. With inflight typically 0 after a recovery, the
            # least-connections pick preferentially fills it until its in-flight count catches the
            # peers — a short, self-limiting ramp. A genuinely flapping endpoint is quarantined by
            # BLACKHOLE-ing its proxy slot (consistent 503), not by a weight floor here.
            logger.warning("[e_fleet] endpoint %r RECOVERED (re-admitted).", e.name)

    # ---- the pick ------------------------------------------------------------ #
    def _any_routable(self) -> bool:
        """Side-effect-free check for 'is any endpoint routable right now'."""
        return any(e.routable() for e in self._eps.values())

    def _all_down_is_validator_only(self) -> bool:
        """True when the fleet is unroutable AND every non-draining down endpoint tripped on the
        application-level validator (not transport). In that state blocking THIS call can't help —
        re-admitting an engine (even via the canary) just re-dispatches the same real prompt, which
        re-rejects — so ``generate`` uses the always-finite validator deadline
        (``block_all_down_validator_max_wait_s``) instead of the possibly-unbounded
        ``block_all_down_max_wait_s``. Draining endpoints are a planned takedown (they won't recover
        either) so they don't disqualify the classification; a *transport*-tripped peer does (it may
        genuinely recover on a plain probe -> normal block)."""
        if self._any_routable():
            return False
        down = [e for e in self._eps.values() if not e.draining]
        return bool(down) and all(e.validator_tripped for e in down)

    def _pick(self, *, exclude: Optional[set] = None) -> Optional[_Endpoint]:
        """Least-connections: the routable, non-``exclude`` endpoint with the fewest in-flight
        requests, ties broken by a rotating round-robin counter. ``None`` if nothing is routable.

        Two regimes, both balanced:
        - **Concurrent burst**: pick + ``inflight``++ are synchronous between awaits on the single
          rollout loop, so the first pick takes an idle engine and bumps it, the second sees it busy
          and takes the next — a simultaneous burst fans out across distinct engines.
        - **Serial load**: when calls complete before the next arrives, every engine is equally idle
          each time; the round-robin tie-break rotates through them instead of always choosing the
          name-smallest (which would concentrate all serial load on one engine).

        ``exclude`` skips engines already tried in the current ``generate`` call so intra-call
        failover lands on a *different* routable peer."""
        ex = exclude or ()
        routable = [e for e in self._eps.values() if e.routable() and e.name not in ex]
        if not routable:
            return None
        m = min(e.inflight for e in routable)
        cands = sorted((e for e in routable if e.inflight == m), key=lambda e: e.name)
        e = cands[self._rr % len(cands)]
        self._rr += 1
        return e

    # ---- public contract (drop-in for ExternalEClient) ----------------------- #
    async def generate(self, prompt: str, *, validate: Optional[Callable[[str], bool]] = None,
                       max_output_tokens: int | None = None) -> str:
        """Pick a healthy engine (fewest in-flight), delegate to its leaf, record the typed outcome,
        and return the model text. Never raises into the rollout: when the whole fleet is down (and
        blocking is off or its deadline elapses) it returns the chosen leaf's ``on_error_text``
        (``""`` by default), which can't parse to a ``<summary>`` — so the branch cleanly ends as
        ``no_summary`` exactly like the single-endpoint path. Success/failure for routing is the
        leaf's typed ``ok``/``hard`` (not whether the string is non-empty), so a configured
        ``on_error_text`` never looks healthy.

        ``validate`` (optional) is an application-level acceptance test on the returned TEXT — for
        external E, ``lambda t: extract_summary(t) is not None``. A leaf can return non-empty
        ``ok=True`` content that nonetheless can't produce a ``<summary>`` (a bad-but-responsive
        engine); with ``validate`` supplied, a rejected payload is recorded as a SOFT failure: it
        accumulates toward the breaker, the call fails over to a sibling this sweep, and a
        persistently malformed engine eventually trips and is routed around. The rejected text is
        still returned if no engine yields an accepted result (identical fall-through to
        ``no_summary`` as before). See ``docs/multi_endpoint_external_e.md`` §5.

        ``max_tokens`` (optional) overrides the leaves' ``max_output_tokens`` for this call only,
        for a non-E turn served by the same fleet (meta_reason_rl/v5/role_ablation.py)."""
        self._ensure_bg_task()
        if validate is not None:
            self._last_validate = validate   # let the recovery probe reuse the parser
        # Failover sweep → (block + re-sweep) until success, or no path left. Two layers keep
        # "an engine dies, the job survives" true by construction:
        #   1. INTRA-CALL SIBLING FAILOVER (always on): if the picked engine fails, try each OTHER
        #      routable engine at most once this call before giving up.
        #   2. BLOCK ON TOTAL OUTAGE (block_when_all_down, default on): once every routable engine
        #      has failed/tripped this sweep and none remain routable, wait for the recovery probe to
        #      re-admit one, then re-sweep — rather than returning "" into the all-branches-dropped
        #      crash. A shared deadline bounds the cumulative wait/retry.
        deadline = None
        if self.block_when_all_down and self.block_all_down_max_wait_s > 0:
            deadline = self._monotonic() + self.block_all_down_max_wait_s
        backoff = self.block_retry_initial_s
        max_attempts = len(self._eps)   # one attempt per distinct engine (the reachable cap)
        # A validator-ONLY total outage can never be rescued by blocking THIS call, so it uses its
        # own ALWAYS-FINITE deadline instead of the possibly unbounded block deadline (see __init__).
        val_deadline: Optional[float] = None
        last_text = ""
        while True:
            if not self._any_routable():
                if self._all_down_is_validator_only():
                    if self.block_all_down_validator_max_wait_s <= 0:
                        logger.error("[e_fleet] whole fleet down on application-level validator "
                                     "rejections only (no <summary>); no recovery path for this "
                                     "call — falling through (-> no_summary).")
                        return last_text
                    if val_deadline is None:
                        val_deadline = self._monotonic() + self.block_all_down_validator_max_wait_s
                    elif self._monotonic() >= val_deadline:
                        logger.error("[e_fleet] whole fleet still validator-down at the %.0fs "
                                     "validator deadline (persistent contract mismatch); falling "
                                     "through (-> no_summary).",
                                     self.block_all_down_validator_max_wait_s)
                        return last_text
                    # Bound the block by whichever deadline is nearer.
                    eff_deadline = val_deadline if deadline is None else min(deadline, val_deadline)
                else:
                    val_deadline = None       # outage is no longer validator-only; normal block
                    eff_deadline = deadline
                if not await self._wait_for_routable(deadline=eff_deadline):
                    return last_text     # blocking off, or bounded wait elapsed → no_summary
                backoff = self.block_retry_initial_s
            tried: set = set()
            validator_rejects = 0
            kw = {"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}
            backup = None     # (task, picked, started) launched while the current attempt ran
            task = None
            try:
                for _ in range(max(1, max_attempts)):
                    from_backup = backup is not None
                    if from_backup:
                        task, picked, started = backup
                        backup = None
                    else:
                        task, picked, started = self._launch(prompt, set(tried), validate, kw)
                    delay = self._hedge_delay() if validate is not None and self._may_hedge(validator_rejects) else None
                    if delay is not None:
                        done, _ = await asyncio.wait({task}, timeout=max(0.0, delay - (self._monotonic() - started)))
                        if not done and picked.get("name") is not None:
                            backup = self._launch_backup(prompt, tried | {picked["name"]}, validate, kw)
                    text, ok, name, vrej = await task
                    if from_backup:
                        self.hedges_used_total += 1
                    if ok:
                        return text
                    if name is None:
                        break                # nothing routable outside `tried` → leave the sweep
                    last_text = text
                    tried.add(name)
                    if vrej:
                        validator_rejects += 1
                        if 0 < self.validator_failover_max <= validator_rejects:
                            # validator_failover_max distinct engines, same weights, same miss:
                            # the PROMPT cannot produce a summary. Stop here rather than sweep the
                            # rest of the fleet -- every further attempt is a full generation that
                            # will fail the same way and charge one more replica. Fall through with
                            # the last text (-> that direction is dropped; the branch continues on
                            # its other directions, exactly as with a single endpoint). Not a fleet
                            # outage, so the block-when-all-down path below does not apply.
                            self.validator_sweep_exhausted_total += 1
                            logger.warning("[e_fleet] prompt rejected by validator on %d distinct "
                                           "engines (%s); giving up on this prompt (-> no summary "
                                           "for this direction).", validator_rejects,
                                           ", ".join(sorted(tried)))
                            return last_text
            finally:
                # The original answered (or the call ended): a pending backup is not needed.
                if backup is not None:
                    backup[0].cancel()
                    self.hedges_cancelled_total += 1
                if task is not None and not task.done():
                    task.cancel()     # generate() itself was cancelled mid-attempt
            # Sweep exhausted with no success. Block + re-sweep only when blocking is on.
            if not self.block_when_all_down:
                return last_text
            if deadline is not None and self._monotonic() >= deadline:
                logger.error("[e_fleet] all endpoints still failing at the deadline; "
                             "falling through (-> no_summary).")
                return last_text
            # A validator-only outage that keeps the engine(s) routable-but-rejecting (breaker not
            # yet tripped) also honors the bounded validator deadline.
            if (val_deadline is not None and self._all_down_is_validator_only()
                    and self._monotonic() >= val_deadline):
                logger.error("[e_fleet] fleet still validator-rejecting at the validator "
                             "deadline; falling through (-> no_summary).")
                return last_text
            if self._any_routable():
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, self.block_retry_max_s)

    def _launch(self, prompt: str, exclude: set, validate, kw: dict):
        picked: dict = {}
        task = asyncio.ensure_future(self._dispatch_one(
            prompt, exclude=exclude, validate=validate, picked=picked, **kw))
        return task, picked, self._monotonic()

    def _may_hedge(self, validator_rejects: int) -> bool:
        # Only when a failure of the current attempt would still allow another one.
        return self.hedge_enabled and (self.validator_failover_max <= 0
                                       or validator_rejects + 1 < self.validator_failover_max)

    def _hedge_delay(self) -> Optional[float]:
        """hedge_quantile of recent successful latencies (fleet-wide, refreshed every 30 s), floored
        at hedge_min_delay_s; None until hedge_min_samples successes have been seen."""
        now = self._monotonic()
        at, value = self._hedge_delay_cache
        if now - at < 30.0:
            return value
        pooled = sorted(x for e in self._eps.values() for x in e._latencies)
        value = None
        if len(pooled) >= max(1, self.hedge_min_samples):
            q = min(max(self.hedge_quantile, 0.0), 1.0)
            value = max(self.hedge_min_delay_s, pooled[int(q * (len(pooled) - 1))])
        self._hedge_delay_cache = (now, value)
        return value

    def _launch_backup(self, prompt: str, exclude: set, validate, kw: dict):
        if not any(e.routable() and e.name not in exclude and e.inflight < self.hedge_max_inflight
                   for e in self._eps.values()):
            return None
        self.hedges_launched_total += 1
        return self._launch(prompt, exclude, validate, kw)

    async def _wait_for_routable(self, *, deadline: Optional[float] = None) -> bool:
        """Block while no endpoint is routable, sleeping with capped exponential backoff so the
        background recovery probe (running on the same loop) can re-admit a recovered engine. Returns
        True once an endpoint is routable, or False if ``block_when_all_down`` is off or the
        (cumulative) ``deadline`` passes first (caller then falls through to ``""`` -> no_summary).
        ``deadline`` is an absolute monotonic time; ``None`` => wait forever."""
        if not self.block_when_all_down or self._any_routable():
            return self._any_routable()
        backoff = self.block_retry_initial_s
        waited_logged = False
        while not self._any_routable():
            if deadline is not None and self._monotonic() >= deadline:
                logger.error(
                    "[e_fleet] whole fleet still unroutable at the all-down deadline; falling "
                    "through (-> no_summary). (Transport outages use block_all_down_max_wait_s; "
                    "validator-only outages use block_all_down_validator_max_wait_s.)",
                )
                return False
            if not waited_logged:
                logger.warning(
                    "[e_fleet] whole fleet unroutable; blocking until an endpoint recovers "
                    "(block_when_all_down=True). The recovery probe keeps re-checking.",
                )
                waited_logged = True
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, self.block_retry_max_s)
        return True

    async def _dispatch_one(
        self, prompt: str, *, exclude: set,
        validate: Optional[Callable[[str], bool]] = None,
        max_output_tokens: int | None = None,
        picked: Optional[dict] = None,
    ) -> tuple[str, bool, Optional[str], bool]:
        """One dispatch to a single routable engine not in ``exclude``. Returns
        ``(text, ok, name, validator_rejected)`` — ``ok`` is the leaf's typed success AND (if
        ``validate`` is given) the payload passing that acceptance test, ``name`` the engine tried
        (``None`` if none was routable), ``validator_rejected`` True when the leaf succeeded at the
        transport level but the payload failed ``validate`` (so ``generate`` can cap the sweep for
        that case separately from transport failures). On failure ``text`` is the leaf's
        ``on_error_text`` (``""`` by default), EXCEPT a validator-rejected payload surfaces the real
        leaf text so ``generate``'s fall-through returns what the model actually said. No internal
        failover/retry — the caller (``generate``) drives sibling failover and blocking."""
        e = self._pick(exclude=exclude)
        if e is None:
            return "", False, None, False
        if picked is not None:
            picked["name"] = e.name
        if e.inflight == 0:
            e.last_activity_t = self._monotonic()   # idle -> busy: start the stall clock now
        e.inflight += 1
        t0 = self._monotonic()
        text, ok, hard = "", False, False
        try:
            text, ok, hard = await self._call_leaf(e.client, prompt, max_output_tokens=max_output_tokens)
        except Exception as exc:  # noqa: BLE001 — leaf shouldn't raise, but never crash the rollout
            logger.warning("[e_fleet] endpoint %r raised (unexpected): %s", e.name, exc)
        finally:
            e.inflight -= 1
            e.last_activity_t = self._monotonic()
            e.stall_ping_failures = 0
        latency = self._monotonic() - t0

        # Classification comes from the leaf's TYPED result (generate_ex), NOT from whether the
        # returned string is non-empty: a configured on_error_text fallback (e.g. "ERROR") would
        # otherwise look like a healthy, low-latency success and never trip the breaker. ok => real
        # model content; hard => non-retryable 4xx (config/liveness) which trips immediately.
        #
        # Then apply the application-level `validate` gate: a leaf can return non-empty ok=True
        # content that still can't produce a <summary> (a bad-but-responsive engine). So a rejected
        # payload is demoted to a SOFT failure (hard=False): it accrues toward the breaker and this
        # call fails over to a sibling, but the real (malformed) text is surfaced as the fall-through
        # value in case no engine yields an accepted result.
        if ok and validate is not None and not self._validate_ok(validate, text):
            # One line per rejection, with the two facts that separate "ran out of budget"
            # (no </think>: the reasoning never closed) from "closed but drifted off-format"
            # (</think> present, no <summary>). The rejected text itself is never recorded
            # anywhere else -- failover hides it from every rollout metric -- so this is the
            # only place the miss distribution can be measured.
            logger.warning("[e_fleet] endpoint %r validator rejected E output: len=%d "
                           "think_closed=%s summary_open=%s latency=%.0fs "
                           "(replica validator_fails=%d/%d)",
                           e.name, len(text), "</think>" in text, "<summary>" in text, latency,
                           e.validator_failures + 1, self.validator_fail_threshold)
            self._record_failure(e, hard=False, validator=True)
            return text, False, e.name, True
        if ok:
            self._record_success(e, latency, validated=validate is not None)
            return text, True, e.name, False
        self._record_failure(e, hard=hard, started_at=t0)
        return (getattr(e.client, "on_error_text", "") or ""), False, e.name, False

    @staticmethod
    def _validate_ok(validate: Callable[[str], bool], text: str) -> bool:
        """Run the caller's acceptance test, treating a raising/None validator as a rejection — a
        validator bug must degrade to 'malformed' (soft failure + failover), never crash the rollout
        or silently accept."""
        try:
            return bool(validate(text))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[e_fleet] E-output validator raised (treating as reject): %s", exc)
            return False

    @staticmethod
    async def _call_leaf(client, prompt: str, *, max_output_tokens: int | None = None) -> tuple[str, bool, bool]:
        """Call a leaf client and return ``(text, ok, hard)``. Prefers the typed ``generate_ex``
        (ExternalEClient); falls back to the string ``generate`` for any client that only implements
        that — there, a non-empty string is treated as success and failures are always 'soft'."""
        overrides = {"max_output_tokens": max_output_tokens} if max_output_tokens is not None else {}
        gen_ex = getattr(client, "generate_ex", None)
        if gen_ex is not None:
            res = await gen_ex(prompt, **overrides)
            return res.text, res.ok, res.hard
        text = await client.generate(prompt, **overrides)
        return text, bool(text), False

    async def aclose(self) -> None:
        """Per-event-loop cleanup, mirroring ``ExternalEClient.aclose`` — and, like it, REUSABLE: the
        colocate path calls this after every ``generate_sequences`` to close loop-bound HTTP sessions
        before the loop dies, then reuses the SAME fleet object on the next batch's fresh loop. So
        this cancels the current loop's background probe task and closes the leaf sessions, but does
        NOT permanently disable the fleet — the next ``generate`` re-creates the task on the new loop
        via ``_ensure_bg_task``. Idempotent."""
        await self._cancel_bg_task()
        for e in self._eps.values():
            try:
                await e.client.aclose()
            except Exception:  # noqa: BLE001
                pass

    async def _cancel_bg_task(self) -> None:
        task, self._bg_task, self._bg_loop = self._bg_task, None, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    # ---- background recovery probe loop -------------------------------------- #
    def _ensure_bg_task(self) -> None:
        """Start (or rebind) the background task on the CURRENT event loop. Colocate runs a fresh
        loop per ``generate_sequences`` (and ``aclose`` drops the task after each); mirror
        ``ExternalEClient._client_for_loop``'s loop-rebind so the task is always (re)created on the
        live loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._bg_task is None or self._bg_loop is not loop or self._bg_task.done():
            self._bg_loop = loop
            self._bg_task = loop.create_task(self._bg_loop_fn())
            self._hb_wall = _time.monotonic()
            self._hb_thread_id = threading.get_ident()
            if self.freeze_threshold_s > 0 and (self._stack_thread is None
                                                or not self._stack_thread.is_alive()):
                self._stack_thread = threading.Thread(
                    target=self._stack_watchdog, name="e_fleet-freeze-stacks", daemon=True)
                self._stack_thread.start()

    def _stack_watchdog(self) -> None:
        """Daemon thread: while the loop thread's heartbeat is stale by more than
        ``freeze_threshold_s``, log that thread's Python stack (once at detection, then every
        60 s for as long as the freeze lasts). Never raises."""
        logged_at = 0.0
        while True:
            _time.sleep(1.0)
            try:
                if self._bg_task is None or self._bg_task.done():
                    return
                now = _time.monotonic()
                stale = now - self._hb_wall
                if stale < self.freeze_threshold_s or now - logged_at < 60.0:
                    continue
                logged_at = now
                frame = sys._current_frames().get(self._hb_thread_id or -1)
                if frame is None:
                    continue
                stack = "".join(traceback.format_stack(frame)[-12:])
                logger.warning("[e_fleet] event loop has not ticked for %.0fs; loop thread is "
                               "here:\n%s", stale, stack)
            except Exception:  # noqa: BLE001
                continue

    async def _bg_loop_fn(self) -> None:
        """Periodically probe unhealthy endpoints (recovery). Runs until cancelled (by
        ``aclose``/``_cancel_bg_task`` when its event loop ends). Failures here never propagate —
        health must not break a rollout. The try/except is INSIDE the loop so an unexpected
        (non-cancel) exception can't permanently kill recovery: if it did and the fleet were fully
        down, a ``generate`` blocked in ``_wait_for_routable(deadline=None)`` would hang the trainer
        forever."""
        tick = min(1.0, self.health_probe_interval_s)
        last = self._monotonic()
        next_probe = last + self.health_probe_interval_s
        while True:
            try:
                await asyncio.sleep(tick)
                now = self._monotonic()
                self._hb_wall = _time.monotonic()
                if self.freeze_threshold_s > 0 and now - last > self.freeze_threshold_s:
                    self._freeze_start, self._freeze_end = last, now
                    self.freezes_total += 1
                    logger.warning("[e_fleet] event loop was unresponsive for %.0fs; transport "
                                   "failures of calls that overlapped it will not count toward "
                                   "the breaker.", now - last)
                last = now
                if now >= next_probe:
                    next_probe = now + self.health_probe_interval_s
                    await self._probe_unhealthy()
                    await self._watch_stalled()
                    last = self._monotonic()   # probes are awaited work, not a freeze
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("[e_fleet] background loop error (ignored): %s", exc)

    async def _probe_unhealthy(self) -> None:
        """Send a cheap probe to each unhealthy (non-draining) endpoint; promote after
        ``health_recovery_successes`` consecutive good probes. Uses the same typed classification as a
        real call (``_call_leaf``) so a configured ``on_error_text`` fallback can't be mistaken for a
        successful probe.

        For an endpoint tripped by the APPLICATION-LEVEL validator (``validator_tripped``: it returned
        non-empty text with no ``<summary>``, not a transport error) a plain liveness probe is not
        enough — the engine is responsive, so it would recover and then re-fail the real validator
        immediately, looping forever under the all-down block. Such an endpoint is only re-admitted
        when a CANARY probe (``probe_prompt_validate``, a real E prompt) both succeeds at transport AND
        its output passes the same acceptance test that tripped it (``self._last_validate``). Without a
        canary configured we do NOT re-admit a validator-tripped endpoint on the transport-only
        ``ping``; it stays quarantined and the all-validator-down fall-through in ``generate`` is the
        safety net against an unbounded hang.

        Probes run CONCURRENTLY across endpoints, and the transport ``ping`` goes through the
        client's semaphore-free ``probe`` (a few tokens, no retry loop) when the client has one.
        The serial, semaphored version sat behind tripped replicas that were still draining 64
        in-flight generations, so after a wave-onset trip (job 2411128, 2026-09-23 10:16) the
        first re-admission came 13 min later with the whole fleet blocked. The canary (a real E
        prompt whose output must validate) still uses the ordinary call path."""
        can_canary = self.probe_prompt_validate is not None and self._last_validate is not None
        targets = []
        for e in list(self._eps.values()):
            if e.healthy or e.draining:
                continue
            gate_on_validator = e.validator_tripped and self._last_validate is not None
            if gate_on_validator and not can_canary:
                e.consecutive_probe_ok = 0
                continue
            targets.append((e, gate_on_validator and can_canary))
        if not targets:
            return
        results = await asyncio.gather(
            *(self._probe_one(e, canary=canary) for e, canary in targets), return_exceptions=True)
        for (e, _canary), ok in zip(targets, results):
            if ok is True:
                e.consecutive_probe_ok += 1
                if e.consecutive_probe_ok >= self.health_recovery_successes:
                    self._recover(e)
            else:
                e.consecutive_probe_ok = 0

    async def _watch_stalled(self) -> None:
        """Stall watchdog for HEALTHY engines. An engine with in-flight work and no completed call
        for ``stall_probe_after_s`` is either busy (a wave of fresh ~100k-token prompts takes minutes
        to prefill before the first token) or dead (tunnel dropped mid-stream, engine hung). A
        semaphore-free ping tells the two apart: it answers -> busy, clock restarts; it fails ->
        transport trip, and the calls parked on that engine fail over as they time out on the
        3600 s total budget. Pings run concurrently and never raise."""
        if self.stall_probe_after_s <= 0:
            return
        now = self._monotonic()
        stalled = [e for e in self._eps.values()
                   if e.healthy and not e.draining and e.inflight > 0
                   and now - e.last_activity_t >= self.stall_probe_after_s]
        if not stalled:
            return
        self.stall_probes_total += len(stalled)
        results = await asyncio.gather(
            *(self._probe_one(e, canary=False) for e in stalled), return_exceptions=True)
        done = self._monotonic()
        if self._freeze_end >= now:
            # The loop stalled while the pings were out: their timers fired late, so a "failed"
            # ping says nothing about the engine (job 2413941, 2026-09-23 16:50: 23 pings sent
            # at 16:24 "timed out" at 16:50 while calls on those engines were completing).
            return
        for e, ok in zip(stalled, results):
            if ok is True or e.last_activity_t > now:
                # answered, or a real call completed while the ping was out: alive either way
                e.stall_ping_failures = 0
                e.last_activity_t = max(e.last_activity_t, done)
                continue
            e.stall_ping_failures += 1
            if e.stall_ping_failures < 2:
                continue        # one failed ping is not a verdict; ask again next round
            e.stall_ping_failures = 0
            self.stall_trips_total += 1
            logger.warning("[e_fleet] endpoint %r: %d in flight, nothing completed for %.0fs and "
                           "two consecutive liveness pings failed -- tripping (stall watchdog).",
                           e.name, e.inflight, max(0.0, done - e.last_activity_t))
            self._trip(e, cause="transport")

    async def _probe_one(self, e: _Endpoint, *, canary: bool) -> bool:
        """One probe of one endpoint: True iff it passed. Never raises."""
        try:
            if canary:
                text, ok, _hard = await self._call_leaf(e.client, self.probe_prompt_validate)
                return bool(ok) and self._validate_ok(self._last_validate, text)
            probe_fn = getattr(e.client, "probe", None)
            if probe_fn is not None:
                res = await probe_fn(self.probe_prompt)
                return bool(res.ok)
            _text, ok, _hard = await self._call_leaf(e.client, self.probe_prompt)
            return bool(ok)
        except Exception:  # noqa: BLE001
            return False

    # ---- manual membership control (used by the fleet-file watcher; also handy in tests) #
    def add_endpoint(self, e: _Endpoint, *, start_unhealthy: bool = True) -> None:
        """Add a new endpoint mid-run. By default it enters UNHEALTHY so it must pass the
        recovery-probe gate before receiving live traffic (a bad/typo'd URL thus self-quarantines).
        Caller is responsible for the loopback-collision re-check."""
        if e.name in self._eps:
            raise ValueError(f"add_endpoint: name {e.name!r} already present.")
        if start_unhealthy:
            e.healthy = False
            e.consecutive_probe_ok = 0
        self._eps[e.name] = e

    def drain_endpoint(self, name: str) -> None:
        """Mark an endpoint draining: it stops receiving new work; existing in-flight calls finish.
        Use ``drain_grace_s`` + this for a zero-loss planned takedown."""
        e = self._eps.get(name)
        if e is not None:
            e.draining = True

    def remove_endpoint(self, name: str) -> Optional[_Endpoint]:
        """Remove an endpoint from routing entirely (does NOT close its client — the caller decides,
        since draining in-flight calls may still reference it)."""
        return self._eps.pop(name, None)

    # ---- telemetry ----------------------------------------------------------- #
    def stats(self) -> dict[str, float]:
        """Fleet telemetry for the v3 ``_metrics`` override, namespaced under ``e_fleet/``.

        Three tiers, sized so panel count grows with NODES (a handful) not replicas:
          - **fleet scalars** (constant): node/replica counts, health, rare-event totals.
          - **per-node rollups** (``e_fleet/node/{node}/...``): replicas on a node are assumed
            strongly correlated, so we pool them — Σ inflight/calls, pooled fail-frac + p50,
            healthy fraction — instead of one panel set per replica.
          - **worst/best-replica spread** (``e_fleet/spread/{stat}/...``, constant): the outlier
            signal node-pooling hides — is any ONE replica slow / overloaded / failing. Only
            emitted when there is >1 replica per node on average (``dp_size > 1``); with one
            engine per node the node rollup already IS the replica.
        """
        import statistics
        from collections import defaultdict

        eps = list(self._eps.values())
        by_node: dict[str, list[_Endpoint]] = defaultdict(list)
        for e in eps:
            by_node[e.node or _node_of(e.name)].append(e)

        m: dict[str, float] = {}
        # --- fleet scalars ---------------------------------------------------- #
        m["e_fleet/n_nodes"] = float(len(by_node))
        m["e_fleet/n_replicas"] = float(len(eps))
        m["e_fleet/n_healthy"] = float(sum(1 for e in eps if e.healthy))
        # Replicas currently QUARANTINED because of the validator (not "last event was a miss",
        # which is what this counted before the flag was moved to the trip).
        m["e_fleet/n_validator_tripped"] = float(
            sum(1 for e in eps if e.validator_tripped and not e.healthy))
        m["e_fleet/breaker_trips_total"] = float(sum(e.breaker_trips for e in eps))
        # Cumulative validator misses fleet-wide, and prompts abandoned at validator_failover_max.
        # Their ratio is the fraction of misses that are prompt-level (the same prompt failing on
        # every engine it touched) rather than a one-off sample.
        m["e_fleet/validator_rejections_total"] = float(self.validator_rejections_total)
        m["e_fleet/validator_sweep_exhausted_total"] = float(self.validator_sweep_exhausted_total)
        m["e_fleet/stall_probes_total"] = float(self.stall_probes_total)
        if self.hedge_enabled:
            m["e_fleet/hedges_launched_total"] = float(self.hedges_launched_total)
            m["e_fleet/hedges_used_total"] = float(self.hedges_used_total)
            m["e_fleet/hedges_cancelled_total"] = float(self.hedges_cancelled_total)
            m["e_fleet/hedge_delay_s"] = float(self._hedge_delay_cache[1] or 0.0)
        m["e_fleet/stall_trips_total"] = float(self.stall_trips_total)
        m["e_fleet/loop_freezes_total"] = float(self.freezes_total)
        m["e_fleet/freeze_ignored_failures_total"] = float(self.freeze_ignored_failures_total)

        # --- per-node rollups ------------------------------------------------- #
        for node, ne in by_node.items():
            p = f"e_fleet/node/{node}"
            calls = sum(e.calls for e in ne)
            fails = sum(e.failures for e in ne)
            pooled_lat = [x for e in ne for x in e._latencies]
            m[f"{p}/inflight"] = float(sum(e.inflight for e in ne))
            m[f"{p}/calls"] = float(calls)
            m[f"{p}/fail_frac"] = (fails / calls) if calls else 0.0
            m[f"{p}/p50_latency_s"] = float(statistics.median(pooled_lat)) if pooled_lat else 0.0
            m[f"{p}/healthy_frac"] = sum(1 for e in ne if e.healthy) / max(len(ne), 1)

        # --- worst/best-replica spread (dp_size > 1 only) --------------------- #
        # Node rollups average away a single bad replica; these recover it. Constant panel
        # count regardless of fleet size. Skipped when replicas == nodes (nothing to spread).
        if len(eps) > len(by_node):
            def _p50(e: _Endpoint) -> float:
                return float(statistics.median(e._latencies)) if e._latencies else 0.0

            lat = [_p50(e) for e in eps]
            infl = [float(e.inflight) for e in eps]
            ff = [(e.failures / e.calls) if e.calls else 0.0 for e in eps]
            m["e_fleet/spread/p50_latency_s/max"] = max(lat)  # slowest replica
            m["e_fleet/spread/p50_latency_s/min"] = min(lat)  # fastest replica
            m["e_fleet/spread/inflight/max"] = max(infl)      # routing imbalance
            m["e_fleet/spread/inflight/min"] = min(infl)
            m["e_fleet/spread/fail_frac/max"] = max(ff)       # worst replica's failure rate
        return m
