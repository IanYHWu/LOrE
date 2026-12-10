"""Pluggable E-step execution backends for the LOrE orchestration loop.

``_run_e`` dispatches each E (executor) call through an ``EBackend``. This lets
the E role run on: the shared policy engine (default), a separate in-process
engine, a served endpoint, OR a **router** that fans E calls across several of
these at once (e.g. a local E engine + a remote E endpoint) — the load-balanced
multi-E setup.

All backends are duck-typed against objects the orchestrator already holds
(``AsyncVLLM`` for local, ``ERemoteClient`` for remote, a ``SamplingCfg`` with
``.to_params(seed=…)``), so this module imports nothing heavy and can't create
an import cycle.
"""
from __future__ import annotations

import itertools


class LocalEBackend:
    """E runs on an in-process vLLM engine (its OWN tokenizer / chat template)."""

    def __init__(self, engine, label: str = "local"):
        self.engine = engine
        self.label = label

    async def run_e(self, user: str, e_sampling, seed):
        prompt = self.engine.format_chat([{"role": "user", "content": user}])
        return await self.engine.generate(prompt, e_sampling.to_params(seed=seed))


class RemoteEBackend:
    """E runs on a served endpoint via ERemoteClient (server applies its own
    chat template; sampling lives on the client's request body)."""

    def __init__(self, client, label: str = "remote"):
        self.client = client
        self.label = label

    async def run_e(self, user: str, e_sampling, seed):
        return await self.client.generate(user)


class RemoteRoleEngine:
    """The served E model standing in for the policy engine on ONE role (MR or FA).

    Evaluates a v5 role-ablation checkpoint the way it was trained: there the frozen
    role went to the E fleet as one user message with that role's own token budget,
    and the policy produced only the other role. This duck-types the slice of
    ``AsyncVLLM`` the orchestrator uses for MR/FA: ``format_chat`` hands back the user
    text (the server applies the E model's chat template, as in training) and
    ``generate`` takes the budget from the role's sampling params; temperature and
    top_p are the client's. No log-probs, so it cannot back ``capture_entropy``.
    """

    def __init__(self, client, label: str = "remote-role"):
        self.client = client
        self.label = label

    def format_chat(self, messages, **_):
        if len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("RemoteRoleEngine serves single user-turn prompts only")
        return messages[0]["content"]

    async def generate(self, prompt: str, params) -> str:
        return await self.client.generate(prompt, max_tokens=params.max_tokens)

    async def generate_full(self, prompt, params):
        raise NotImplementedError("RemoteRoleEngine has no log-probs (capture_entropy)")

    async def shutdown(self) -> None:
        await self.client.close()


class RouterEBackend:
    """Fan E calls across several backends.

    Runs in ONE asyncio loop, so the backend pick + in-flight bookkeeping happen
    synchronously between awaits — no lock needed (same reasoning as the fleet
    proxy's round-robin).

    policy:
      - ``"least_outstanding"`` (default): dispatch to the backend with the
        fewest in-flight calls (ties broken round-robin). Self-balances across
        heterogeneous capacity — a bigger/faster backend (e.g. an 8-GPU remote
        vs a 4-GPU local) drains quicker, holds fewer in-flight, and so receives
        proportionally more traffic, with no hand-tuned weights.
      - ``"weighted"``: static weighted round-robin; ``weights`` ∝ capacity.
      - ``"round_robin"``: strict rotation (ignores capacity — can bottleneck on
        the smaller backend).
    """

    def __init__(self, backends, policy: str = "least_outstanding", weights=None):
        if not backends:
            raise ValueError("RouterEBackend needs >=1 backend")
        self.backends = list(backends)
        self.policy = policy
        n = len(self.backends)
        self._inflight = [0] * n
        self._dispatched = [0] * n
        self._rr = 0
        self._sched_it = None
        if policy == "weighted":
            w = list(weights) if weights else [1] * n
            if len(w) != n:
                raise ValueError("weights length must match number of backends")
            sched: list[int] = []
            for i, wi in enumerate(w):
                sched.extend([i] * max(1, int(wi)))
            self._sched_it = itertools.cycle(sched)
        elif policy not in ("least_outstanding", "round_robin"):
            raise ValueError(f"unknown router policy: {policy}")

    def _pick(self) -> int:
        if self.policy == "least_outstanding":
            m = min(self._inflight)
            cands = [i for i, v in enumerate(self._inflight) if v == m]
            i = cands[self._rr % len(cands)]
            self._rr += 1
            return i
        if self.policy == "weighted":
            return next(self._sched_it)
        i = self._rr % len(self.backends)  # round_robin
        self._rr += 1
        return i

    async def run_e(self, user: str, e_sampling, seed):
        i = self._pick()
        self._inflight[i] += 1
        self._dispatched[i] += 1
        try:
            return await self.backends[i].run_e(user, e_sampling, seed)
        finally:
            self._inflight[i] -= 1

    def stats(self) -> dict:
        return {
            "policy": self.policy,
            "dispatched": {self.backends[i].label: self._dispatched[i]
                           for i in range(len(self.backends))},
            "inflight": {self.backends[i].label: self._inflight[i]
                         for i in range(len(self.backends))},
        }


__all__ = ["LocalEBackend", "RemoteEBackend", "RemoteRoleEngine", "RouterEBackend"]
