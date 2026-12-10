"""Per-problem trajectory buffer for prefix-conditioned v3 RL.

See ``TRAJECTORY_BUFFER_PLAN.md``. The idea: instead of generating every v3
(MR / E / FA) trajectory from scratch each train step (the E traces are the
expensive part — up to 50k tokens, ~3 directions/layer), we keep a per-problem
buffer of full trajectories, warm-started offline. Each train step samples a
*prefix* of `sampled_step` completed layers from a buffered trajectory as frozen
conditioning context (frontier text only — never a trained row), and the manager
resumes its normal loop, generating only the remaining layers + the final-answer
step. Fresh on-policy completions are written back, so the buffer drifts on-policy.

This module is the storage + sampling + persistence core. It is intentionally
**import-light** (no torch / verl): it is consumed by the rollout manager (in the
training env) AND by the offline warm-start build + the dataset pre-filter in
``main.py``, which must load it without the heavy stack.

Key design points carried from the plan:

- **Problem key** (``problem_key``) is ``sha1(normalize(question))``. The dataset
  carries NO durable per-row id (verified against ``data_utils/build_mr_rl_v1.py``),
  so the problem text is the only stable identity. The SAME helper must drive the
  offline build, the dataset pre-filter, and the manager — so it lives here and
  nowhere else.
- **Frontier-only** storage: a buffered trajectory stores the ``Exploration``
  content per layer (what ``render_frontier`` consumes), not token ids. The prefix
  is pure context, so there is no staleness / importance-ratio concern.
- **Coverage is fixed**: the buffer's key set IS the trainable problem set. A
  problem is never removed (only refreshed / evicted within its own slot, ≥1 kept),
  so the key set is invariant across the run — which the resume logic relies on.
- **Persistence**: the buffer is snapshotted into each ``global_step_{N}/`` dir and
  reloaded on resume (atomic writes; a meta sidecar stamps the key algorithm).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
from dataclasses import asdict, dataclass, field

# Reuse the inference-side Exploration verbatim so the buffer feeds render_frontier
# directly with no conversion. This import is pure-Python (inference.lore.prompts
# has no vLLM dependency; the package __init__ lazy-imports the orchestrator).
from inference.lore.prompts import Exploration

# Bump whenever the problem_key normalization changes — stamped into the buffer's
# meta sidecar and checked on reload so a normalization drift between runs can never
# silently shift keys (it hard-errors instead). See TRAJECTORY_BUFFER_PLAN.md §4i.
KEY_ALGO = "sha1-normws-v1"

_WS_RE = re.compile(r"\s+")


def _normalize_problem(text: str) -> str:
    """Fixed, minimal normalization for the problem key: strip + collapse internal
    whitespace runs to single spaces. MUST be identical across the offline build,
    the dataset pre-filter, and the manager — that is the whole point of having one
    helper. Changing this requires bumping ``KEY_ALGO``."""
    return _WS_RE.sub(" ", (text or "").strip())


def problem_key(problem_text: str) -> str:
    """Stable per-problem key = ``sha1(normalize(problem_text))`` (hex).

    The dataset has no durable row id, so the (normalized) problem text is the key.
    Duplicate problem strings collapse to one key — fine, they are the same problem
    and their trajectories pool under that key.
    """
    norm = _normalize_problem(problem_text)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class BufferedTrajectory:
    """One stored v3 trajectory: the completed-layer frontier content + provenance.

    ``layers[k]`` is the list of ``Exploration`` for layer ``k+1`` (exactly what
    ``inference.lore.prompts.render_frontier`` consumes). No token ids are stored —
    a prefix of these layers is rendered to frontier *text* and used as conditioning
    context, never as a trained row.
    """

    key: str                                   # problem_key(problem)
    problem: str                               # self-contained; redundant with the dataset
    layers: list[list[Exploration]] = field(default_factory=list)
    termination: str = "terminated"            # provenance / diag
    terminal_answer: str | None = None         # provenance / diag (NOT used as context)
    reward: float | None = None                # last judged reward (diag / optional eviction)
    origin: str = "offline"                    # "offline" | "step_{N}"
    version: int = -1                          # weight-version at generation (-1 = offline)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    # ---- (de)serialization ----
    def to_json(self) -> dict:
        return {
            "key": self.key,
            "problem": self.problem,
            "layers": [[asdict(e) for e in layer] for layer in self.layers],
            "termination": self.termination,
            "terminal_answer": self.terminal_answer,
            "reward": self.reward,
            "origin": self.origin,
            "version": self.version,
        }

    @classmethod
    def from_json(cls, d: dict) -> "BufferedTrajectory":
        layers = [[Exploration(**e) for e in layer] for layer in d.get("layers", [])]
        return cls(
            key=d["key"],
            problem=d.get("problem", ""),
            layers=layers,
            termination=d.get("termination", "terminated"),
            terminal_answer=d.get("terminal_answer"),
            reward=d.get("reward"),
            origin=d.get("origin", "offline"),
            version=int(d.get("version", -1)),
        )


# --------------------------------------------------------------------------- #
# Buffer
# --------------------------------------------------------------------------- #
class TrajectoryBuffer:
    """Per-problem store of v3 trajectories with prefix sampling + bounded slots.

    Access is from the rollout manager's coroutines (single event loop). Sampling
    is a cheap read (copies the prefix); ``update`` mutates a slot. All buffer access
    is synchronous (this class never awaits), and in the colocate path it happens
    sequentially — prefixes are sampled before the rollout and writeback runs after it
    fully returns — so there is no concurrent mutation and no lock is needed.
    """

    def __init__(self, *, max_per_problem: int = 8, max_sampled_step: int = 4,
                 sampled_step_dist: str = "uniform", evict: str = "fifo",
                 seed: int = 0):
        if max_per_problem < 1:
            raise ValueError("max_per_problem must be >= 1")
        if max_sampled_step < 0:
            raise ValueError("max_sampled_step must be >= 0")
        if sampled_step_dist != "uniform":
            raise NotImplementedError(
                f"sampled_step_dist={sampled_step_dist!r} not supported — only 'uniform'."
            )
        if evict not in ("fifo", "oldest"):
            raise NotImplementedError(f"evict={evict!r} not supported — use 'fifo'.")
        self.max_per_problem = int(max_per_problem)
        self.max_sampled_step = int(max_sampled_step)
        self.sampled_step_dist = sampled_step_dist
        self.evict = evict
        # key -> list[BufferedTrajectory], FIFO order (oldest first; newest appended).
        self._store: dict[str, list[BufferedTrajectory]] = {}
        self._rng = random.Random(seed)

    # ---- membership / coverage ----
    def __len__(self) -> int:
        return sum(len(v) for v in self._store.values())

    def num_problems(self) -> int:
        return len(self._store)

    def has(self, key: str) -> bool:
        return key in self._store and len(self._store[key]) > 0

    def problem_keys(self) -> set[str]:
        """The set of problem keys with >=1 trajectory — i.e. the trainable set."""
        return {k for k, v in self._store.items() if v}

    # ---- sampling (read) ----
    def sample_prefix(self, key: str, *, on_miss: str = "error") -> tuple[list[Exploration], int]:
        """Pick one trajectory for ``key`` (uniform among its entries), then a
        ``sampled_step`` uniform in ``[0, min(max_sampled_step, len(traj.layers))]``,
        and return ``(traj.layers[:sampled_step], sampled_step)``.

        The returned layer list is a SHALLOW copy of the slice (a fresh outer list;
        the inner ``Exploration`` objects are immutable enough to share — they are
        only read by ``render_frontier``). ``sampled_step == 0`` yields an empty
        prefix (generate the whole trajectory on-policy from this problem's
        frontier-free start — the shallow end of prefix sampling).

        ``on_miss`` says what an UNCOVERED key means:
          * ``"error"`` (default): the dataset is pre-filtered to ``problem_keys``
            (plan §4-pre), so a miss is a contract violation — assert.
          * ``"empty_prefix"``: the train set is allowed to carry problems the buffer
            has never seen (a dataset revision added them). They start from scratch
            — ``([], 0)`` — and their first clean completions are written back like
            any other, so the key is covered from then on.
        """
        trajs = self._store.get(key)
        if not trajs:
            if on_miss == "empty_prefix":
                return [], 0
            assert trajs, (
                f"sample_prefix called for uncovered key {key!r} — the train set must be "
                "pre-filtered to the buffer's problem_keys() (plan §4-pre), or set "
                "meta_reasoning.buffer.uncovered=empty_prefix to start such problems "
                "from scratch."
            )
        traj = self._rng.choice(trajs)
        hi = min(self.max_sampled_step, traj.num_layers)
        sampled_step = self._rng.randint(0, hi) if hi > 0 else 0
        prefix = list(traj.layers[:sampled_step])
        return prefix, sampled_step

    # ---- update (write) ----
    def update(self, traj: BufferedTrajectory) -> None:
        """Append ``traj`` to its key's slot, evicting the oldest down to
        ``max_per_problem``. NEVER removes a key entirely (a key always keeps >=1
        entry once present), so the buffer's key set — the trainable problem set —
        stays invariant for the run (plan §4g / §4i)."""
        slot = self._store.setdefault(traj.key, [])
        slot.append(traj)
        # FIFO eviction: drop oldest until within cap. Since we just appended, the
        # cap is >=1, so the new entry is never the one evicted.
        if len(slot) > self.max_per_problem:
            del slot[: len(slot) - self.max_per_problem]

    # ---- persistence (§4i) ----
    def meta(self) -> dict:
        """Sidecar metadata stamped next to a snapshot; ``key_algo`` is checked on
        reload so a key-normalization change between runs is caught (not silent)."""
        keys = self.problem_keys()
        return {
            "key_algo": KEY_ALGO,
            "n_problems": len(keys),
            "n_trajectories": len(self),
            "max_per_problem": self.max_per_problem,
            "max_sampled_step": self.max_sampled_step,
            # a sample key for the reload re-derivation tripwire (empty if no problems)
            "problem_key_sample": next(iter(sorted(keys)), None),
        }

    def _iter_jsonl_lines(self):
        for slot in self._store.values():
            for traj in slot:
                yield json.dumps(traj.to_json())

    def save_jsonl(self, path: str) -> None:
        """Write all trajectories as JSONL, ATOMICALLY (write ``*.tmp`` in the same
        dir, then ``os.replace``) so a concurrent resume never loads a half-written
        buffer. Also writes a ``<path>.meta.json`` sidecar."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            for line in self._iter_jsonl_lines():
                f.write(line + "\n")
        os.replace(tmp, path)
        meta_path = f"{path}.meta.json"
        meta_tmp = f"{meta_path}.tmp"
        with open(meta_tmp, "w") as f:
            json.dump(self.meta(), f, indent=2)
        os.replace(meta_tmp, meta_path)

    async def save_jsonl_async(self, path: str, *, yield_every: int = 50) -> None:
        """``save_jsonl`` for the fully-async rollouter, which runs the save ON its single
        generation event loop. The synchronous version encodes ~1.4 GB of JSON without
        yielding, so the loop was frozen for ~6 min per checkpoint (job 2413941,
        2026-09-23 14:00-14:06): no E response was consumed, and every aiohttp timer that
        expired meanwhile fired at once on resume, tripping the fleet breaker on healthy
        engines. This variant takes a point-in-time snapshot of the store first (a shallow
        copy of each slot: cheap, no await, so a concurrent ``_writeback`` cannot interleave
        with it) and then encodes + writes ``yield_every`` lines at a time, yielding to the
        loop between chunks. Same atomic ``*.tmp`` + ``os.replace`` contract as ``save_jsonl``."""
        snapshot = [traj for slot in self._store.values() for traj in list(slot)]
        meta = self.meta()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            for i in range(0, len(snapshot), yield_every):
                f.write("".join(json.dumps(t.to_json()) + "\n" for t in snapshot[i:i + yield_every]))
                await asyncio.sleep(0)
        os.replace(tmp, path)
        meta_path = f"{path}.meta.json"
        meta_tmp = f"{meta_path}.tmp"
        with open(meta_tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(meta_tmp, meta_path)

    def serialize_to_bytes(self) -> bytes:
        """Serialize the whole buffer to JSONL bytes (for the async remote snapshot —
        the rollouter owns the live buffer; the trainer writes these bytes into the
        checkpoint dir)."""
        return ("".join(line + "\n" for line in self._iter_jsonl_lines())).encode("utf-8")

    def _load_lines(self, lines) -> None:
        store: dict[str, list[BufferedTrajectory]] = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            traj = BufferedTrajectory.from_json(json.loads(line))
            store.setdefault(traj.key, []).append(traj)
        # Respect the per-problem cap on load (a hand-edited / over-seeded file might
        # exceed it); keep the newest (tail), matching FIFO eviction.
        for k, slot in store.items():
            if len(slot) > self.max_per_problem:
                store[k] = slot[len(slot) - self.max_per_problem:]
        self._store = store

    def replace_from_jsonl(self, path: str) -> None:
        """Swap the in-memory store for the contents of ``path`` (resume path). In
        place so the manager's live reference stays valid."""
        with open(path) as f:
            self._load_lines(f)

    @classmethod
    def from_jsonl(cls, path: str, **kw) -> "TrajectoryBuffer":
        """Construct a buffer and load it from a JSONL warm-start / snapshot file."""
        buf = cls(**kw)
        buf.replace_from_jsonl(path)
        return buf

    # ---- diagnostics ----
    def stats(self) -> dict[str, float]:
        sizes = [len(v) for v in self._store.values() if v]
        depths = [t.num_layers for v in self._store.values() for t in v]
        n = max(len(sizes), 1)
        nd = max(len(depths), 1)
        return {
            "buffer/n_problems": float(len(sizes)),
            "buffer/n_trajectories": float(len(self)),
            "buffer/size_mean": float(sum(sizes) / n),
            "buffer/depth_mean": float(sum(depths) / nd),
        }


__all__ = [
    "KEY_ALGO",
    "problem_key",
    "BufferedTrajectory",
    "TrajectoryBuffer",
    "Exploration",
]
