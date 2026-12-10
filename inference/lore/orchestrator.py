"""midtrain_v3 meta-reasoning inference loop (new format).

One *layer* of the loop:

  1. **MR step** — the model takes stock of the frontier and proposes
     ``<direction>`` blocks. **Zero directions == termination**: it has decided no
     further exploration is worthwhile, so we break to the final-answer step.
  2. **E steps** — every proposed direction is executed (fan-out, concurrently);
     each returns a ``<summary>`` that becomes one Exploration of this layer.
  3. The layer is appended to the frontier and the loop continues, until
     termination or ``max_layers``.

**Final-answer step** — a SEPARATE call with the FA trigger over the full
frontier; its post-``</think>`` body is the solution. Unlike the old scaffold,
the terminating MR step does NOT itself contain the answer: deciding to stop and
writing the solution are split into two steps (matching the v3 SFT data).

Custom tags (``<direction>``/``<summary>`` and closers) are special tokens, so
every generation runs with ``skip_special_tokens=False`` — otherwise vLLM strips
the tags from the decoded text and parsing fails.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from vllm import SamplingParams

from ..engine import AsyncVLLM
from .e_backends import LocalEBackend, RemoteEBackend
from .parsers import extract_directions, extract_summary, split_fa_attribution, split_think
from . import prompts as _v3_prompts
from .prompts import (
    E_TRIGGER, FA_TRIGGER, MR_TRIGGER, Exploration,
    render_frontier, render_user_e, render_user_fa, render_user_mr,
)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class SamplingCfg:
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 8192
    # Per-token top-K logprobs to request (None = don't). Only set for roles
    # whose generation entropy we measure (MR/FA); leave None to keep vLLM fast.
    logprobs: int | None = None

    def to_params(self, seed: int | None = None) -> SamplingParams:
        kw = dict(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            # CRITICAL: keep <direction>/<summary>/<think> special tokens in the
            # decoded text so the parsers can see them.
            skip_special_tokens=False,
        )
        if self.logprobs is not None:
            kw["logprobs"] = self.logprobs
        if seed is not None:
            kw["seed"] = seed
        return SamplingParams(**kw)


@dataclass
class InferenceConfig:
    max_layers: int = 6
    # Fan-out cap: how many of the MR's proposed directions to execute per layer.
    # 0 (or None) = execute all proposed (faithful to the multi-exploration-per-
    # layer training frontier).
    max_directions_per_layer: int = 0
    # If max_layers is reached without the model terminating, still run the FA
    # step on the accumulated frontier.
    force_final_on_cap: bool = True
    # Emit the final-answer step at all. Set False to collect exploration
    # trajectories only (force FA later at chosen depths from the saved frontier).
    emit_final_answer: bool = True
    # Optionally also emit FA at these intermediate layer-depths (for eval curves,
    # e.g. (2, 4, 6)). The full completed depth is always included.
    final_eval_layers: tuple[int, ...] | None = None
    n_samples_per_problem: int = 1
    max_concurrency: int | None = None
    # Optional guard for unusually long exploration trajectories. Once this
    # budget expires, solve from the last fully completed frontier.
    max_exploration_wall_s: float | None = None
    seed: int = 0
    keep_raw: bool = True
    # Measure per-token generation entropy for MR + FA steps from the top-K
    # logprobs (0 = off, the default; existing eval paths are untouched). When
    # >0, MR/FA are generated via ``engine.generate_full`` with logprobs=K and
    # each step's StepRecord.entropy is populated. E steps are never measured
    # (they stay on the fast text-only backend path).
    capture_entropy: int = 0
    # Prompt layer. Defaults to inference.lore.prompts; set to
    # inference.lore.prompts_base to evaluate an untrained base model.
    # Must expose MR/E/FA_TRIGGER, Exploration, render_frontier and
    # render_user_{mr,e,fa}.
    prompts: Any = _v3_prompts
    # Prompt layer for the E role only. None = use `prompts`. Set this when the
    # E helper uses a different prompt template from the policy.
    e_prompts: Any = None
    # Extra instruction appended to the FA turn ONLY (the final-answer trigger),
    # never to MR/E. Empty by default so every existing eval is untouched. Used
    # by answer-benches (ArxivMath, FrontierScience Olympiad) to request a
    # \boxed{} final answer at the FA step without leaking a "box your answer"
    # instruction into the problem text, which would otherwise collapse E exploration.
    fa_suffix: str = ""
    mr_sampling: SamplingCfg = field(default_factory=lambda: SamplingCfg(max_tokens=8192))
    e_sampling: SamplingCfg = field(default_factory=lambda: SamplingCfg(max_tokens=12288))
    final_sampling: SamplingCfg = field(default_factory=lambda: SamplingCfg(max_tokens=12288))


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class StepRecord:
    role: str            # "mr" | "e" | "fa"
    layer_idx: int       # 1-based; 0 for a depth-0 final
    direction_idx: int   # within-layer E index; -1 for mr/fa
    user: str | None
    raw: str | None
    wall_time_s: float
    direction: str | None = None   # for E: the direction explored
    summary_ok: bool | None = None  # for E: whether a <summary> parsed
    entropy: dict | None = None    # for mr/fa when capture_entropy>0 (see _entropy_stats)


@dataclass
class FinalEval:
    num_layers_used: int
    final_answer: str
    final_thinking: str | None = None
    final_raw: str | None = None
    wall_time_s: float = 0.0
    final_attribution: str | None = None
    attribution_status: str = "absent"
    format_fault: str | None = None


@dataclass
class Trajectory:
    problem_id: object
    sample_idx: int
    problem: str
    termination_reason: str       # "terminated" | "max_layers" | "no_summary"
    n_layers_completed: int
    frontier_text: str            # full frontier at termination
    terminate_rationale: str      # post-</think> of the terminating MR (why it stopped)
    finals: dict[int, FinalEval]  # keyed by num_layers_used
    steps: list[StepRecord]
    wall_time_s: float


# --------------------------------------------------------------------------- #
# Entropy of a generation, from the top-K logprobs vLLM returns per token.
# --------------------------------------------------------------------------- #
def _entropy_stats(out, temperature: float, topk: int) -> dict | None:
    """Per-token generation-entropy summary for one ``RequestOutput``.

    vLLM v1 (logprobs_mode="raw_logprobs", the default) returns the top-K
    logprobs computed from the RAW logits -- i.e. log p_1(token), the T=1
    distribution, BEFORE temperature/top-p (see vllm/v1/sample/sampler.py).
    From those we derive, per generated token, three quantities and return the
    SUMS over the step's tokens (so callers can pool exactly):

      * ``HT_cond_sum``  entropy of the actual sampling distribution at
        temperature ``temperature``, i.e. softmax(log p_1 / T) restricted to
        the top-K (re-tempering the raw logprobs by T). This is the honest
        "policy entropy at temperature T" -- the headline metric.
      * ``H1_cond_sum``  entropy of the renormalised top-K RAW (T=1) dist --
        temperature-free, so its variation across a sweep isolates the fact
        that a different T visits different states (state-shift, not tempering).
        Equals HT_cond at T=1 by construction.
      * ``surprisal_sum``  sum of -log p_1(sampled token): EXACT (no top-K
        truncation). Its mean is the cross-entropy H(p_T, p_1); at T=1 it is an
        exact anchor for the true per-token entropy.
      * ``tail_sum``  sum of (1 - top-K mass) under p_1: how much probability
        the top-K misses (truncation severity; small => the *_cond values are
        tight). ``finish_reason`` flags a length-truncated step.

    Entropies are in NATS. Returns None if no logprobs were captured.
    """
    import numpy as np
    o = out.outputs[0]
    lps = o.logprobs
    if lps is None:
        return None
    samp_ids = list(o.token_ids)
    # Per-position (token_ids, logprobs) as plain lists, from either the
    # FlatLogprobs container (fast flat arrays) or a list[dict[int, Logprob]].
    if hasattr(lps, "start_indices") and hasattr(lps, "logprobs"):
        si, ei = lps.start_indices, lps.end_indices
        ftok, flp = lps.token_ids, lps.logprobs
        npos = len(si)
        rows = [(ftok[si[p]:ei[p]], flp[si[p]:ei[p]]) for p in range(npos)]
    else:
        npos = len(lps)
        rows = []
        for d in lps:
            if d:
                rows.append((list(d.keys()), [v.logprob for v in d.values()]))
            else:
                rows.append(([], []))
    if npos == 0:
        return None
    width = topk + 1  # a position may carry the sampled token on top of top-K
    L = np.full((npos, width), -np.inf, dtype=np.float64)
    samp_lp = np.full(npos, np.nan, dtype=np.float64)
    for p, (tids, lpv) in enumerate(rows):
        if not lpv:
            continue
        k = min(len(lpv), width)
        L[p, :k] = lpv[:k]
        sid = samp_ids[p] if p < len(samp_ids) else None
        if sid is not None:
            try:
                samp_lp[p] = lpv[tids.index(sid)]
            except ValueError:
                samp_lp[p] = max(lpv)
        else:
            samp_lp[p] = max(lpv)
    valid = np.isfinite(L).any(axis=1)
    L = L[valid]
    samp_lp = samp_lp[valid]
    n = int(L.shape[0])
    if n == 0:
        return None
    finite = np.isfinite(L)
    with np.errstate(divide="ignore", invalid="ignore"):
        # RAW (T=1) top-K distribution, renormalised over the captured support.
        P = np.where(finite, np.exp(L), 0.0)
        mass = P.sum(axis=1)
        tail = np.clip(1.0 - mass, 0.0, 1.0)
        R = P / mass[:, None]
        H1 = -np.where(R > 0, R * np.log(R), 0.0).sum(axis=1)
        # Tempered (T): softmax(log p_1 / T) over the captured support.
        LT = np.where(finite, L / max(temperature, 1e-6), -np.inf)
        mx = LT.max(axis=1, keepdims=True)
        W = np.where(finite, np.exp(LT - mx), 0.0)
        Z = W.sum(axis=1, keepdims=True)
        Q = W / Z
        logQ = np.where(finite, LT - mx - np.log(Z), 0.0)
        HT = -(Q * logQ).sum(axis=1)
    surp = -samp_lp
    surp = np.where(np.isfinite(surp), surp, 0.0)
    return {
        "n": n,
        "topk": int(topk),
        "temperature": float(temperature),
        "finish_reason": getattr(o, "finish_reason", None),
        "HT_cond_sum": float(HT.sum()),
        "H1_cond_sum": float(H1.sum()),
        "surprisal_sum": float(surp.sum()),
        "tail_sum": float(tail.sum()),
        "HT_cond_mean": float(HT.mean()),
        "H1_cond_mean": float(H1.mean()),
        "surprisal_mean": float(surp.mean()),
        "tail_mean": float(tail.mean()),
    }


# --------------------------------------------------------------------------- #
# Single steps
# --------------------------------------------------------------------------- #
async def _run_e(backend, problem: str, frontier_text: str, direction: str,
                 d_idx: int, layer_i: int, cfg: InferenceConfig,
                 seed: int | None) -> tuple[StepRecord, Exploration | None]:
    _ep = cfg.e_prompts or cfg.prompts
    user = _ep.render_user_e(problem, frontier_text, direction, _ep.E_TRIGGER)
    t0 = time.perf_counter()
    # ``backend`` routes this E call: the shared policy engine, a separate
    # in-process E engine, a served endpoint, or a router fanning across several
    # (least-outstanding / weighted / round-robin). See e_backends.py.
    raw = await backend.run_e(user, cfg.e_sampling, seed)
    dt = time.perf_counter() - t0
    # Strip THIS corpus's detailed-summary label ("Step N:" on v3, "Layer N:" on
    # v4). The frontier renders the bare detailed text after "Found:", so a
    # label left in here would put text in the frontier that training never had.
    parsed = extract_summary(raw, label_re=getattr(_ep, "SUMMARY_LABEL_RE", None))
    exp = None
    if parsed is not None:
        exp = cfg.prompts.Exploration(
            direction_text=direction,
            detailed=parsed["detailed"],
            rationale=parsed["rationale"],
            core_result=parsed["core_result"],
            direction_idx=d_idx,
        )
    rec = StepRecord(
        role="e", layer_idx=layer_i, direction_idx=d_idx,
        user=user if cfg.keep_raw else None,
        raw=raw if cfg.keep_raw else None,
        wall_time_s=dt, direction=direction, summary_ok=parsed is not None,
    )
    return rec, exp


async def _run_fa(engine: AsyncVLLM, problem: str, layers: list[list[Exploration]],
                  num_layers_used: int, cfg: InferenceConfig,
                  seed: int | None, frontier_text: str | None = None) -> tuple[StepRecord, FinalEval]:
    if frontier_text is None:
        frontier_text = cfg.prompts.render_frontier(layers[:num_layers_used])
    fa_trigger = cfg.prompts.FA_TRIGGER
    if cfg.fa_suffix:
        fa_trigger = f"{fa_trigger}\n\n{cfg.fa_suffix}"
    user = cfg.prompts.render_user_fa(problem, frontier_text, fa_trigger)
    prompt = engine.format_chat([{"role": "user", "content": user}])
    t0 = time.perf_counter()
    ent = None
    if cfg.capture_entropy and cfg.capture_entropy > 0:
        out = await engine.generate_full(prompt, cfg.final_sampling.to_params(seed=seed))
        raw = out.outputs[0].text
        ent = _entropy_stats(out, cfg.final_sampling.temperature, cfg.capture_entropy)
    else:
        raw = await engine.generate(prompt, cfg.final_sampling.to_params(seed=seed))
    dt = time.perf_counter() - t0
    thinking, post_think_text = split_think(raw)
    attribution, answer, attribution_status = split_fa_attribution(post_think_text)
    fault = None
    rec = StepRecord(
        role="fa", layer_idx=num_layers_used, direction_idx=-1,
        user=user if cfg.keep_raw else None,
        raw=raw if cfg.keep_raw else None, wall_time_s=dt, entropy=ent,
    )
    fe = FinalEval(
        num_layers_used=num_layers_used,
        final_answer=answer,
        final_thinking=thinking if cfg.keep_raw else None,
        final_raw=raw if cfg.keep_raw else None,
        wall_time_s=dt,
        final_attribution=attribution,
        attribution_status=attribution_status,
        format_fault=fault,
    )
    return rec, fe


# --------------------------------------------------------------------------- #
# One trajectory
# --------------------------------------------------------------------------- #
def _seed(base: int | None, *parts: int) -> int | None:
    if base is None:
        return None
    s = base
    for p in parts:
        s = (s * 1000003 + p) & 0x7FFFFFFF
    return s


def _resolve_e_backend(engine, e_engine=None, e_remote=None, e_backend=None):
    """Pick the E backend: explicit ``e_backend`` (e.g. a router) > served
    (``e_remote``) > separate in-process (``e_engine``) > share the policy engine."""
    if e_backend is not None:
        return e_backend
    if e_remote is not None:
        return RemoteEBackend(e_remote)
    return LocalEBackend(e_engine if e_engine is not None else engine)


async def run_problem(engine: AsyncVLLM, problem: str, problem_id, sample_idx: int,
                      cfg: InferenceConfig, e_engine: AsyncVLLM | None = None,
                      e_remote=None, e_backend=None,
                      init_layers: list[list[Exploration]] | None = None,
                      init_steps: list[StepRecord] | None = None,
                      fa_engine=None) -> Trajectory:
    t_start = time.perf_counter()
    # MR + FA run on `engine` (the policy). E runs on `e_backend` — a
    # separate model / served endpoint / router when supplied, else it shares the
    # policy engine (single-model behaviour, unchanged). ``fa_engine``, when given,
    # takes the FA turn instead (a role-ablation checkpoint whose FA, or MR, was
    # trained on a different model than the other role: e_backends.RemoteRoleEngine).
    fa_engine = engine if fa_engine is None else fa_engine
    e_backend = _resolve_e_backend(engine, e_engine, e_remote, e_backend)
    # ``init_layers`` seeds the frontier when RESUMING/EXTENDING an existing
    # trajectory (see run_extend_batch / reconstruct_layers): the loop then starts
    # at the next layer instead of layer 1. ``init_steps`` carries the prior step
    # log (MR/E only; the old terminal FA is dropped and re-emitted at the new
    # depth). Empty = a fresh run (unchanged single-shot behaviour).
    layers: list[list[Exploration]] = [list(l) for l in init_layers] if init_layers else []
    steps: list[StepRecord] = list(init_steps) if init_steps else []

    termination_reason = "max_layers"
    terminate_rationale = ""
    explore_deadline = (
        t_start + cfg.max_exploration_wall_s
        if cfg.max_exploration_wall_s and cfg.max_exploration_wall_s > 0 else None
    )

    async def within_exploration_budget(awaitable):
        if explore_deadline is None:
            return await awaitable
        remaining = explore_deadline - time.perf_counter()
        if remaining <= 0:
            if asyncio.iscoroutine(awaitable):
                awaitable.close()
            elif isinstance(awaitable, asyncio.Future):
                awaitable.cancel()
            raise asyncio.TimeoutError
        return await asyncio.wait_for(awaitable, timeout=remaining)

    for layer_i in range(len(layers) + 1, cfg.max_layers + 1):
        if explore_deadline is not None and time.perf_counter() >= explore_deadline:
            termination_reason = "exploration_walltime_cap"
            break
        frontier_text = cfg.prompts.render_frontier(layers)
        # --- Orchestrator step ---
        mr_user = cfg.prompts.render_user_mr(problem, frontier_text, cfg.prompts.MR_TRIGGER)
        mr_prompt = engine.format_chat([{"role": "user", "content": mr_user}])
        t0 = time.perf_counter()
        mr_ent = None
        mr_params = cfg.mr_sampling.to_params(seed=_seed(cfg.seed, sample_idx, layer_i, 0))
        try:
            if cfg.capture_entropy and cfg.capture_entropy > 0:
                mr_out = await within_exploration_budget(engine.generate_full(mr_prompt, mr_params))
                mr_raw = mr_out.outputs[0].text
                mr_ent = _entropy_stats(mr_out, cfg.mr_sampling.temperature, cfg.capture_entropy)
            else:
                mr_raw = await within_exploration_budget(engine.generate(mr_prompt, mr_params))
        except asyncio.TimeoutError:
            termination_reason = "exploration_walltime_cap"
            break
        steps.append(StepRecord(
            role="mr", layer_idx=layer_i, direction_idx=-1,
            user=mr_user if cfg.keep_raw else None,
            raw=mr_raw if cfg.keep_raw else None,
            wall_time_s=time.perf_counter() - t0, entropy=mr_ent))

        directions = extract_directions(mr_raw)
        if not directions:
            _, terminate_rationale = split_think(mr_raw)
            termination_reason = "terminated" if "</think>" in mr_raw else "mr_truncated"
            break

        if cfg.max_directions_per_layer and cfg.max_directions_per_layer > 0:
            directions = directions[: cfg.max_directions_per_layer]

        # --- Executor steps (parallel fan-out) ---
        _ep = cfg.e_prompts or cfg.prompts
        e_frontier_text = frontier_text if _ep is cfg.prompts else _ep.render_frontier(layers)
        try:
            e_out = await within_exploration_budget(asyncio.gather(*[
                _run_e(e_backend, problem, e_frontier_text, d, d_idx, layer_i, cfg,
                       _seed(cfg.seed, sample_idx, layer_i, d_idx + 1))
                for d_idx, d in enumerate(directions)
            ]))
        except asyncio.TimeoutError:
            termination_reason = "exploration_walltime_cap"
            break
        layer_exps: list[Exploration] = []
        for rec, exp in e_out:
            steps.append(rec)
            if exp is not None:
                layer_exps.append(exp)

        if not layer_exps:
            termination_reason = "no_summary"
            break
        layers.append(layer_exps)

    final_frontier = cfg.prompts.render_frontier(layers)

    # --- Final-answer step(s) ---
    n_done = len(layers)
    if not cfg.emit_final_answer:
        target_list = []
    elif termination_reason == "max_layers" and not cfg.force_final_on_cap:
        target_list = []
    else:
        targets = {n_done}
        if cfg.final_eval_layers:
            targets |= {i for i in cfg.final_eval_layers if 0 <= i <= n_done}
        target_list = sorted(targets)

    fa_out = await asyncio.gather(*[
        _run_fa(fa_engine, problem, layers, i, cfg, _seed(cfg.seed, sample_idx, 999, i), None)
        for i in target_list
    ])
    finals: dict[int, FinalEval] = {}
    for rec, fe in fa_out:
        steps.append(rec)
        finals[fe.num_layers_used] = fe

    return Trajectory(
        problem_id=problem_id,
        sample_idx=sample_idx,
        problem=problem,
        termination_reason=termination_reason,
        n_layers_completed=n_done,
        frontier_text=final_frontier,
        terminate_rationale=terminate_rationale,
        finals=finals,
        steps=steps,
        wall_time_s=time.perf_counter() - t_start,
    )


# --------------------------------------------------------------------------- #
# Batch runner
# --------------------------------------------------------------------------- #
async def run_batch(engine: AsyncVLLM, problems: list[dict], cfg: InferenceConfig,
                    on_progress=None, e_engine: AsyncVLLM | None = None,
                    e_remote=None, e_backend=None,
                    skip_keys: set[tuple[object, int]] | None = None,
                    fa_engine=None):
    """Async-generator: dispatch all (problem, sample) jobs concurrently and yield
    each ``Trajectory`` as it finishes. ``max_concurrency`` bounds in-flight jobs.

    E routing (MR/FA stay on ``engine``): pass ``e_backend`` (e.g. a
    ``RouterEBackend`` fanning across a local E engine + a remote endpoint), or the
    shortcuts ``e_engine`` (separate in-process model) / ``e_remote`` (served).
    Leave all ``None`` for single-model behaviour. ``fa_engine`` moves the FA turn
    off ``engine`` (see ``run_problem``).
    """
    sem = asyncio.Semaphore(cfg.max_concurrency) if cfg.max_concurrency else None
    # Resolve the E backend ONCE so a router's in-flight counters are shared
    # across every concurrent problem — that shared state is what lets
    # least-outstanding actually balance the fleet.
    e_backend = _resolve_e_backend(engine, e_engine, e_remote, e_backend)

    async def _one(p: dict, sample_idx: int) -> Trajectory:
        pid = p.get("id") or p.get("row_id") or p.get("problem_id")
        if sem is None:
            return await run_problem(engine, p["problem"], pid, sample_idx, cfg,
                                     e_backend=e_backend, fa_engine=fa_engine)
        async with sem:
            return await run_problem(engine, p["problem"], pid, sample_idx, cfg,
                                     e_backend=e_backend, fa_engine=fa_engine)

    tasks = [
        asyncio.create_task(_one(p, s))
        for p in problems
        for s in p.get("_sample_indices", range(cfg.n_samples_per_problem))
        if ((p.get("id") or p.get("row_id") or p.get("problem_id"), s)
            not in (skip_keys or ()))
    ]
    total = len(tasks)
    done = 0
    for fut in asyncio.as_completed(tasks):
        traj = await fut
        done += 1
        if on_progress is not None:
            on_progress(done, total, traj)
        yield traj


# --------------------------------------------------------------------------- #
# Resume / extend: continue an existing rollout to a deeper max_layers
# --------------------------------------------------------------------------- #
def reconstruct_layers(steps: list[dict], prompts: Any = None) -> list[list[Exploration]]:
    """Rebuild the layered frontier (``list[list[Exploration]]``) from a saved
    trajectory's ``steps``, by re-parsing each successful E step's ``<summary>``.

    Reproduces exactly the ``layers`` the orchestrator built at rollout time:
    E steps are grouped by ``layer_idx`` and ordered by ``direction_idx``, keeping
    only those whose raw parsed a summary (``exp is not None`` at rollout time).
    Requires the rollout was written with ``keep_raw=True`` (E steps carry ``raw``);
    verified byte-exact against the saved ``frontier_text``.

    ``prompts`` is the prompt module the trajectory was generated with (defaults
    to ``inference.lore.prompts``) — it supplies the E summary label to strip.
    """
    label_re = getattr(prompts or _v3_prompts, "SUMMARY_LABEL_RE", None)
    by_layer: dict[int, list[tuple[int, Exploration]]] = {}
    for s in steps:
        if s.get("role") != "e":
            continue
        parsed = extract_summary(s.get("raw") or "", label_re=label_re)
        if parsed is None:
            continue  # summary failed to parse -> contributed nothing to the frontier
        by_layer.setdefault(s.get("layer_idx", 0), []).append((
            s.get("direction_idx", 0),
            Exploration(direction_text=s.get("direction") or "",
                        detailed=parsed["detailed"], rationale=parsed["rationale"],
                        core_result=parsed["core_result"],
                        direction_idx=s.get("direction_idx")),
        ))
    layers: list[list[Exploration]] = []
    for li in sorted(by_layer):
        layers.append([e for _, e in sorted(by_layer[li], key=lambda x: x[0])])
    return layers


def reconstruct_steps(steps: list[dict]) -> list[StepRecord]:
    """Rebuild the prior MR/E ``StepRecord`` log from a saved trajectory's steps.

    Drops old ``fa`` steps: on extend, the terminal final-answer is superseded and
    re-emitted at the new depth, so keeping the old one would leave a stale FA in
    the middle of the log.
    """
    out: list[StepRecord] = []
    for s in steps:
        if s.get("role") == "fa":
            continue
        out.append(StepRecord(
            role=s.get("role"), layer_idx=s.get("layer_idx", 0),
            direction_idx=s.get("direction_idx", -1),
            user=s.get("user"), raw=s.get("raw"),
            wall_time_s=s.get("wall_time_s", 0.0),
            direction=s.get("direction"), summary_ok=s.get("summary_ok")))
    return out


async def run_extend_batch(engine: AsyncVLLM, rows: list[dict], cfg: InferenceConfig,
                           on_progress=None, e_engine: AsyncVLLM | None = None,
                           e_remote=None, e_backend=None, fa_engine=None):
    """Async-generator: EXTEND each saved trajectory in ``rows`` by continuing its
    MR/E loop from its reconstructed frontier up to ``cfg.max_layers`` (the NEW,
    deeper cap), then re-running the final-answer step at the new depth.

    Callers should pass only the records that SHOULD be continued (e.g. those with
    ``termination_reason == "max_layers"``); genuinely-terminated records must be
    left untouched (they already decided to stop). ``cfg.max_layers`` must be the
    new target depth. MR/FA run on ``engine``; E on ``e_backend`` (same routing as
    ``run_batch``). Yields one extended ``Trajectory`` per row as it finishes.
    """
    sem = asyncio.Semaphore(cfg.max_concurrency) if cfg.max_concurrency else None
    e_backend = _resolve_e_backend(engine, e_engine, e_remote, e_backend)

    async def _one(row: dict) -> Trajectory:
        pid = row.get("problem_id") or row.get("id") or row.get("row_id")
        si = int(row.get("sample_idx", 0))
        saved_steps = row.get("steps") or []
        init_layers = reconstruct_layers(saved_steps, cfg.e_prompts or cfg.prompts)
        init_steps = reconstruct_steps(saved_steps)
        run = lambda: run_problem(  # noqa: E731
            engine, row.get("problem", ""), pid, si, cfg, e_backend=e_backend,
            init_layers=init_layers, init_steps=init_steps, fa_engine=fa_engine)
        if sem is None:
            return await run()
        async with sem:
            return await run()

    tasks = [asyncio.create_task(_one(r)) for r in rows]
    total = len(tasks)
    done = 0
    for fut in asyncio.as_completed(tasks):
        traj = await fut
        done += 1
        if on_progress is not None:
            on_progress(done, total, traj)
        yield traj


__all__ = [
    "SamplingCfg", "InferenceConfig", "StepRecord", "FinalEval", "Trajectory",
    "run_problem", "run_batch", "run_extend_batch",
    "reconstruct_layers", "reconstruct_steps",
]
