"""Shared branch rollout and credit assignment for the MR/E scaffolds.

The LOrE subclasses add layered exploration, FA, reward contracts and
history. A policy runtime provides tokenization and generation; E and judges
stay scaffold-owned. Branches run concurrently, and group-relative advantages
are computed once per live branch then broadcast unchanged to its trained rows.
There is no division by the number of rows. Backends own batching, optimization,
weight publication and staleness filtering; see backends/README.md.

The lazy verl entry-point wrappers preserve existing manager paths and tests.
Miles consumes _prepare_rows directly and never imports the verl adapter.
"""
from __future__ import annotations

import asyncio
import logging
import os
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import numpy as np

from training.meta_reason_rl.judge import CorrectnessJudge
from training.meta_reason_rl.backends.runtime import GenerationVersion, PolicyRuntime

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("LORE_LOGGING_LEVEL", "WARN"))


class NoTrainableRows(RuntimeError):
    """A rollout produced no row to train on (every branch dropped, or none generated a
    trained turn). A RuntimeError subclass so existing handlers still see it; named so a
    caller can tell it apart from a real failure. Raised out of a fully-async rollout
    coroutine it ends the job with exit status 0."""


@dataclass
class _Branch:
    idx: int
    problem: str
    rubric: str
    reference: str
    uid: Any
    # per MR step: (prompt_ids, response_ids, response_logprobs|None)
    steps: list[tuple[list[int], list[int], list[float] | None]] = field(default_factory=list)
    # per MR step, aligned with `steps`: (min_global_steps, max_global_steps) weight
    # version span under which the step's tokens were generated. Only populated in
    # the fully-async (Mode 4) path; None in colocate. Used for staleness tracking.
    step_versions: list[tuple[int | None, int | None]] = field(default_factory=list)
    # per E step (mr_e mode only): (prompt_ids, response_ids, response_logprobs|None) — trained.
    e_steps: list[tuple[list[int], list[int], list[float] | None]] = field(default_factory=list)
    e_step_versions: list[tuple[int | None, int | None]] = field(default_factory=list)
    termination: str = "completed"
    terminal_answer: str | None = None
    reward: float = 0.0          # final shaped training reward (length/format included)
    judge_reward: float = 0.0    # RAW judge correctness in [0,1] (unshaped); used for val
    # Explicit shaping bookkeeping. Keeping this separate from ``judge_reward - reward``
    # matters because v3 format-broken branches receive an absolute format reward;
    # that adjustment must affect reward_mean without masquerading as a length penalty.
    length_penalty: float = 0.0
    # dropped branches (e.g. E produced no <summary>) emit NO training rows and
    # are excluded from the GRPO group mean/std — they neither train nor bias.
    dropped: bool = False
    # set when the branch is dropped specifically because one of its rows has a
    # prompt longer than train_prompt_len (we drop rather than head-truncate, since
    # truncating a prompt makes the row off-policy — rollout_log_probs were computed
    # on the FULL prompt). Tracked separately so the drop is visible in metrics.
    dropped_overlong: bool = False
    # debug dump (only populated for sampled branches; see _dump_k)
    record: bool = False
    trace: list[dict] = field(default_factory=list)
    judge_content: str = ""
    # generation-length diagnostics (token counts), collected for ALL branches
    mr_step_lens: list[int] = field(default_factory=list)       # non-terminal MR (emitted directions)
    terminal_mr_len: int | None = None                          # terminal MR (no directions)
    terminal_mr_text: str | None = None                         # full decoded terminal MR response
    e_step_lens: list[int] = field(default_factory=list)
    summary_lens: list[int] = field(default_factory=list)       # tokens between <summary>..</summary>
    direction_lens: list[int] = field(default_factory=list)     # tokens per emitted direction
    num_directions: list[int] = field(default_factory=list)     # per non-terminal MR step
    # E generations that hit (or came within a token of) e_max_tokens -- i.e. the
    # executor ran out of budget. Counted per E step; e_n_steps is the denominator.
    e_n_truncated: int = 0
    e_n_steps: int = 0
    # Per-branch wall-clock accounting, to answer "MR/FA-bound or E-bound?" directly
    # rather than by inference. A branch's phases are sequential (MR -> E fan-out ->
    # ... -> FA), so these sum to ~its critical path: t_local is time the branch
    # spent in its OWN local MR+FA generation (which contends for the rollout GPU),
    # t_e is wall-clock waited on the remote E fan-out (concurrent within a layer,
    # so ~one E latency per layer). Aggregated over branches, t_e / (t_local + t_e)
    # is the fraction of branch time that is E, and its complement is MR/FA.
    t_local_s: float = 0.0
    t_e_s: float = 0.0


def _obj_array(items: list) -> np.ndarray:
    arr = np.empty(len(items), dtype=object)
    for i, it in enumerate(items):
        arr[i] = it
    return arr


def _problem_from_raw_prompt(raw_prompt: Any) -> str:
    parts = [m.get("content") for m in raw_prompt
             if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
    return "\n\n".join(parts) if parts else ""


class MetaReasoningFlatManager:
    """Per-branch-async per-step MR rollout manager."""

    def __init__(self, config, llm_client=None, teacher_client=None,
                 reward_loop_worker_handles=None, *, runtime: "PolicyRuntime | None" = None):
        # The runtime supplies policy generation/tokenization only. E and judges
        # remain scaffold-owned.
        if runtime is None:
            raise ValueError("PolicyRuntime instance is required (use Miles backend)")
        self.runtime = runtime
        self.config = config
        self.tokenizer = runtime.tokenizer
        self.llm_client = runtime
        self.rollout_config = config.actor_rollout_ref.rollout
        self.model_config = config.actor_rollout_ref.model
        self.teacher_client = teacher_client
        self.reward_loop_worker_handles = None
        self.act_kwargs = dict(self.config.data.get("apply_chat_template_kwargs", {}) or {})

        ro = self.config.actor_rollout_ref.rollout
        self.prompt_length = int(ro.prompt_length)
        self.response_length = int(ro.response_length)
        self._base_sp = dict(
            temperature=float(ro.temperature),
            top_p=float(ro.top_p),
            top_k=int(ro.top_k),
            logprobs=bool(ro.get("calculate_log_probs", False)),
        )

        mr = self.config.get("meta_reasoning", {}) or {}
        self.max_steps = int(mr.get("max_steps", 4))
        self.direction_picker = str(mr.get("direction_picker", "first")).lower()

        # --- guards for unimplemented features (remove each as it's implemented) ---
        # (1a) Only "first" direction-picking is wired (we always take dirs[0]).
        if self.direction_picker != "first":
            raise NotImplementedError(
                f"direction_picker={self.direction_picker!r} is not implemented yet — only 'first' "
                "is supported. Remove this guard in flat_rollout.py once you wire up other strategies."
            )
        # (1b) Which steps become training rows.
        # "mr": train MR steps only, drop no-summary branches (original behavior).
        # "mr_e": train MR *and* E steps; no-summary/overlong branches are KEPT (their
        # failed E step trains at reward 0). E rows pad to e_max_tokens.
        self.train_on = str(mr.get("train_on", "mr")).lower()
        if self.train_on not in ("mr", "mr_e"):
            raise NotImplementedError(
                f"train_on={self.train_on!r} not supported — use 'mr' (MR-only) or 'mr_e' (MR+E)."
            )
        # (2) Mode 4 (fully-async, partial rollout) IS supported via
        # generate_sequences_single (per-group streaming) + the actor-side patches in
        # async_patches.py. Partial-rollout resume is handled inside the fully-async
        # llm_client (llm_server.py), transparent to this manager. No guard needed.

        self.mr_trigger = mr.get("mr_trigger", "")
        self.e_trigger = mr.get("e_trigger", "")
        self.mr_max_tokens = int(mr.get("mr_max_tokens", 8192))
        self.e_max_tokens = int(mr.get("e_max_tokens", 8192))
        # Row padding width = the MAX generation cap over every role that becomes a
        # trained row, so _pad_rows NEVER truncates a trained response (a row generated
        # under cap C has <= C tokens, and width >= C). mr: just MR rows (mr_max_tokens).
        # mr_e: E rows too (e_max_tokens). The v3 manager extends this max() with
        # fa_max_tokens for the FA row. This padding is COMPUTE-free: verl's
        # _update_actor strips it (left_right_2_no_padding) and the engine processes
        # each row at its native length (micro_batch=1, NO_PADDING), so a short MR row
        # never pays the wide width — only host DataProto size grows. See
        # FA_TRUNCATION_ISSUE.md for why truncating a trained row is harmful.
        trained_caps = [self.mr_max_tokens]
        if self.train_on == "mr_e":
            trained_caps.append(self.e_max_tokens)
        self.train_resp_len = max(trained_caps)
        # Training-row prompt pad width. Constructed prompts (problem + accumulated
        # history + direction) GROW with step depth and — for E rows especially —
        # can exceed rollout.prompt_length. We NEVER head-truncate a prompt (that would
        # make the row off-policy: rollout_log_probs were computed on the FULL prompt);
        # instead, a branch with any row whose prompt exceeds this width is DROPPED in
        # _assemble_rows (tracked via flat_rollout/dropped_overlong_frac). Set this
        # large enough that drops are rare. mr_e needs more headroom (E prompt = MR
        # context + the direction). Default doubles rollout.prompt_length as headroom.
        self.train_prompt_len = int(mr.get("train_prompt_len", 2 * self.prompt_length))
        # Disabled by default. Set short_penalty > 0 (for example 0.5) to enable
        # dynamic short-trajectory shaping with the depth + judge-score gates below.
        self.short_penalty = float(mr.get("short_penalty", 0.0))
        self.short_penalty_max_steps = int(mr.get("short_penalty_max_steps", 2))
        # Dynamic short-trajectory shaping: only penalize a short answer when its RAW
        # judge score is below this threshold. A threshold of 1.0 exempts full-credit
        # answers while still encouraging longer reasoning on every imperfect answer.
        # The comparison is deliberately strict (<), so a score exactly at the
        # threshold is not penalized. Set <= 0 to disable the gate independently of
        # ``short_penalty`` (whose value can also be set to 0 to disable shaping).
        self.short_penalty_judge_reward_threshold = float(
            mr.get("short_penalty_judge_reward_threshold", 1.0)
        )
        # Dr. GRPO-style option: advantage = reward - group_mean, WITHOUT the
        # /(std+eps) rescale (which over-weights low-spread groups and amplifies
        # judge noise when partial credit compresses spread). Default keeps the
        # historical z-scored advantage.
        self.adv_drop_std = bool(mr.get("adv_drop_std", False))

        rk = self.config.reward.get("reward_kwargs", {}) or {}
        # Dry-run switch for the flat manager: a seeded dummy judge (no endpoint), plus
        # — in the v3 manager — canned MR/E/FA generation (no engine). Canonical key is
        # meta_reasoning.use_dummy; we FALL BACK to the legacy reward.reward_kwargs.
        # use_dummy when the meta_reasoning key is unset, so the older configs (which
        # only set the reward-path key, defaulted true) keep getting a dummy judge
        # instead of instantiating a real one against an empty endpoint. The v3 configs
        # set meta_reasoning.use_dummy explicitly (false), so the fallback never applies
        # there — a bare v3 run does REAL generation + REAL judge.
        self._use_dummy = bool(mr.get("use_dummy", rk.get("use_dummy", False)))
        self._dummy_seed = int(mr.get("dummy_seed", rk.get("dummy_seed", 0)))
        # JudgeClient requires a real endpoint_url; skip it in dummy mode.
        self._judge = None if self._use_dummy else CorrectnessJudge(rk.get("judge", {}))
        # Optional SEPARATE judge for validation: val is infrequent + small, so we can
        # afford a stronger/more-accurate API judge (e.g. GPT or Gemini) for cleaner
        # readings. Used only when meta_info["validate"] is set; training always uses
        # self._judge. Falls back to the train judge when no val_judge endpoint_url is
        # configured (current behaviour). Same OpenAI-compatible JudgeClient — works for
        # OpenAI and Gemini's OpenAI-compat endpoint; reasoning_effort (low/medium/high)
        # is passed top-level and honored by OpenAI reasoning models, gpt-oss, and
        # Gemini 2.5 (maps to thinking budget).
        _vj = rk.get("val_judge", {}) or {}
        _vj_url = str(_vj.get("endpoint_url") or "").strip()
        self._val_judge = (self._judge if (self._use_dummy or not _vj_url)
                           else CorrectnessJudge(_vj))
        # Fully-async: the rollouter runs ONE long-lived event loop with many
        # concurrent generate_sequences_single calls (+ validation) sharing this judge,
        # so generate_sequences must NOT close its session per-call. Colocate (fresh
        # loop per step) DOES close it. async_training present ⇒ fully-async path.
        self._persistent_judge = self.config.get("async_training") is not None
        # Fully-async: generate_sequences_single emits no batch-level metrics into the
        # trainer's logging (the async trainer only forwards fully_async/* meta_info,
        # and DataProto.concat drops per-group meta_info). So we keep a running window
        # of per-group flat-rollout stats here and expose rollout_metrics() (mean over
        # the window) for the rollouter to surface via get_statistics -> wandb. Window
        # ~ a few train batches of groups so the logged value is smooth + current.
        self._flat_stat_window: deque = deque(maxlen=128)

        # Debug dump: save a few full trajectories (MR/E text + judge output) per
        # step for offline inspection. dump_k=0 disables.
        self._dump_k = int(mr.get("dump_k", 4))
        # Durable audit mode: record every branch of every training group. Unlike
        # dump_k, this is not capped per parameter version. Files are gzip JSONL to
        # keep the full prompts/responses practical for long MR/FA trajectories.
        self._dump_all_rollouts = bool(mr.get("dump_all_rollouts", False))
        # Whole-group sample for within-group (sibling) analysis: this fraction of
        # training groups, chosen at creation from the group id, records every branch
        # and is written with its advantages to step_NNNNN_groups.jsonl.
        self._dump_full_group_frac = float(mr.get("dump_full_group_frac", 0.0) or 0.0)
        if not 0.0 <= self._dump_full_group_frac <= 1.0:
            raise ValueError("meta_reasoning.dump_full_group_frac must be in [0, 1]")
        # Monitoring-only direction judge on a sample of training rollouts.
        # groups, chosen by the same group-id hash as the full-group dumps (so dumped
        # groups are always judged). Below 1.0 every judge-based bonus must be zero:
        # otherwise only the sampled groups would be paid.
        self._shaping_judge_group_frac = float(mr.get("shaping_judge_group_frac", 1.0))
        if not 0.0 <= self._shaping_judge_group_frac <= 1.0:
            raise ValueError("meta_reasoning.shaping_judge_group_frac must be in [0, 1]")
        default_dump = os.path.join(
            "./outputs/rl_rollout_dumps",
            str(self.config.trainer.get("experiment_name", "run")),
        )
        self._dump_dir = str(mr.get("dump_dir") or default_dump)
        # Async (generate_sequences_single) dumps one group at a time, so we track the
        # first `dump_k` groups PER param version into an append-mode step file.
        self._dump_ver = -1
        self._dump_count = 0

    # ----- generation + tokenization helpers -----

    async def _tokenize(self, content: str) -> list[int]:
        return await self.runtime.tokenize(content, self.act_kwargs)

    async def _gen(self, prompt_ids: list[int], max_tokens: int, role: str | None = None):
        # Dry-run hook: a subclass may synthesize a format-correct completion instead
        # of calling the engine (flat_rollout_v3, under meta_reasoning.use_dummy).
        # ``role`` ("mr"/"e"/"fa") tells it which shape to emit. Returns None to fall
        # through to a real generation (the base manager always does, ignoring ``role``).
        dummy = self._dummy_generate(prompt_ids, max_tokens, role)
        if dummy is not None:
            return dummy
        sp = {**self._base_sp, "max_tokens": max_tokens}
        out = await self.llm_client.generate(
            request_id=uuid4().hex, prompt_ids=prompt_ids, sampling_params=sp)
        # Weight-version span (fully-async client only; empty/None in colocate). For a
        # partial rollout resumed across a sync, min < max. See llm_server.py.
        ef = getattr(out, "extra_fields", None) or {}
        version = GenerationVersion(ef.get("min_global_steps"), ef.get("max_global_steps"), ef.get("generation"))
        return out.token_ids, (out.log_probs if out.log_probs else None), version

    def _dummy_generate(self, prompt_ids: list[int], max_tokens: int, role: str | None):
        """Synthesize a fake completion for a dry-run, or None to generate for real.
        Base manager never fakes; flat_rollout_v3 overrides this when use_dummy is set."""
        return None

    def _ntok(self, text: str) -> int:
        """Token count of a text span (no special tokens) — for summary/direction
        length diagnostics."""
        if not text:
            return 0
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    # ----- one branch, fully async -----

    def _new_branch(self, *, idx, problem, rubric, reference, uid, record, **extra) -> _Branch:
        """Factory for a per-rollout branch object. Overridden by the v3 manager to
        return a ``_BranchV3`` (extra layered/FA bookkeeping) without duplicating the
        two entry-point construction sites. ``**extra`` carries optional v3-only
        fields (trajectory-buffer prefix); the base ignores them."""
        return _Branch(idx=idx, problem=problem, rubric=rubric,
                       reference=reference, uid=uid, record=record)

    def _branch_extra(self, ntb, b, problem, uid, validate, memo) -> dict:
        """Hook: per-row extra kwargs for ``_new_branch`` (e.g. a sampled trajectory
        prefix). Base returns nothing. The v3 manager overrides this to sample a
        buffer prefix ONCE per group (memoized by ``uid`` in ``memo``, shared across
        the group's n rows). ``memo`` is a fresh dict per ``generate_sequences`` call.
        """
        return {}

    def _writeback(self, branches, global_step: int) -> None:
        """Hook: after a group/batch completes, persist fresh trajectories back to a
        store. Base is a no-op; the v3 manager overrides it to refresh the trajectory
        buffer. Best-effort — must never raise into the rollout loop."""
        return None

    async def _run_branch_group(self, branches, judge):
        """A failed judge must abort its group, not leave orphan rollout tasks."""
        tasks = [asyncio.create_task(self._run_branch(br, judge)) for br in branches]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if not getattr(self, "_persistent_judge", False):
                clients = (judge, getattr(self, "_direction_judge", None),
                           getattr(self, "_ext_e", None))
                await asyncio.gather(*(c.aclose() for c in clients if c is not None), return_exceptions=True)
            raise

    async def _run_branch(self, br: _Branch, judge):
        raise NotImplementedError("Use MetaReasoningFlatManagerV3 / MetaReasoningFlatManagerV5")

    # ----- row building -----

    def _trained_mr_steps(self, br):
        """Indexed MR rows from ``br.steps`` that participate in this update.

        The base manager trains every generated MR row. Subclasses may narrow the
        selection for termination-specific credit assignment while leaving the full
        trajectory on the branch for dumps and diagnostics.
        """
        return list(enumerate(br.steps))

    def _trained_e_steps(self, br):
        """Indexed E rows that participate in this update."""
        if self.train_on != "mr_e":
            return []
        return list(enumerate(br.e_steps))

    def _branch_prompt_overlong(self, br) -> bool:
        """True if any row this branch would emit has a prompt > train_prompt_len.

        Checks exactly the rows selected by ``_trained_mr_steps`` and
        ``_trained_e_steps``. A v3 FA row lives in ``br.steps`` so it is covered
        automatically. We drop (not truncate) such a branch in ``_assemble_rows``
        — truncating a prompt head would make the row off-policy vs. its
        rollout_log_probs (computed on the full prompt)."""
        rows = [row for _s, row in self._trained_mr_steps(br)]
        rows.extend(row for _s, row in self._trained_e_steps(br))
        return any(len(p_ids) > self.train_prompt_len for p_ids, _r, _lp in rows)

    def _is_too_short(self, br) -> bool:
        """Whether a (live) branch earns the dynamic too-short penalty.

        Base: a natural-end branch with <= ``short_penalty_max_steps`` MR steps AND
        raw judge reward strictly below ``short_penalty_judge_reward_threshold``.
        The v3 manager overrides only the length/termination portion; it keeps the
        same judge-reward gate.
        """
        return (br.termination == "natural_end"
                and len(br.steps) <= self.short_penalty_max_steps
                and br.judge_reward < self.short_penalty_judge_reward_threshold)

    def _prepare_rows(self, branches) -> dict:
        """Engine-neutral credit assignment: branches → unpadded training rows.

        Advantages are computed over live branches, then broadcast unchanged to
        their generated rows. Backend adapters own tensor/sample serialization.
        The batch path groups many problems by uid; the single path passes one
        group (all branches share a uid)."""
        # Drop (don't truncate) any branch with a row whose prompt exceeds
        # train_prompt_len. Head-truncating a prompt would make the row off-policy
        # (rollout_log_probs were computed on the FULL prompt), so we drop the whole
        # branch — reusing the same `dropped` path as no-summary so GRPO grouping and
        # rows_per_branch stay correct. train_prompt_len should be set large enough
        # that this is rare; the metric below makes drops visible if it isn't.
        n_dropped_overlong = 0
        for br in branches:
            if br.dropped:
                continue
            if self._branch_prompt_overlong(br):
                br.dropped = True
                br.dropped_overlong = True
                n_dropped_overlong += 1

        # Dropped branches (e.g. no <summary>, or overlong prompt) train on nothing and
        # must not bias the GRPO group statistics — exclude them.
        live = [br for br in branches if not br.dropped]

        # rows_per_branch counts ALL trained rows (metrics/bookkeeping only — it is
        # deliberately NOT an advantage divisor, see the rm_scores comment below).
        # In mr_e the E rows count too.
        rows_per_branch = {
            br.idx: len(self._trained_mr_steps(br)) + len(self._trained_e_steps(br))
            for br in live
        }
        n_short = 0
        for br in live:
            # Assembly can be called more than once by diagnostics/tests. Undo any
            # previously applied length adjustment before re-evaluating the dynamic
            # gate so reward shaping is idempotent.
            prior_length_penalty = float(getattr(br, "length_penalty", 0.0))
            if prior_length_penalty:
                br.reward += prior_length_penalty
            br.length_penalty = 0.0
            # "Too short" keys off the MR step count specifically, so adding E rows in
            # mr_e doesn't change which branches are penalized. (Overridden by the v3
            # manager, which keys off completed-layer count and "terminated".) The
            # shared _is_too_short contract also requires a sub-threshold judge score.
            if self._is_too_short(br):
                br.reward -= self.short_penalty
                br.length_penalty = self.short_penalty
                n_short += 1

        # per-branch GRPO advantage grouped by problem uid (live only). A group with
        # no spread (singleton or all-equal) yields advantage 0 — no signal.
        # adv_drop_std=true keeps only the mean-centering (Dr. GRPO): advantage
        # magnitude then scales with the group's raw reward spread instead of being
        # z-scored to O(1), so low-spread (noise-dominated) groups stop being
        # amplified. NOTE: this shrinks typical advantage magnitudes — revisit LR.
        by_problem: dict[Any, list[int]] = defaultdict(list)
        for br in live:
            by_problem[br.uid].append(br.idx)
        reward_of = {br.idx: br.reward for br in live}
        branch_adv: dict[int, float] = {}
        eps = 1e-6
        for _pid, bs in by_problem.items():
            rs = np.array([reward_of[i] for i in bs], dtype=np.float64)
            mean = float(rs.mean())
            if self.adv_drop_std:
                for i in bs:
                    branch_adv[i] = reward_of[i] - mean
            else:
                std = float(rs.std(ddof=1)) if len(rs) > 1 else 0.0
                for i in bs:
                    branch_adv[i] = (reward_of[i] - mean) / (std + eps)

        # Collect unpadded row specs; the backend owns batching. row_role tracks "mr" vs "e" per row (E rows only appear in mr_e
        # mode). ROW ORDER IS LOAD-BEARING and must stay branch-major — for each live
        # branch all br.steps, then (mr_e only) all br.e_steps: flat_rollout_v3's
        # _assemble_rows walks this exact order to relabel each branch's FA row by
        # absolute index, so reordering here would silently mislabel rows.
        row_specs: list[tuple[list[int], list[int], list[float] | None]] = []
        row_branch: list[int] = []
        row_step: list[int] = []
        row_version: list[tuple] = []
        row_role: list[str] = []
        for br in live:
            for s, (p_ids, r_ids, lp) in self._trained_mr_steps(br):
                row_specs.append((p_ids, r_ids, lp))
                row_branch.append(br.idx)
                row_step.append(s)
                row_version.append(br.step_versions[s] if s < len(br.step_versions) else (None, None))
                row_role.append("mr")
            for s, (p_ids, r_ids, lp) in self._trained_e_steps(br):
                row_specs.append((p_ids, r_ids, lp))
                row_branch.append(br.idx)
                row_step.append(s)
                row_version.append(br.e_step_versions[s] if s < len(br.e_step_versions) else (None, None))
                row_role.append("e")

        total = len(row_specs)

        return {
            "row_specs": row_specs, "branch_adv": branch_adv, "total": total,
            "row_branch": row_branch, "row_step": row_step, "row_version": row_version,
            "row_role": row_role,
            "live": live, "rows_per_branch": rows_per_branch,
            "reward_of": reward_of, "n_short": n_short,
            "n_dropped_overlong": n_dropped_overlong,
        }

    def rollout_metrics(self) -> dict[str, float]:
        """Mean of the per-group flat-rollout stats over the recent window. Surfaced by
        the fully-async rollouter via get_statistics (-> rollout_status -> wandb under
        `fully_async/...`). Empty until the first group completes. Generic hook name so
        verl's get_statistics can call it on any custom manager."""
        win = list(self._flat_stat_window)
        if not win:
            return {}
        keys = set().union(*(d.keys() for d in win))
        return {k: float(np.mean([d[k] for d in win if k in d])) for k in keys}

    def _dump(self, branches, global_step: int, append: bool = False, tag: str = "",
              extra: dict | None = None):
        """Write a few full trajectories (MR/E text + judge output) to a JSONL for
        offline inspection. Best-effort; never kills training. `append` (async path,
        one group per call) appends instead of truncating the step file. `tag` names a
        separate file (step_NNNNN<tag>.jsonl); `extra` maps branch idx -> extra fields."""
        dump_all = getattr(self, "_dump_all_rollouts", False)
        if self._dump_k <= 0 and not dump_all and not tag:
            return
        try:
            import gzip
            import json

            os.makedirs(self._dump_dir, exist_ok=True)
            suffix = ".jsonl.gz" if dump_all else ".jsonl"
            path = os.path.join(self._dump_dir, f"step_{global_step:05d}{tag}{suffix}")
            new_file = not os.path.exists(path)
            mode = "at" if append else "wt"
            file_ctx = (
                gzip.open(path, mode, compresslevel=1, encoding="utf-8")
                if dump_all
                else open(path, mode, encoding="utf-8")
            )
            with file_ctx as f:
                for br in branches:
                    if not br.record:
                        continue
                    mr_responses = [
                        rec["mr_response"] for rec in br.trace if "mr_response" in rec
                    ]
                    f.write(json.dumps({
                        "global_step": global_step,
                        "branch_idx": br.idx,
                        "uid": str(br.uid),
                        "termination": br.termination,
                        "n_steps": len(br.steps),
                        "reward": br.reward,
                        "judge_reward": br.judge_reward,
                        "length_penalty": br.length_penalty,
                        "direction_penalty": getattr(br, "direction_penalty", 0.0),
                        "direction_bonus": getattr(br, "direction_bonus", 0.0),
                        "direction_shaping_applied": bool(getattr(br, "direction_shaping_applied", False)),
                        "direction_penalty_components": getattr(br, "direction_penalty_components", {}),
                        "direction_judgments": getattr(br, "direction_judgments", []),
                        "problem": br.problem if dump_all else br.problem[:4000],
                        "rubric": br.rubric if dump_all else br.rubric[:4000],
                        "reference": br.reference if dump_all else br.reference[:4000],
                        "mr_responses": mr_responses,
                        "terminal_mr_response": br.terminal_mr_text,
                        "terminal_answer": br.terminal_answer,
                        "judge_raw": br.judge_content if dump_all else br.judge_content[:8000],
                        "trace": br.trace,
                        **self._dump_extra(br),
                        **((extra or {}).get(br.idx, {})),
                    }, ensure_ascii=False) + "\n")
            n_written = sum(1 for br in branches if br.record)
            # dump_all writes every group; log once per parameter-version file rather
            # than flooding the rollouter log once per completed group.
            if not dump_all or new_file:
                print(f"[FLAT-ROLLOUT] dumped {n_written} trajector{'y' if n_written == 1 else 'ies'} → {path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[FLAT-ROLLOUT] dump failed: {exc}", flush=True)

    def _dump_extra(self, br) -> dict:
        """Hook: extra per-branch fields for the trajectory dump. Base adds none."""
        return {}

    # ----- metrics / logging -----

    def _metrics(self, branches, live, rows_per_branch) -> dict[str, float]:
        N = len(branches)
        nl = len(live)  # trained-on branches (dropped excluded)
        term = Counter(br.termination for br in branches)
        lengths = [rows_per_branch[br.idx] for br in live]
        # MR vs E row counts (E rows only exist in mr_e mode → n_e=0, e_rows_frac=0 in
        # mr mode). In mr_e, no-summary branches are LIVE with reward 0 (no longer
        # dropped), so the reward/ stats are honest — they include those failed branches.
        n_mr = sum(len(self._trained_mr_steps(br)) for br in live)
        n_e = sum(len(self._trained_e_steps(br)) for br in live)
        m = {
            "flat_rollout/n_branches": float(N),
            "flat_rollout/n_live_branches": float(nl),
            "flat_rollout/dropped_frac": (N - nl) / max(N, 1),
            "flat_rollout/dropped_overlong_frac": (
                sum(1 for br in branches if getattr(br, "dropped_overlong", False)) / max(N, 1)
            ),
            "flat_rollout/term_natural_end_frac": term.get("natural_end", 0) / max(N, 1),
            "flat_rollout/term_no_summary_frac": term.get("no_summary", 0) / max(N, 1),
            "flat_rollout/term_no_directions_frac": term.get("no_directions", 0) / max(N, 1),
            "flat_rollout/term_completed_frac": term.get("completed", 0) / max(N, 1),
            "flat_rollout/avg_branch_len_steps": float(np.mean(lengths)) if lengths else 0.0,
            "flat_rollout/n_mr_rows": float(n_mr),
            "flat_rollout/n_e_rows": float(n_e),
            "flat_rollout/e_rows_frac": n_e / max(n_mr + n_e, 1),
        }
        m.update(self._reward_metrics(live))  # the `reward/` header
        # Convenience alias for the headline SHAPED training reward. Keep the
        # canonical reward/ panel too; both intentionally carry the same value.
        if "reward/reward_mean" in m:
            m["flat_rollout/reward_mean"] = m["reward/reward_mean"]
        return m

    def _reward_metrics(self, live) -> dict[str, float]:
        """The ``reward/`` header: the training signal decomposed, plus zero-advantage
        accounting. Over the trained (live) branches only.

        - ``judge_reward`` is RAW correctness in [0,1] (1 == max), with no length or
          format shaping. ``reward`` is the final training signal used to build the
          GRPO advantage: it includes the dynamic length penalty and, for v3 malformed
          direction output, the absolute format reward. ``length_penalty`` is tracked
          explicitly so a format adjustment never leaks into the length panels.
        - Zero-advantage: a GROUP (problem, by ``uid``) whose per-branch rewards have no
          spread contributes NO gradient — advantage is 0 for every row. ``all_zero`` /
          ``all_full`` are the two saturated sub-cases (every branch wrong / every branch
          full-marks). In the async path each call is ONE group, so these per-group
          fractions are 0/1 and the running window turns them into proportions.
        """
        if not live:
            return {}
        judge = [br.judge_reward for br in live]
        rew = [br.reward for br in live]
        length_penalties = [float(getattr(br, "length_penalty", 0.0)) for br in live]
        penalized = sum(1 for p in length_penalties if p > 1e-9)
        groups: dict[Any, list] = defaultdict(list)
        for br in live:
            groups[br.uid].append(br)
        ng = len(groups)
        std_zero = sum(1 for g in groups.values()
                       if float(np.std([b.reward for b in g])) <= 1e-9)
        all_zero = sum(1 for g in groups.values()
                       if all(b.judge_reward <= 1e-9 for b in g))
        all_full = sum(1 for g in groups.values()
                       if all(b.judge_reward >= 0.999 for b in g))
        return {
            "reward/judge_reward_mean": float(np.mean(judge)),
            "reward/reward_mean": float(np.mean(rew)),
            "reward/length_penalty_mean": float(np.mean(length_penalties)),
            "reward/length_penalized_frac": penalized / len(live),
            "reward/reward_std_zero_frac": std_zero / ng,
            "reward/all_zero_judge_frac": all_zero / ng,
            "reward/all_full_judge_frac": all_full / ng,
        }

    @staticmethod
    def _stat(prefix: str, vals: list) -> dict[str, float]:
        # mean = the length trend you track over training; max = early truncation warning
        # (fires before the too-short / mr_truncated / dropped_overlong fracs do). Median
        # dropped as redundant with mean — declutter.
        if not vals:
            return {}
        a = np.asarray(vals, dtype=np.float64)
        return {f"{prefix}_mean": float(a.mean()),
                f"{prefix}_max": float(a.max())}

    def _length_metrics(self, branches) -> dict[str, float]:
        """Per-role generation-length (token) diagnostics over ALL branches.
        (1) mr_step  (2) e_step  (3) terminal_mr  (5) summary  (6) direction go
        under ``response_length/``; (4) num_directions goes under ``flat_rollout/``."""
        from itertools import chain
        mr = list(chain.from_iterable(br.mr_step_lens for br in branches))
        e = list(chain.from_iterable(br.e_step_lens for br in branches))
        term_mr = [br.terminal_mr_len for br in branches if br.terminal_mr_len is not None]
        summ = list(chain.from_iterable(br.summary_lens for br in branches))
        dirs = list(chain.from_iterable(br.direction_lens for br in branches))
        ndirs = list(chain.from_iterable(br.num_directions for br in branches))
        m: dict[str, float] = {}
        m.update(self._stat("response_length/mr_step", mr))            # (1)
        m.update(self._stat("response_length/e_step", e))              # (2)
        m.update(self._stat("response_length/terminal_mr", term_mr))   # (3)
        m.update(self._stat("response_length/summary", summ))          # (5)
        m.update(self._stat("response_length/direction", dirs))        # (6)
        if ndirs:                                                       # (4)
            m["flat_rollout/num_directions_mean"] = float(np.mean(ndirs))

        # --- E truncation: fraction of E generations that hit e_max_tokens ---
        # An E call that runs out of output budget is a distinct failure from
        # no_summary (that one loses the whole summary). This counts every capped
        # executor generation, whether or not it still parsed. Denominator is all
        # E steps across all branches, so it is comparable across batches.
        e_trunc = sum(br.e_n_truncated for br in branches)
        e_total = sum(br.e_n_steps for br in branches)
        if e_total:
            m["flat_rollout/e_step_truncated_frac"] = e_trunc / e_total
            m["flat_rollout/e_step_count"] = float(e_total)

        # --- MR/FA-vs-E bottleneck: where branch wall-clock actually goes ---
        # Per branch the phases are sequential, so t_local (own MR+FA generation,
        # which contends for the rollout GPU) and t_e (wall-clock waited on the
        # remote E fan-out) sum to ~its critical path. Aggregating the SUMS over
        # branches (not a mean of per-branch ratios, which would over-weight short
        # branches) gives the fleet-level split. High t_local share => rollout-GPU
        # bound (adding MR nodes helps); high t_e share => E-latency bound (it does
        # not). This is the direct measurement the instantaneous E-fleet sampling
        # could not give.
        t_local = sum(br.t_local_s for br in branches)
        t_e = sum(br.t_e_s for br in branches)
        if t_local + t_e > 0:
            m["flat_rollout/time_local_frac"] = t_local / (t_local + t_e)
            m["flat_rollout/time_e_frac"] = t_e / (t_local + t_e)
            m["flat_rollout/branch_local_s_mean"] = t_local / max(len(branches), 1)
            m["flat_rollout/branch_e_s_mean"] = t_e / max(len(branches), 1)
        return m

    def _log(self, branches, live, total_rows):
        term = Counter(br.termination for br in branches)
        rmean = float(np.mean([br.reward for br in live])) if live else 0.0
        print(f"[FLAT-ROLLOUT] {len(branches)} branches ({len(live)} live) → {total_rows} MR rows | "
              f"term={dict(term)} | reward_mean(live)={rmean:.3f}", flush=True)
