"""Rollout manager for LOrE multi-turn RL (Section 4.3).

Inherits ``MetaReasoningFlatManagerV4`` (layered frontier, fan-out, separate FA
step, GRPO/CISPO grouping, context buffer, and LOrE prompts) and adds the final
reward contract:

1. **Overlong MR / FA.** A turn with no ``</think>`` ran off its token budget. The
   branch ends there with reward 0 and no shaping (``mr_truncated`` or
   ``fa_truncated``).
2. **FA format validation.** ``<summary>`` tags after ``</think>`` or an empty
   public answer mark the branch ``fa_format_broken`` (reward
   ``format_broken_reward``, no judge call, no shaping, and only the FA row is
   trained).
3. **Capped direction judging.** The exploration-bonus direction judge scores only
   the first ``direction_judge.max_bonus_directions`` proposals of a layer
   (default: ``max_directions_per_layer``).
4. **Judge routing.** ``score_type`` (``rubric`` | ``binary``) selects the
   correctness judge; see ``judges.py``.

Enabled by default in ``training/meta_reason_rl/config/lore_rl.yaml`` and
``training/scripts/train_lore_rl.sh``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from training.meta_reason_rl.flat_rollout_v3 import _BranchV3
from training.meta_reason_rl.flat_rollout_v4 import MetaReasoningFlatManagerV4
from training.meta_reason_rl import fa_format
from training.meta_reason_rl.judges import RUBRIC, ScoreTypeJudge, check_score_types, normalize_score_type
from training.meta_reason_rl.metrics import entropy_estimates, judge_reward_metrics, over_cap_fraction

FA_TRUNCATED = "fa_truncated"
FA_FORMAT_BROKEN = "fa_format_broken"


def resolve_bonus_cap(configured, execution_cap: int) -> int:
    """How many leading directions per layer are judged (0 = all of them).

    ``None`` follows the execution cap. An explicit value may only tighten it: a
    direction past the execution cap never runs and never enters the frontier, so
    paying for one is the free-money loophole the cap exists to close.
    """
    execution_cap = max(int(execution_cap), 0)
    if configured is None:
        return execution_cap
    if type(configured) is not int or configured < 1:
        raise ValueError("direction_judge.max_bonus_directions must be a positive integer or null")
    if execution_cap and configured > execution_cap:
        raise ValueError(
            f"direction_judge.max_bonus_directions ({configured}) exceeds "
            f"max_directions_per_layer ({execution_cap}): directions that are never "
            "executed must not be able to earn the progress bonus")
    return configured


@dataclass
class _BranchV5(_BranchV3):
    """A v4-shaped branch plus what the v5 reward routes and reports on."""

    score_type: str = RUBRIC
    source: str = "unknown"
    # ``fa_format`` fault of this branch's FA generation (None: clean, or no FA ran).
    fa_fault: str | None = None
    fa_attribution: str | None = None
    # False when the judge was asked but returned nothing gradable (unparseable
    # reply, non-retryable HTTP error): the branch then TRAINS at on_error_score, as
    # it always has, but that number is not a judgment.
    judge_ok: bool = True

    @property
    def judged(self) -> bool:
        """The correctness judge graded this branch's answer. Every other branch has
        ``judge_reward == 0.0`` (or ``on_error_score``) by default, which is an
        absence, not a score."""
        return self.terminal_answer is not None and self.judge_ok


class MetaReasoningFlatManagerV5(MetaReasoningFlatManagerV4):
    """v4 rollout loop and prompt text, v5 reward contract. See the module docstring."""

    require_closed_think = True
    branch_cls = _BranchV5
    # An fa_truncated branch that stopped voluntarily still has a terminal MR row.
    terminal_mr_kinds = {**MetaReasoningFlatManagerV4.terminal_mr_kinds,
                         FA_TRUNCATED: "terminal_mr"}
    # Class defaults keep a manager built with __init__ bypassed (the scripted unit
    # tests) on the documented defaults.
    _fa_require_attribution = False
    _fa_forbid_summary_tags = True
    _default_score_type = RUBRIC
    _unknown_score_types = 0
    # Whether this manager can hand MR or FA to the frozen E fleet
    # (meta_reasoning.frozen_roles); only the role-ablation subclass can.
    supports_frozen_roles = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mr = self.config.get("meta_reasoning", {}) or {}

        if list(mr.get("frozen_roles") or []) and not self.supports_frozen_roles:
            # Fail closed: this manager would silently train both roles anyway.
            raise ValueError(
                f"meta_reasoning.frozen_roles={list(mr.get('frozen_roles'))} needs "
                "training.meta_reason_rl.role_ablation.MetaReasoningFlatManagerV5RoleAblation; "
                f"{type(self).__name__} trains MR and FA")

        direction_cfg = mr.get("direction_judge", {}) or {}
        self._bonus_cap = resolve_bonus_cap(
            direction_cfg.get("max_bonus_directions"), self.max_directions_per_layer)

        if not self.train_fa:
            # An FA format fault trains the FA row and nothing else. With the FA row
            # untrained the penalty has nowhere to land, and a group whose every FA
            # faulted would reach _assemble_rows with no rows -- an exception at
            # rollout time, which ends the fully-async job with exit status 0.
            raise ValueError("v5 RL requires meta_reasoning.train_fa=true: the FA format "
                             "penalty is applied to the FA row")

        fa_cfg = mr.get("fa_format", {}) or {}
        self._fa_require_attribution = bool(fa_cfg.get("require_attribution", False))
        self._fa_forbid_summary_tags = bool(fa_cfg.get("forbid_summary_tags", True))

        self._default_score_type, recognised = normalize_score_type(
            mr.get("default_score_type"), RUBRIC)
        if not recognised:
            raise ValueError(f"meta_reasoning.default_score_type={mr.get('default_score_type')!r} "
                             "is not a known score type")

        # Fail at startup, not mid-run: an exception inside a rollout coroutine ends
        # the fully-async job with exit status 0 (see _judge_generated_directions).
        for split in ("train_files", "val_files"):
            counts = check_score_types(self.config.data.get(split), default=self._default_score_type)
            if counts:
                print(f"[FLAT-ROLLOUT-V5] {split} score types: {dict(counts)}", flush=True)

        if not self._use_dummy:
            # The base manager built one rubric judge for training and (optionally) a
            # separate one for validation; wrap each so a binary problem is routed to
            # a Correct/Incorrect judge on the same endpoint.
            rk = self.config.reward.get("reward_kwargs", {}) or {}
            binary_cfg = dict(rk.get("binary_judge", {}) or {})
            train_rubric, val_rubric = self._judge, self._val_judge
            self._judge = ScoreTypeJudge.from_config(train_rubric, rk.get("judge", {}), binary_cfg)
            self._val_judge = (
                self._judge if val_rubric is train_rubric
                else ScoreTypeJudge.from_config(val_rubric, rk.get("val_judge", {}), binary_cfg))

        print(f"[FLAT-ROLLOUT-V5] bonus/judging cap={self._bonus_cap or 'none'} "
              f"(executed per layer={self.max_directions_per_layer or 'all'}) "
              f"fa_format: attribution={self._fa_require_attribution} "
              f"no_summary_tags={self._fa_forbid_summary_tags} "
              f"format_broken_reward={self.format_broken_reward}", flush=True)

    # ----- branch construction: carry the dataset's routing columns ------------

    def _branch_extra(self, ntb, b, problem, uid, validate, memo) -> dict:
        extra = dict(super()._branch_extra(ntb, b, problem, uid, validate, memo))
        infos = ntb.get("extra_info")
        info = infos[b] if infos is not None else None
        info = info if isinstance(info, dict) else {}
        extra["score_type"] = info.get("score_type")
        details = info.get("details")
        extra["source"] = info.get("source") or (
            details.get("source") if isinstance(details, dict) else None)
        return extra

    def _new_branch(self, *, score_type=None, source=None, **kwargs) -> _BranchV5:
        br = super()._new_branch(**kwargs)
        br.score_type, recognised = normalize_score_type(score_type, self._default_score_type)
        if not recognised:
            # check_score_types rejects this at startup; count it if one slips past.
            self._unknown_score_types += 1
        br.source = str(source or "unknown")
        return br

    # ----- seams of the inherited _run_branch ---------------------------------

    def _bonus_direction_cap(self) -> int:
        cap = getattr(self, "_bonus_cap", None)
        return super()._bonus_direction_cap() if cap is None else cap

    def _judged_directions(self, dirs: list[str]) -> list[str]:
        cap = self._bonus_direction_cap()
        return list(dirs[:cap]) if cap > 0 else list(dirs)

    def _read_fa(self, br: _BranchV5, fa_text: str) -> None:
        readout = fa_format.read_fa(
            fa_text, require_attribution=self._fa_require_attribution,
            forbid_summary_tags=self._fa_forbid_summary_tags)
        br.fa_fault = readout.fault
        br.fa_attribution = readout.attribution
        if readout.fault is None:
            br.terminal_answer = readout.answer
        elif readout.fault == fa_format.TRUNCATED:
            br.termination = FA_TRUNCATED
        else:
            br.termination = FA_FORMAT_BROKEN
            br.reward = self.format_broken_reward

    async def _score_answer(self, br: _BranchV5, judge) -> dict:
        res = await judge.score(br.problem, br.rubric, br.reference, br.terminal_answer,
                                score_type=br.score_type)
        br.judge_ok = bool(res.get("ok", True))
        return res

    def _dummy_fa_text(self, n_layers: int) -> str:
        """Dry-run FA text matching the configured FA format contract."""
        return super()._dummy_fa_text(n_layers)

    # ----- credit assignment ----------------------------------------------------

    def _trained_mr_steps(self, br):
        """An FA format fault is local to the FA emission: train that row alone."""
        if br.termination == FA_FORMAT_BROKEN:
            idx = getattr(br, "fa_step_idx", None)
            return [] if idx is None else [(idx, br.steps[idx])]
        return super()._trained_mr_steps(br)

    def _trained_e_steps(self, br):
        if br.termination == FA_FORMAT_BROKEN:
            return []
        return super()._trained_e_steps(br)

    # ----- logging --------------------------------------------------------------

    def _dump_extra(self, br) -> dict:
        return {"score_type": br.score_type, "source": br.source, "judged": br.judged,
                "judge_ok": br.judge_ok, "fa_fault": br.fa_fault,
                "fa_attribution": br.fa_attribution}

    def _reward_metrics(self, live) -> dict[str, float]:
        """Inherited ``reward/`` header, with every judge-reward mean recomputed over
        JUDGED branches only (see ``metrics.judge_reward_metrics``). ``reward_mean``
        -- the shaped training signal, format and overlong zeros included -- is
        untouched."""
        m = super()._reward_metrics(live)
        if live:
            # The inherited values read an unjudged branch's default 0.0 as a score.
            for key in ("reward/judge_reward_mean", "reward/all_zero_judge_frac",
                        "reward/all_full_judge_frac"):
                m.pop(key, None)
            m.update(judge_reward_metrics(live))
        return m

    def _metrics(self, branches, live, rows_per_branch) -> dict[str, float]:
        m = super()._metrics(branches, live, rows_per_branch)
        n = max(len(branches), 1)
        term = Counter(br.termination for br in branches)
        m["flat_rollout/term_fa_truncated_frac"] = term.get(FA_TRUNCATED, 0) / n
        m["flat_rollout/term_fa_format_broken_frac"] = term.get(FA_FORMAT_BROKEN, 0) / n

        # FA format errors, over the FA generations that actually ran (a branch that
        # never reached FA says nothing about FA formatting). Overlong FAs are not a
        # format error; they are term_fa_truncated_frac above.
        fa_runs = [br for br in branches if getattr(br, "fa_len", None) is not None]
        if fa_runs:
            faults = Counter(br.fa_fault for br in fa_runs if br.fa_fault is not None)
            m["flat_rollout/fa_format_error_frac"] = sum(
                faults[f] for f in fa_format.FORMAT_FAULTS) / len(fa_runs)
            for fault in fa_format.FORMAT_FAULTS:
                m[f"flat_rollout/fa_format_error_{fault}_frac"] = faults[fault] / len(fa_runs)

        # Direction spam: MR steps proposing more than will run / more than are judged.
        # Over well-formed proposing MR steps (terminal and malformed MR have no count).
        counts = [c for br in branches for c in br.num_directions]
        executed_cap = int(getattr(self, "max_directions_per_layer", 0))
        bonus_cap = self._bonus_direction_cap()
        for key, cap in (("flat_rollout/mr_over_direction_cap_frac", executed_cap),
                         ("direction_judge/mr_over_bonus_cap_frac", bonus_cap)):
            frac = over_cap_fraction(counts, cap)
            if frac is not None:
                m[key] = frac
        m["direction_judge/max_bonus_directions"] = float(bonus_cap)
        m["direction_judge/over_bonus_cap_directions"] = float(
            sum(max(c - bonus_cap, 0) for c in counts) if bonus_cap > 0 else 0)
        m["reward/unknown_score_type_branches"] = float(self._unknown_score_types)
        # MR and FA entropy separately, from the rollout's own log-probs. The trainer
        # keeps reporting the combined figure (actor/actor/entropy_loss).
        m.update(entropy_estimates(branches))
        return m


__all__ = ["MetaReasoningFlatManagerV5", "FA_TRUNCATED", "FA_FORMAT_BROKEN", "resolve_bonus_cap"]
