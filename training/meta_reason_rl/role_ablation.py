"""Role ablation for v5 RL: the frozen E fleet also plays MR or FA, so the policy
trains only the other role.

``meta_reasoning.frozen_roles`` names the role the policy hands over:

``[fa]``  the policy trains **MR only**. The frozen model (the policy's own v5 SFT,
          already serving E) writes every final answer; it is still judged, and that
          judgment is the reward the MR rows train on.
``[mr]``  the policy trains **FA only**. The frozen model proposes every layer's
          directions, so it (with frozen E) curates the frontier the policy answers over.

Everything else is ``MetaReasoningFlatManagerV5`` -- loop, prompt text, judges, buffer,
GRPO grouping -- so an arm differs from the v5 run only in who generates one role and
what that implies for credit:

* **Routing.** A frozen turn goes to the E fleet (``self._ext_e``) with the SAME prompt
  text the policy would get and the role's own token budget (``mr_max_tokens`` /
  ``fa_max_tokens``, not E's). It returns text only: the row keeps its place in
  ``br.steps`` so the loop and the dumps are unchanged, but it carries no log-probs and
  is never trained (``br.frozen_steps``).
* **Frozen FA ([fa]).** The frozen FA's wrapper is not being trained, so it is PARSED,
  not scored (``fa_format.read_fa_lenient``, as the single-shot baselines do): an
  ``<attribution>`` block and a ``<summary>`` recap are removed and the rest is judged.
  Only an overlong FA (``fa_truncated``) or one with nothing left to grade
  (``fa_empty``) scores 0, and either way the MR rows that led there train at 0, as
  any wrong answer would.
* **Frozen MR ([mr]).** A branch whose frozen MR never reached an FA (truncated,
  malformed, no summaries, no directions) is DROPPED: the policy generated nothing in
  it, so it would only pull the group baseline. Validation still counts it as wrong
  (``flat_branch_eval`` keeps every branch). Direction shaping is refused at startup:
  it would pay the FA rows for the frozen MR's proposals.
* **Empty group.** A group in which no branch produced a trained row is rolled out
  again (``empty_group_retries``) instead of raising out of the rollouter, which ends
  a fully-async job with exit status 0. Reachable only under ``[mr]``, where it needs
  all n frozen MR walks to miss the FA.
* **Transport.** A frozen turn that comes back empty is retried
  (``frozen_retries``); if it never succeeds the branch is ``frozen_error`` and
  dropped, so an outage is never trained as a wrong answer.

Selected by ``training/scripts/train_lore_rl.sh`` when ``FROZEN_ROLES`` is set.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field

from training.meta_reason_rl.flat_rollout import NoTrainableRows
from training.meta_reason_rl import fa_format
from training.meta_reason_rl.lore_rollout import FA_TRUNCATED, MetaReasoningFlatManagerV5, _BranchV5

FA_EMPTY = "fa_empty"
FROZEN_ERROR = "frozen_error"
ROLES = ("mr", "fa")


def parse_frozen_roles(value) -> tuple[str, ...]:
    """``meta_reasoning.frozen_roles`` as a tuple of role names; exactly one of
    ``mr`` / ``fa``. Freezing both would leave nothing to train; freezing neither is
    the v5 run, which has its own manager."""
    if isinstance(value, str):
        value = [v for v in value.replace(",", " ").split() if v]
    roles = tuple(str(v).strip().lower() for v in (value or []))
    if len(roles) != 1 or roles[0] not in ROLES:
        raise ValueError(f"meta_reasoning.frozen_roles must be [mr] or [fa] (got {list(roles)}); "
                         "an empty list is the v5 run (MetaReasoningFlatManagerV5)")
    return roles


@dataclass
class _BranchRoleAblation(_BranchV5):
    """A v5 branch plus which of its ``steps`` the frozen model wrote."""

    frozen_steps: list[int] = field(default_factory=list)
    # The frozen role whose turn never came back (transport), or None.
    frozen_error: str | None = None
    # Wrapper blocks in a frozen FA (parsed out, not scored); None when no FA ran.
    fa_has_attribution: bool | None = None
    fa_has_summary: bool | None = None


class MetaReasoningFlatManagerV5RoleAblation(MetaReasoningFlatManagerV5):
    """The v5 manager with one role played by the frozen E fleet. See the module docstring."""

    supports_frozen_roles = True
    branch_cls = _BranchRoleAblation
    terminal_mr_kinds = {**MetaReasoningFlatManagerV5.terminal_mr_kinds, FA_EMPTY: "terminal_mr"}
    # Class defaults for a manager built with __init__ bypassed (the scripted tests).
    _frozen_roles: tuple[str, ...] = ("fa",)
    _frozen_retries = 3
    _empty_group_retries = 3
    _empty_group_rerolls = 0
    _frozen_turn_failures = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mr = self.config.get("meta_reasoning", {}) or {}
        self._frozen_roles = parse_frozen_roles(mr.get("frozen_roles"))
        self._frozen_retries = max(1, int(mr.get("frozen_retries", 3)))
        self._empty_group_retries = max(0, int(mr.get("empty_group_retries", 3)))
        if self._ext_e is None and not self._use_dummy:
            raise ValueError("meta_reasoning.frozen_roles needs the external E fleet "
                             "(meta_reasoning.e_model): the frozen role is served by it")
        if "mr" in self._frozen_roles and (
                self._direction_progress_bonus or any(self._direction_penalty_weights)
                or self._too_few_directions_weight):
            raise ValueError("frozen_roles=[mr] trains FA only: direction shaping would pay the FA "
                             "rows for the frozen MR's proposals. Set "
                             "direction_judge.progress_bonus_per_direction=0 and no penalties.")
        print(f"[FLAT-ROLLOUT-V5-ABLATION] frozen roles={list(self._frozen_roles)} "
              f"(served by the E fleet); trained: "
              f"{[r for r in ROLES if r not in self._frozen_roles]}; "
              f"frozen_retries={self._frozen_retries} "
              f"empty_group_retries={self._empty_group_retries}", flush=True)

    # ----- generation ------------------------------------------------------------

    async def _policy_turn(self, br: _BranchRoleAblation, role: str, prompt: str, max_tokens: int):
        if role not in self._frozen_roles:
            return await super()._policy_turn(br, role, prompt, max_tokens)
        # The caller appends this turn at len(br.steps): mark that row as never trained.
        br.frozen_steps.append(len(br.steps))
        if self._ext_e is None:
            # Dry run (use_dummy overrides external E): the canned generator stands in.
            _ids, resp, _lp, _ver, text = await super()._policy_turn(br, role, prompt, max_tokens)
            return [], resp, None, (None, None), text
        text = ""
        for _attempt in range(self._frozen_retries):
            # No validator: an E-fleet validator demands a <summary>, which an MR or FA
            # turn must not contain. Only an empty reply (transport) is retried.
            text = await self._ext_e.generate(prompt, max_output_tokens=max_tokens)
            if text:
                break
        if not text:
            br.frozen_error = role
            self._frozen_turn_failures += 1
        # Length diagnostics only (the row is never trained): policy tokenizer, off the loop.
        resp = await asyncio.get_running_loop().run_in_executor(
            None, lambda: self.tokenizer.encode(text, add_special_tokens=False))
        return [], list(resp), None, (None, None), text

    async def _run_branch(self, br: _BranchRoleAblation, judge):  # type: ignore[override]
        await super()._run_branch(br, judge)
        if br.frozen_error is not None:
            br.termination = FROZEN_ERROR
            br.reward = br.judge_reward = 0.0
            br.dropped = True
        elif "mr" in self._frozen_roles and br.fa_len is None:
            br.dropped = True
        return br

    def _read_fa(self, br: _BranchRoleAblation, fa_text: str) -> None:
        if "fa" not in self._frozen_roles:
            return super()._read_fa(br, fa_text)
        readout = fa_format.read_fa_lenient(fa_text)
        br.fa_fault = readout.fault
        br.fa_attribution = readout.attribution
        br.fa_has_attribution = readout.has_attribution
        br.fa_has_summary = readout.has_summary
        if readout.fault is None:
            br.terminal_answer = readout.answer
        elif readout.fault == fa_format.TRUNCATED:
            br.termination = FA_TRUNCATED
        else:                                    # empty_answer: nothing to grade, so wrong
            br.termination = FA_EMPTY

    # ----- credit assignment --------------------------------------------------

    def _trained_mr_steps(self, br):
        frozen = set(getattr(br, "frozen_steps", ()))
        return [(s, row) for s, row in super()._trained_mr_steps(br) if s not in frozen]

    # ----- entry point ----------------------------------------------------------

    async def generate_sequences_single(self, prompts):
        for attempt in range(self._empty_group_retries + 1):
            try:
                return await super().generate_sequences_single(prompts)
            except NoTrainableRows:
                self._empty_group_rerolls += 1
                if attempt == self._empty_group_retries:
                    raise
                print(f"[FLAT-ROLLOUT-V5-ABLATION] group produced no trained row "
                      f"(frozen roles {list(self._frozen_roles)}); rolling it out again "
                      f"({attempt + 1}/{self._empty_group_retries})", flush=True)

    # ----- logging --------------------------------------------------------------

    def _dump_extra(self, br) -> dict:
        return {**super()._dump_extra(br), "frozen_roles": list(self._frozen_roles),
                "frozen_steps": list(br.frozen_steps), "frozen_error": br.frozen_error,
                "fa_has_attribution": br.fa_has_attribution, "fa_has_summary": br.fa_has_summary}

    def _metrics(self, branches, live, rows_per_branch) -> dict[str, float]:
        m = super()._metrics(branches, live, rows_per_branch)
        n = max(len(branches), 1)
        term = Counter(br.termination for br in branches)
        m["flat_rollout/term_fa_empty_frac"] = term.get(FA_EMPTY, 0) / n
        m["flat_rollout/term_frozen_error_frac"] = term.get(FROZEN_ERROR, 0) / n
        m["flat_rollout/fa_reached_frac"] = sum(
            getattr(br, "fa_len", None) is not None for br in branches) / n
        fa_runs = [br for br in branches if br.fa_has_summary is not None]
        if fa_runs:
            # How often the frozen FA wraps its answer, now that the wrapper is parsed out.
            m["flat_rollout/fa_summary_wrapper_frac"] = sum(
                bool(br.fa_has_summary) for br in fa_runs) / len(fa_runs)
            m["flat_rollout/fa_attribution_frac"] = sum(
                bool(br.fa_has_attribution) for br in fa_runs) / len(fa_runs)
        # Cumulative over the manager's lifetime (a rare event; a rate would read 0).
        m["flat_rollout/empty_group_rerolls"] = float(self._empty_group_rerolls)
        m["flat_rollout/frozen_turn_failures"] = float(self._frozen_turn_failures)
        return m


__all__ = ["MetaReasoningFlatManagerV5RoleAblation", "FA_EMPTY", "FROZEN_ERROR",
           "parse_frozen_roles"]
