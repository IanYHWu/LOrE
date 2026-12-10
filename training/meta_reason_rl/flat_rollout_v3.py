"""Flat per-layer rollout manager for the **midtrain_v3** MR / E / FA loop.

This is the v3-scaffold counterpart of ``flat_rollout.MetaReasoningFlatManager``.
It reuses the entire RL core (GRPO grouping, per-branch advantage, row padding,
DataProto assembly, async seams, judge) and overrides ONLY the per-branch loop
and the prompt/parse/frontier helpers, which differ between the two scaffolds.

What v3 changes vs. the old scaffold (see FLAT_ROLLOUT_V3_PLAN.md §1):

1. **Termination and the final answer are SEPARATE steps.** In the old scaffold
   the terminating MR step *was* the graded answer (``split_think(mr)``). In v3
   a terminating MR (zero ``<direction>`` blocks) emits only a *rationale* for
   stopping; the answer comes from a SEPARATE final-answer (FA) call over the
   full frontier (``inference.lore.prompts.render_user_fa`` / ``fa_trigger.txt``).
2. **Fan-out per layer.** The old loop executed one direction (``dirs[0]``); v3
   executes ALL proposed directions concurrently, each becoming one *Exploration*
   in that *Layer*. The next MR sees the whole layer. ``max_directions_per_layer``
   caps the fan-out (0 = all, faithful to v3 inference/SFT).
3. **Layered frontier.** History is a ``list[list[Exploration]]`` rendered by
   ``inference.lore.prompts.render_frontier`` (``Layer N: / Exploration Na: /
   Direction explored / Found / Rationale / Core result``), not the old flat
   ``Step N:`` chain.
4. **The prompt text is pluggable** (``meta_reasoning.prompt_set``). The loop is
   version-independent; only the text differs between midtrain corpora, so this
   manager holds none of it and calls through a *prompt module* (``self._P`` for
   MR/FA, ``self._PE`` for E). ``v3`` is the default; ``v4`` selects
   ``inference.lore.prompts``. See ``flat_rollout_v4.py`` and ``PROMPT_SETS``.

Decisions (confirmed with user — FLAT_ROLLOUT_V3_PLAN.md §5):

- **Fan-out** executes ALL proposed directions (``max_directions_per_layer=0``
  default), optional cap.
- **FA is a trained row.** The FA generation is on-policy output that emits the
  graded answer, so it is appended to ``br.steps`` (trained + advantaged like an
  MR row) and tagged ``row_role="fa"``. The training-row pad width is widened to
  also cover ``fa_max_tokens`` so FA answers aren't truncated.
- **Reward map.** A branch is judged (FA run, terminal answer graded) when it
  ``terminated`` (chose to stop) OR ``completed`` (hit ``max_layers``).
  ``mr_truncated`` (MR ran out of tokens) and ``no_summary`` (all E steps in a
  layer failed) get reward 0 with no FA. The too-short penalty keys off the
  completed-LAYER count (``short_penalty_max_steps``) and applies only when the
  raw judge reward is below ``short_penalty_judge_reward_threshold``.

Everything else — ``_pad_rows``, ``_assemble_rows`` (GRPO + advantage),
``generate_sequences`` / ``generate_sequences_single``, ``_metrics`` /
``_length_metrics``, ``_dump``, ``rollout_metrics`` — is inherited unchanged.

Enable via::

    actor_rollout_ref.rollout.agent.agent_loop_manager_class=\
        meta_reason_rl.flat_rollout_v3.MetaReasoningFlatManagerV3

(see ``config/meta_reason_grpo_v3.yaml``). The ``meta_reasoning_precomputed``
advantage estimator and the rest of the trainer are reused verbatim.
"""

from __future__ import annotations

import time as _time
import asyncio
import logging
from dataclasses import dataclass, field

from training.meta_reason_rl.backends.runtime import gather_cancel_on_error
from urllib.parse import urlparse

# v3 scaffold prompt / parse / frontier helpers (NOT the legacy inference.* ones).
from inference.lore.parsers import directions_format_ok, extract_directions, extract_summary, split_think
from inference.lore import prompts as _v3_prompts
from inference.lore.prompts import Exploration
from training.meta_reason_rl.e_model import ExternalEClient
from training.meta_reason_rl.flat_rollout import MetaReasoningFlatManager, _Branch

_log = logging.getLogger(__name__)

# Terminations that may receive direction shaping. An ALLOWLIST on purpose: every
# other outcome is a failure with no gradable answer, and its reward must not be
# lifted by a bonus its earlier layers earned.
#   format_broken  - format_broken_reward is absolute, and _trained_mr_steps trains
#                    ONLY the malformed emission, so any bonus lands on the bad row.
#   mr_truncated   - ran off the token budget; trains EVERY MR row (super() path)
#                    including the truncated one, at a reward with no correctness
#                    signal in it. Same pathology as format_broken, ~1.2% of branches.
#   no_summary     - every E call failed; also excluded via br.dropped under train_on=mr.
# `no_directions` is listed because it is a legitimate immediate stop; it has no
# scored layers, so its bonus is 0 regardless, and naming it keeps the intent explicit.
SHAPED_TERMINATIONS = ("terminated", "completed", "no_directions")
from training.meta_reason_rl.prompt_sets import PROMPT_SETS, resolve_prompt_set
from training.meta_reason_rl.buffer import (
    BufferedTrajectory,
    TrajectoryBuffer,
    problem_key,
)

# Dry-run (meta_reasoning.use_dummy) helpers live in utils/dummy; only the manager
# hooks that wire them in (_dummy_generate / _dump) stay here.
from training.meta_reason_rl.utils.dummy import (
    check_dummy_branch_format,
    count_frontier_layers,
    dummy_e_text,
    dummy_fa_text,
    dummy_mr_text,
    render_dummy_branch,
    render_dummy_header,
)

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
# How close to e_max_tokens counts as a truncated E generation (see _run_e).
_E_TRUNC_EPS = 8

# ---------------------------------------------------------------------------
# Prompt sets
# ---------------------------------------------------------------------------
# The MR/E/FA loop is IDENTICAL across midtrain versions -- same <direction> /
# <summary> tags, same "zero directions means stop" signal, same format checks
# (verified: v3's parsers accept 195/195 v4 MR targets and 20/20 v4 termination
# targets unchanged). What differs is the TEXT. Between v3 and v4 that is eight
# things: all three role triggers, the empty-frontier placeholder, 0- vs 1-based
# layer numbering, the "Direction to explore:" separator, the E summary's leading
# label ("Step N:" vs "Layer N:"), and the exploration letter when a sibling's E
# fails (v4 keeps the proposal slot, v3 re-letters).
#
# So the manager holds no prompt text of its own: it resolves a *prompt module*
# and calls through it. This is the same protocol inference/lore/orchestrator.py
# takes as ``InferenceConfig.prompts`` -- one implementation per corpus version,
# each importing its renderers from the builder that made that corpus, so
# training and rollout cannot drift.
def _loopback_host_port(url: str) -> tuple[str, int] | None:
    """Return ``("loopback", port)`` if ``url`` points at a LOOPBACK host (a local
    proxy), else ``None``. Used to detect when the external-E endpoint and a judge
    endpoint share the same local proxy instance — which would make ``repoint.sh``
    swap BOTH at once. A shared REMOTE host:port (e.g. both hitting api.openai.com:443
    directly) is not a misconfiguration, so we only flag loopback collisions.

    All loopback aliases (127.0.0.1 / localhost / ::1 / 0.0.0.0) normalize to the
    same sentinel host, so e.g. judge=localhost:8009 vs E=127.0.0.1:8009 still
    collides (they hit the same proxy). The comparison is therefore port-only."""
    if not url:
        return None
    try:
        p = urlparse(url.strip())
    except Exception:  # noqa: BLE001  -- a malformed URL just isn't a loopback match
        return None
    host = (p.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        return None
    # Default the port by scheme so "http://127.0.0.1/v1" vs ":80" still collide.
    port = p.port if p.port is not None else (443 if p.scheme == "https" else 80)
    return "loopback", port


def _check_e_proxy_collisions(e_urls: list[tuple[str, str]], judge_cfgs: list[tuple[str, str]]) -> None:
    """Hot-swap safety for external E (single endpoint OR a fleet). Each E endpoint
    and each judge sits behind its own local repoint proxy; if two of them point at the
    SAME loopback ``host:port`` a single ``repoint.sh`` would swap BOTH upstreams at
    once. Reject:

    - any E endpoint colliding with a judge / val_judge endpoint, and
    - any two E endpoints (fleet members) colliding with each other.

    ``e_urls`` is ``[(label, url), ...]`` for the E endpoint(s); ``judge_cfgs`` is
    ``[(name, url), ...]`` for the judges. Only LOOPBACK collisions are flagged —
    sharing a real remote endpoint (e.g. api.openai.com:443) is fine."""
    e_hp = [(lbl, url, _loopback_host_port(url)) for lbl, url in e_urls]
    # E vs judges
    for elbl, eurl, ehp in e_hp:
        if ehp is None:
            continue
        for jname, jurl in judge_cfgs:
            if _loopback_host_port(jurl) == ehp:
                raise ValueError(
                    f"external-E endpoint {elbl} ({eurl}) shares the same local proxy "
                    f"port {ehp[1]} as the {jname} endpoint ({jurl}). Give the external-E "
                    f"proxy its own port so repoint.sh can swap E and the {jname} upstream "
                    "independently."
                )
    # E vs E (fleet members against each other)
    for i in range(len(e_hp)):
        for j in range(i + 1, len(e_hp)):
            lbl_i, url_i, hp_i = e_hp[i]
            lbl_j, url_j, hp_j = e_hp[j]
            if hp_i is not None and hp_i == hp_j:
                raise ValueError(
                    f"external-E endpoints {lbl_i} ({url_i}) and {lbl_j} ({url_j}) share the "
                    f"same local proxy port {hp_i[1]}; one repoint.sh would swap both. Give "
                    "each fleet endpoint its own proxy port."
                )


@dataclass
class _BranchV3(_Branch):
    """A v3 branch: a layered MR / (fan-out E) / FA trajectory.

    Extends the base ``_Branch`` so the inherited ``_assemble_rows`` / ``_pad_rows``
    / metrics keep working. v3-specific bookkeeping:

    - ``layers``: the accumulated frontier (one inner list per completed layer). In
      the trajectory-buffer path this is SEEDED with a sampled prefix before the
      loop; ``prefix_len`` records how many of these layers came from the buffer
      (frozen context, never trained — generation begins after them).
    - ``prefix_len``: #layers seeded from the buffer (0 in the from-scratch path).
    - ``problem_key``: stable buffer key (``!= uid``, which is the per-step GRPO
      grouping id). ``None`` when the buffer is disabled.
    - ``fa_step_idx``: index into ``br.steps`` of the FA row (so ``_assemble_rows``
      trains it like an MR row, but ``_metrics`` can relabel it ``"fa"``). ``None``
      until the FA step runs.
    - ``fa_len`` / ``num_layers_completed``: length + depth diagnostics.
    - ``num_layers_generated``: completed layers MINUS the frozen prefix (the v3
      depth signal for the too-short penalty + metrics under prefixing).
    """

    layers: list[list[Exploration]] = field(default_factory=list)
    prefix_len: int = 0
    problem_key: str | None = None
    fa_step_idx: int | None = None
    fa_len: int | None = None
    num_layers_completed: int = 0
    num_layers_generated: int = 0
    direction_judgments: list[dict] = field(default_factory=list)
    direction_penalty: float = 0.0
    direction_bonus: float = 0.0
    direction_shaping_applied: bool = False
    direction_penalty_components: dict[str, float] = field(default_factory=dict)
    # Per-direction bonus fixed when the branch's GROUP was created, so all siblings
    # are paid under one rule even when the group straddles progress_bonus_until_step.
    # None = read the manager's live value when the branch finishes.
    progress_bonus: float | None = None


class MetaReasoningFlatManagerV3(MetaReasoningFlatManager):
    """Per-branch-async per-LAYER MR/E/FA rollout manager for the v3 scaffold."""

    # Which corpus's prompt text this manager asks the policy in. Overridable by
    # meta_reasoning.prompt_set; the flat_rollout_v4 subclass flips the default
    # so a v4 run cannot silently inherit v3 rendering.
    default_prompt_set = "lore"
    # The v4 subclass locks its lineage so a stale v3 config value cannot undo
    # the manager-class switch. The v3 manager retains the historical explicit
    # override for backwards-compatible experiments.
    lock_prompt_set = False
    # Whether an MR turn with no ``</think>`` is ``mr_truncated`` outright. Off here:
    # the v3/v4 runs only call a turn truncated when it ALSO contains no direction
    # tags. ``post_think`` falls back to the whole text, so an unfinished think trace
    # that mentions ``<direction>`` is read as a (malformed) proposal and lands in
    # ``format_broken`` instead. The v5 manager turns this on (see meta_reason_rl/v5).
    require_closed_think = False
    # Branch record type built by ``_new_branch``; a later scaffold version with more
    # per-branch bookkeeping substitutes its own ``_BranchV3`` subclass.
    branch_cls = _BranchV3
    # batching_role of a branch's terminal (zero-direction) MR row, by termination.
    terminal_mr_kinds = {"terminated": "terminal_mr", "mr_truncated": "truncated_mr"}
    # Resolved prompt modules. __init__ rebinds all three per instance; the class
    # defaults exist so a manager constructed with __init__ BYPASSED (the scripted
    # unit tests do this) still renders, and renders v3 — the same lineage
    # ``default_prompt_set`` names, never a silently different one.
    _P = _v3_prompts                     # MR + FA text
    _PE = _v3_prompts                    # E text (frozen E may be another lineage)
    _e_summary_label_re = _v3_prompts.SUMMARY_LABEL_RE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mr = self.config.get("meta_reasoning", {}) or {}

        # v3 uses "layers"; accept max_layers, falling back to the base max_steps.
        self.max_layers = int(mr.get("max_layers", self.max_steps))
        # Fan-out cap: how many proposed directions to execute per layer.
        # 0 (or negative) = execute all proposed (faithful v3 fan-out).
        self.max_directions_per_layer = int(mr.get("max_directions_per_layer", 0))
        # Absolute reward assigned to a format_broken branch (no judge result is
        # added). It must be <= the worst valid reward (-short_penalty) to avoid
        # inversion; make it strictly lower for a contrastive penalty even against
        # judge-0 valid branches. With both values at 0, those cases intentionally
        # tie and only positive siblings make a broken branch's GRPO advantage < 0.
        self.format_broken_reward = float(mr.get("format_broken_reward", -1.0))
        # Final-answer generation budget. Inference uses 12288.
        self.fa_max_tokens = int(mr.get("fa_max_tokens", 12288))
        # FA generation becomes a trained row (role="fa"). Set False to run FA only
        # as an ungraded read-out (judge its answer but don't train the FA row).
        self.train_fa = bool(mr.get("train_fa", True))

        from training.meta_reason_rl.direction_judge import (
            DirectionJudge, penalty_weights, minimum_direction_config, progress_bonus,
            progress_bonus_until_step)

        direction_cfg = dict(mr.get("direction_judge", {}) or {})
        self._direction_penalty_weights = penalty_weights(direction_cfg)
        self._direction_progress_bonus = progress_bonus(direction_cfg)
        if getattr(self, "_shaping_judge_group_frac", 1.0) < 1.0 and self._direction_progress_bonus:
            raise ValueError("shaping_judge_group_frac < 1 judges only some groups; it requires "
                             "direction_judge.progress_bonus_per_direction=0")
        self._direction_bonus_until_step = progress_bonus_until_step(direction_cfg)
        self._policy_step = None
        self._min_directions, self._too_few_directions_weight = minimum_direction_config(direction_cfg)
        self._direction_judge = None
        if direction_cfg.get("enabled", False):
            if self._use_dummy and (any(self._direction_penalty_weights)
                                    or self._direction_progress_bonus):
                raise ValueError("Direction shaping cannot use dummy rollout judgments")
            if not self._use_dummy:
                judge_cfg = dict(self.config.reward.get("reward_kwargs", {}).get("judge", {}) or {})
                judge_cfg.update(dict(direction_cfg.get("judge", {}) or {}))
                self._direction_judge = DirectionJudge(judge_cfg)

        # Optional EXTERNAL E (executor) model on remote OpenAI-compatible
        # /v1/chat/completions endpoint(s). When configured, every E exploration is
        # generated remotely instead of by the local policy; MR and FA stay local
        # on-policy. Restricted to train_on='mr': a remote model has a different
        # tokenizer and returns no per-token logprobs, so E rows can't be trained
        # on-policy. _run_e routes to self._ext_e and applies the content-level retry
        # (e_retries) below.
        #
        # Two shapes, both behind the SAME self._ext_e contract (generate / aclose):
        #   - SINGLE endpoint: e_model.endpoint_url set -> ExternalEClient (e_model/client.py).
        #   - FLEET: e_model.endpoints: [...] set -> MultiEndpointEClient routes across
        #     many endpoints with adaptive load-balancing + health/failover
        #     (e_model/fleet.py; see docs/multi_endpoint_external_e.md). A fleet
        #     activates external E even when the top-level endpoint_url is empty.
        ec = mr.get("e_model", {}) or {}
        _fleet_cfg = list(ec.get("endpoints") or [])
        self._ext_e_fleet = bool(_fleet_cfg)
        self._ext_e_url = str(ec.get("endpoint_url") or "").strip()
        # All E endpoint URLs (single or fleet) as (label, url) for the dry-run notice
        # and the proxy-collision check.
        if self._ext_e_fleet:
            _e_urls = [
                (f"endpoints[{ep.get('name', i)}]", str((ep or {}).get("endpoint_url") or "").strip())
                for i, ep in enumerate(_fleet_cfg)
            ]
        else:
            _e_urls = [("endpoint_url", self._ext_e_url)] if self._ext_e_url else []
        _external_e = bool(_e_urls)

        # Dry-run (use_dummy) must do NO real inference, so it OVERRIDES external E:
        # leave _ext_e None even if endpoint(s) are configured (e.g. a stale
        # E_MODEL_ENDPOINT_URL in the env), so _run_e takes the local path → _gen →
        # _dummy_generate. self._use_dummy was set by the base __init__ above.
        if _external_e and self._use_dummy:
            _shown = ", ".join(u for _, u in _e_urls if u) or "(configured)"
            print(
                "[FLAT-ROLLOUT-V3] use_dummy=true overrides external E "
                f"({_shown}); E will be generated by the dummy, no endpoint is contacted.",
                flush=True,
            )
            _external_e = False
            self._ext_e_fleet = False
            self._ext_e_url = ""

        if _external_e:
            if self.train_on != "mr":
                raise NotImplementedError(
                    f"external E is configured but train_on={self.train_on!r}; external E "
                    "only supports train_on='mr' (no shared tokenizer / logprobs from the "
                    "remote E model, so E rows can't be trained on-policy)."
                )
            # Fail fast on a missing model id: an endpoint with model="" would 4xx on
            # every call (→ on_error_text → no_summary), silently turning the whole run
            # into "external E always fails" instead of erroring at startup. For a fleet,
            # the per-endpoint model defaults to the shared e_model.model, so the shared
            # id (or every per-endpoint override) must be non-empty.
            if self._ext_e_fleet:
                _shared_model = str(ec.get("model") or "").strip()
                for i, ep in enumerate(_fleet_cfg):
                    if not (str((ep or {}).get("model") or "").strip() or _shared_model):
                        raise ValueError(
                            f"external-E fleet endpoint {ep.get('name', i)!r} has no model id and "
                            "e_model.model (the shared default) is empty — set E_MODEL_NAME or a "
                            "per-endpoint model. Every E call would otherwise 4xx into no_summary."
                        )
            elif not str(ec.get("model") or "").strip():
                raise ValueError(
                    "meta_reasoning.e_model.endpoint_url is set (external E) but "
                    "e_model.model is empty — set E_MODEL_NAME (or e_model.model) to the "
                    "remote model id. Every E call would otherwise 4xx into no_summary."
                )
            # Hot-swap safety: each E endpoint and each judge sits behind its own local
            # repoint proxy; two sharing a loopback host:port would let one repoint.sh
            # swap both. Reject E-vs-judge AND (for a fleet) E-vs-E loopback collisions.
            rk = self.config.reward.get("reward_kwargs", {}) or {}
            _judges = [
                (_name, str((rk.get(_name, {}) or {}).get("endpoint_url") or "").strip())
                for _name in ("judge", "val_judge")
            ]
            if self._direction_judge is not None:
                _judges.append(("direction_judge", self._direction_judge.cfg["endpoint_url"]))
            _check_e_proxy_collisions(_e_urls, _judges)

            if self._ext_e_fleet:
                from training.meta_reason_rl.e_model import MultiEndpointEClient

                # A fleet wants per-call failures to surface fast so the breaker can shed
                # load; block_on_failure=True would pin a leaf retrying a dead endpoint
                # forever instead of letting the router reroute. from_config now forces it
                # OFF on every leaf (the fleet owns block-when-all-down), so warn that the
                # configured value is overridden rather than honored.
                if bool(ec.get("block_on_failure", False)):
                    print(
                        "[FLAT-ROLLOUT-V3] WARNING: e_model.block_on_failure=true with a fleet is "
                        "OVERRIDDEN to false on every leaf — a leaf retrying a DEAD endpoint forever "
                        "would stop the circuit breaker/failover from rerouting. The fleet's "
                        "block_when_all_down handles total outages instead.",
                        flush=True,
                    )
                # A validator-tripped replica (quarantined for producing text with no
                # <summary>) can only be re-admitted by a CANARY: a real E prompt whose answer
                # parses. Without one it stays quarantined for the life of the process -- in the
                # 14-node v5 run that left 17/80 replicas after 44 h. Unless the config names its
                # own canary, render one from the ACTIVE E prompt set so it exercises the same
                # template the fleet is validated against. The prompt module is resolved below
                # (self._PE), so this hook fills the routing block lazily at first use.
                routing = dict(ec.get("routing") or {})
                if not routing.get("probe_prompt_validate"):
                    routing["probe_prompt_validate"] = self._DEFAULT_CANARY_SENTINEL
                    ec = {**ec, "routing": routing}
                self._ext_e = MultiEndpointEClient.from_config(ec)
                print(
                    f"[FLAT-ROLLOUT-V3] external-E FLEET: {len(_fleet_cfg)} nodes "
                    f"({', '.join(lbl for lbl, _ in _e_urls)}) -> {len(self._ext_e._eps)} "
                    f"engine endpoints, least-connections routing; validator breaker "
                    f"{self._ext_e.validator_fail_threshold} in a row per replica, failover cap "
                    f"{self._ext_e.validator_failover_max}, canary="
                    f"{'config' if routing.get('probe_prompt_validate') != self._DEFAULT_CANARY_SENTINEL else 'default (rendered from E prompt set)'}.",
                    flush=True,
                )
            else:
                self._ext_e = ExternalEClient(ec)
        else:
            self._ext_e = None
        # Content-level retry for E steps: how many times to (re)generate an E whose
        # response has no clean <summary>...</summary> before giving up (→ None, the
        # exploration is dropped from the frontier). 1 = single shot (old behaviour);
        # default 3.
        #
        # SOUND ONLY WHEN E IS NOT A TRAINED ROW — retrying keeps only the clean-parse
        # response, which is rejection sampling: under mr_e (E rows ARE trained) that
        # would (a) bias the trained E distribution toward clean parses and (b) discard
        # the failed-E rows that mr_e is meant to learn from at reward 0. E is untrained
        # iff external (forced train_on='mr' at init) OR local train_on='mr' (E produces
        # summaries only). So we FORCE e_retries=1 under local mr_e regardless of config.
        _e_retries_cfg = max(1, int(mr.get("e_retries", 3)))
        _e_trained = self._ext_e is None and self.train_on == "mr_e"
        if _e_trained and _e_retries_cfg > 1:
            print(
                "[FLAT-ROLLOUT-V3] e_retries forced to 1 under train_on='mr_e' (local E is a "
                f"trained row; retrying would rejection-sample it). Ignoring e_retries={_e_retries_cfg}.",
                flush=True,
            )
        self.e_retries = 1 if _e_trained else _e_retries_cfg

        # Which corpus's text this policy is asked in (see _init_prompt_set).
        self._init_prompt_set(mr)

        # Triggers default to the resolved prompt set's trigger files; an explicit
        # config value still wins (the base __init__ read mr_trigger / e_trigger
        # but defaulted them to the OLD legacy-scaffold constants).
        self.mr_trigger = mr.get("mr_trigger", self._P.MR_TRIGGER)
        self.e_trigger = mr.get("e_trigger", self._PE.E_TRIGGER)
        self.fa_trigger = mr.get("fa_trigger", self._P.FA_TRIGGER)
        # Now that the E prompt module and trigger are known, materialise the fleet's default
        # canary (placeholder set at fleet construction above).
        self._materialise_default_canary()

        # FA rows can be long (fa_max_tokens). The base set train_resp_len to the max
        # cap over MR (+E) rows; extend that max() with fa_max_tokens so the FA row
        # (appended to br.steps, hence trained) is never truncated by _pad_rows.
        # NB: truncating the FA row would NOT break the importance-sampling tensors
        # (_pad_rows slices tokens and rollout_log_probs in lockstep) — the real harm is
        # that the graded answer lives at the FA tail, so truncation would train a row
        # that no longer contains the answer it was graded on. See FA_TRUNCATION_ISSUE.md.
        if self.train_fa:
            self.train_resp_len = max(self.train_resp_len, self.fa_max_tokens)

        # --- Dry-run (driven by the SINGLE meta_reasoning.use_dummy flag) ---------
        # meta_reasoning.use_dummy is the one switch for a fully-offline dry-run (the
        # base __init__ reads it, falling back to the legacy reward.reward_kwargs.
        # use_dummy). The base already routes the JUDGE to the seeded dummy
        # (self._judge = None + the self._use_dummy path in _run_branch); here it ALSO
        # makes _gen synthesize FORMAT-CORRECT completions instead of calling the
        # engine — every MR/E/FA generation becomes canned text run through the real
        # tokenize→decode→parse path (so a format/tokenization regression still
        # surfaces), all rollouts are dumped to a readable .txt, and an automated
        # format check runs over the parsed structures. One flag → dummy generation +
        # dummy judge together; any configured judge endpoint is overridden.
        self.dummy_rollout = self._use_dummy
        # Layer (1-based) at which a dummy MR stops proposing directions (→ terminate
        # → FA). With max_layers above this, every branch exercises the full
        # MR→fan-out-E→…→terminate→FA path. 0 = never terminate (hit the cap).
        self.dummy_terminate_layer = int(mr.get("dummy_terminate_layer", 2))
        # How many directions a dummy non-terminal MR proposes (exercises fan-out).
        self.dummy_num_directions = int(mr.get("dummy_num_directions", 2))

        # --- Trajectory buffer (prefix-conditioned rollouts) -----------------------
        # See TRAJECTORY_BUFFER_PLAN.md. When enabled, each GRPO group samples a
        # PREFIX of a buffered trajectory (frontier text only) as frozen conditioning
        # context; _run_branch resumes from it, generating only the remaining layers +
        # FA. Fresh completions are written back (the buffer drifts on-policy). The
        # prefix is never a trained row — gradients are over generated tokens only —
        # so the GRPO core / advantage / rm_scores path is untouched.
        self._init_trajectory_buffer(mr)

    def _init_trajectory_buffer(self, mr):
        bcfg = mr.get("buffer", {}) or {}
        self._buffer_enabled = bool(bcfg.get("enable", False))
        # use_dummy is a fully-offline dry-run: it OVERRIDES the buffer (exercise
        # from-scratch generation), mirroring how it overrides external E.
        if self._buffer_enabled and self._use_dummy:
            print("[FLAT-ROLLOUT-V3] use_dummy=true overrides buffer.enable; "
                  "rollouts run from scratch (no prefix), buffer disabled.", flush=True)
            self._buffer_enabled = False
        # readonly: sample prefixes but never write back (offline-prefix ablation).
        self._buffer_readonly = bool(bcfg.get("readonly", False))
        self._buffer_save_with_ckpt = bool(bcfg.get("save_with_checkpoint", True))
        self._buffer_require_on_resume = bool(bcfg.get("require_on_resume", True))
        # Async (Mode 4) persistence is MANAGER-OWNED. The verl rollouter's save_checkpoint
        # CANNOT be monkeypatched (Ray snapshots actor methods into cached executors at
        # actor-load time, so both class-attribute AND executor-cache patches are no-ops for
        # `.remote()` dispatch — verified live). This manager lives in the rollouter and owns
        # the buffer, so it persists it itself: dump the live buffer at save_freq boundaries
        # (_maybe_checkpoint_buffer, driven from _writeback) and reload it on resume
        # (_resume_buffer_from_checkpoint, below). Same buffer_checkpoint core + the SAME
        # {global_step_N}/trajectory_buffer.jsonl path scheme as colocate, so resume is
        # symmetric. Colocate persistence is unchanged (trainer.py flat_fit).
        self._async_training = self.config.get("async_training") is not None
        self._last_buffer_dump_step = -1
        if self._buffer_enabled:
            max_ss = int(bcfg.get("max_sampled_step", 4))
            # A prefix of max_layers layers would leave range(start, max_layers) empty
            # → no generated MR/E rows (only the FA row could train, or nothing under
            # train_fa=false). Keep at least one generated MR step by requiring the
            # prefix cap below max_layers. (sample_prefix also clamps defensively.)
            if max_ss >= self.max_layers:
                raise ValueError(
                    f"meta_reasoning.buffer.max_sampled_step ({max_ss}) must be < "
                    f"max_layers ({self.max_layers}) so every branch generates at least "
                    "one MR layer (a full-depth prefix would train no generated rows)."
                )
            warm = str(bcfg.get("warmstart_path") or "").strip()
            self._buffer_uncovered = str(bcfg.get("uncovered", "empty_prefix") or "empty_prefix")
            if self._buffer_uncovered not in ("error", "empty_prefix"):
                raise ValueError(
                    f"meta_reasoning.buffer.uncovered={self._buffer_uncovered!r} must be "
                    "'error' or 'empty_prefix'.")
            if not warm and self._buffer_uncovered == "error":
                raise ValueError(
                    "meta_reasoning.buffer.enable=true with buffer.uncovered='error' "
                    "requires buffer.warmstart_path (or set buffer.uncovered='empty_prefix' to start cold)."
                )
            self._buffer_max_stored_depth = int(bcfg.get("max_stored_depth", 0) or 0)
            self._buffer = TrajectoryBuffer(
                max_per_problem=int(bcfg.get("max_per_problem", 8)),
                max_sampled_step=max_ss,
                sampled_step_dist=str(bcfg.get("sampled_step_dist", "uniform")),
                evict=str(bcfg.get("evict", "fifo")),
                seed=int(bcfg.get("seed", self._dummy_seed)),
            )
            if warm:
                self._buffer.replace_from_jsonl(warm)
                print(f"[LOrE-RL] trajectory buffer loaded from {warm}: "
                      f"{self._buffer.num_problems()} problems, {len(self._buffer)} trajectories "
                      f"(readonly={self._buffer_readonly})", flush=True)
            else:
                print(f"[LOrE-RL] trajectory buffer initialized empty (cold start, "
                      f"max_sampled_step={max_ss}, readonly={self._buffer_readonly})", flush=True)
            if self._async_training:
                # On resume the checkpointed buffer (its on-policy drift) WINS over the
                # warm-start just loaded above; no-op on a fresh run. (Colocate does the
                # equivalent in trainer.py _load_buffer_checkpoint.)
                self._resume_buffer_from_checkpoint()
        else:
            self._buffer = None

    # ----- prompt set -----

    # Sentinel written into the fleet's routing block when the config names no canary; replaced
    # by a rendered prompt once the E prompt set and trigger are resolved.
    _DEFAULT_CANARY_SENTINEL = "__RENDER_DEFAULT_CANARY__"

    def _materialise_default_canary(self) -> None:
        """Give the E fleet a canary it can re-admit validator-tripped replicas with.

        A replica quarantined for producing text with no ``<summary>`` is only re-admitted when
        a real E prompt's answer re-passes the parser; a liveness ``ping`` never elicits one.
        Unless the config sets ``routing.probe_prompt_validate``, render a trivial problem +
        direction through the ACTIVE E template (``self._PE`` / ``self.e_trigger``), so the
        probe exercises exactly the contract the fleet is validated against. Requires
        ``_init_prompt_set`` and the trigger resolution to have run; a no-op without a fleet or
        when a canary is already configured."""
        fleet = getattr(self, "_ext_e", None)
        if getattr(fleet, "probe_prompt_validate", None) != self._DEFAULT_CANARY_SENTINEL:
            return
        fleet.probe_prompt_validate = self._PE.render_user_e(
            "Compute 2 + 2.",
            getattr(self._PE, "NO_PREV", ""),
            "Add the two numbers and state the result.",
            trigger=self.e_trigger,
        )

    def _init_prompt_set(self, mr: dict) -> None:
        """Bind the prompt modules this run renders with (``meta_reasoning`` subtree).

        ``prompt_set`` picks the MR/FA text and defaults to the class's
        ``default_prompt_set`` — v3 here, v4 in ``MetaReasoningFlatManagerV4`` —
        so the manager class, not a flag, is what selects a lineage.
        ``e_prompt_set`` is separate because the frozen E may be a different
        lineage from the policy: ``same`` (default) asks E in the policy's own
        text, while an explicit ``v3``/``v4`` covers a cross-lineage helper, e.g.
        a v4 policy with a frozen MR_midtrain_9B_v3 executor, which needs the v3
        E trigger because that is the one that spells out the <summary> format.
        """
        configured = str(mr.get("prompt_set", "") or "").strip().lower()
        aliases = {"lore", "v4"}
        if self.lock_prompt_set:
            if configured and configured != self.default_prompt_set and not (
                configured in aliases and self.default_prompt_set in aliases
            ):
                raise ValueError(
                    f"{type(self).__name__} locks prompt_set={self.default_prompt_set!r}; "
                    f"got incompatible prompt_set={configured!r}"
                )
            self.prompt_set = self.default_prompt_set
        else:
            self.prompt_set = configured or self.default_prompt_set
        self._P = resolve_prompt_set(self.prompt_set)
        _e_set = str(mr.get("e_prompt_set", "same") or "same").lower()
        self.e_prompt_set = self.prompt_set if _e_set == "same" else _e_set
        self._PE = self._P if _e_set == "same" else resolve_prompt_set(self.e_prompt_set)
        # The E summary's leading label is corpus-specific and is NOT part of the
        # frontier ("Found:" carries the bare detailed text in both corpora), so it
        # is stripped with the E MODEL's own pattern, not the policy's.
        self._e_summary_label_re = getattr(self._PE, "SUMMARY_LABEL_RE", None)
        if self.prompt_set != "v3" or self.e_prompt_set != "v3":
            print(f"[FLAT-ROLLOUT-V3] prompt set: MR/FA={self._P.__name__} "
                  f"E={self._PE.__name__}", flush=True)

    # ----- dry-run (dummy rollout) generation -----

    def _dummy_generate(self, prompt_ids, max_tokens, role):
        """Synthesize a format-correct completion (no engine call) when
        dummy_rollout is on. Routes on ``role`` and reads CONTEXT from the prompt
        itself (decoded): MR termination keys off the frontier's layer depth, E
        echoes the prompt's ``Direction to explore:`` line. Returns the same
        ``(token_ids, log_probs|None, version)`` tuple a real ``_gen`` would, so the
        rest of the loop (tokenize→decode→parse) runs unchanged."""
        if not getattr(self, "dummy_rollout", False) or role is None:
            return None
        prompt = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
        # Completed-layer depth from the frontier block ONLY (robust to a problem
        # statement that happens to contain "Layer "). The MR being generated is for
        # layer depth+1.
        n_layers = count_frontier_layers(prompt)
        if role == "mr":
            layer_1based = n_layers + 1
            terminate = self.dummy_terminate_layer > 0 and layer_1based >= self.dummy_terminate_layer
            text = dummy_mr_text(layer_1based, self.dummy_num_directions, terminate)
        elif role == "e":
            direction = ""
            marker = "Direction to explore:"
            if marker in prompt:
                # take the marker line (up to the trigger/double-newline that follows)
                tail = prompt.split(marker, 1)[1]
                direction = tail.split("\n\n", 1)[0].strip()
            # Label the synthetic summary the way the E corpus does, at the layer
            # index that corpus would use ("Step 1:" on v3, "Layer 0:" on v4), so
            # the dry-run exercises the real label-stripping path.
            base = getattr(self._PE, "LAYER_BASE", 1)
            text = dummy_e_text(direction, n_layers + 1,
                                label=self._PE.summary_label(n_layers + base))
        elif role == "fa":
            text = self._dummy_fa_text(n_layers)
        else:
            return None
        # Tokenize WITHOUT special tokens so decode(skip_special_tokens=False) returns
        # exactly this text (the parsers run on the decoded string). Truncate to the
        # role's budget, mirroring the engine's max_tokens cap.
        ids = self.tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
        return ids, None, (None, None)

    def _dummy_fa_text(self, n_layers: int) -> str:
        """The dry-run's canned FA completion, in THIS scaffold version's FA format."""
        return dummy_fa_text(n_layers)

    # ----- one branch, fully async (v3: layered, fan-out, separate FA) -----

    async def _run_e(self, br: _BranchV3, frontier_text: str, direction: str,
                     direction_idx: int = 0):
        """Execute one direction. Returns
        ``(e_ids, e_resp, e_lp, e_ver, Exploration|None, e_prompt, e_text)``.

        Mirrors ``inference.lore.orchestrator._run_e``: build the E prompt over the
        CURRENT frontier (shared by all directions in this layer — they fan out from
        the same frontier), generate, and parse a ``<summary>`` into an
        ``Exploration`` (``None`` if no clean summary parsed).

        Two generation backends:
        - **Local (default)**: the on-policy engine via ``_gen``. ``e_ids``/``e_resp``/
          ``e_lp`` are the prompt/response token ids + rollout log-probs (trained under
          ``mr_e``); ``e_ver`` is the weight-version span (Mode-4 staleness;
          ``(None, None)`` in colocate).
        - **External (``self._ext_e``)**: a remote OpenAI-compatible E model. Only the
          response TEXT comes back — no token ids / log-probs / version — so
          ``e_ids = e_resp = e_lp = None`` and ``e_ver = (None, None)``. Valid only
          under ``train_on='mr'`` (enforced at init), where E is never a trained row,
          so the missing tensors are never consumed.

        Both backends retry up to ``self.e_retries`` times until ``extract_summary``
        returns a clean ``<summary>``; on persistent failure ``exp`` is ``None`` (the
        exploration is dropped from the frontier). ``self.e_retries`` is forced to 1 by
        ``__init__`` whenever E is a TRAINED row (local ``train_on='mr_e'``), so the
        rejection-sampling-on-retry effect can only apply when E is untrained (external,
        or local ``train_on='mr'``). The returned E response is the LAST attempt's (so
        the trace/diagnostics reflect what was actually produced).
        """
        e_prompt = self._PE.render_user_e(br.problem, frontier_text, direction, trigger=self.e_trigger)
        external = self._ext_e is not None

        # Tokenize once for the local path (the prompt is identical across retries).
        e_ids = None if external else await self._tokenize(e_prompt)
        e_resp = e_lp = None
        e_ver: tuple = (None, None)
        e_text = ""
        parsed = None
        for _attempt in range(self.e_retries):
            if external:
                # Pass the SAME summary parser the loop below uses as the fleet's
                # acceptance test: a fleet endpoint returning non-empty text that can't
                # produce a <summary> is a bad-but-responsive box; without this the router
                # would count it as a healthy, fast success, let it keep its routing share,
                # and every branch it serves would silently drop to no_summary. The router
                # demotes a validator-rejected payload to a soft failure so it fails over to
                # a healthy sibling and eventually trips the breaker. (No-op for the
                # single-endpoint ExternalEClient — no sibling to route to.)
                e_text = await self._ext_e.generate(
                    e_prompt,
                    validate=lambda t: extract_summary(t) is not None,
                )
            else:
                e_resp, e_lp, e_ver = await self._gen(e_ids, self.e_max_tokens, role="e")
                e_text = self.tokenizer.decode(e_resp, skip_special_tokens=False)
            parsed = extract_summary(e_text, label_re=self._e_summary_label_re)
            if parsed is not None:
                break  # clean summary — stop retrying

        # Length diagnostic, per backend. External uses the POLICY tokenizer for parity
        # with the local path (rough under a different remote vocab); local uses the
        # actual response token count. Off the loop: a full tokenizer pass over a
        # 100-250k-char E text is ~0.1-0.5 s of CPU, and with hundreds completing per
        # wave the freeze watchdog caught the rollouter loop in exactly this call
        # (job 2417411, 2026-09-23). A fast tokenizer releases the GIL, so a thread helps.
        if external:
            import asyncio as _aio
            e_ntok = await _aio.get_running_loop().run_in_executor(None, self._ntok, e_text)
        else:
            e_ntok = len(e_resp)
        br.e_step_lens.append(e_ntok)
        # Truncation: the executor hit its output budget. vLLM stops at exactly
        # e_max_tokens, so treat within TRUNC_EPS of the cap as capped. A remote E
        # served with speculative decoding can overshoot the cap by up to k drafted
        # tokens, so the >= comparison (not ==) is deliberate.
        br.e_n_steps += 1
        if e_ntok >= self.e_max_tokens - _E_TRUNC_EPS:
            br.e_n_truncated += 1

        exp = None
        if parsed is not None:
            exp = Exploration(
                direction_text=direction,
                detailed=parsed["detailed"],
                rationale=parsed["rationale"],
                core_result=parsed["core_result"],
                # The slot this direction held in the MR turn that proposed it.
                # Only matters when a sibling's E fails: v4 keeps the original
                # letter (0a, 0c), v3 re-letters. See prompts.Exploration.
                direction_idx=direction_idx,
            )
        return e_ids, e_resp, e_lp, e_ver, exp, e_prompt, e_text

    async def _judge_generated_directions(self, br, frontier, directions, layer_index):
        judge = getattr(self, "_direction_judge", None)
        if judge is None:
            return
        try:
            result = await judge.score(br.problem, frontier, directions)
        except Exception as exc:  # noqa: BLE001 -- see below; CancelledError is not an Exception
            # STABILITY FIX (2026-09-11, job 2270654 post-mortem; widened 2026-10-11).
            #
            # The original contract let a bounded-retry parse failure RAISE, on the
            # theory that it would abort only this branch group. It does not: this
            # coroutine is awaited inside `_run_branch` -> `_run_branch_group` ->
            # `generate_sequences_single`, which the fully-async rollouter runs as
            # `processor_task` / `generation_task`. An escaping exception kills BOTH,
            # FullyAsyncTaskRunner reads the dead component as "One component
            # completed successfully", and the whole job exits 0. Job 2270654 died
            # that way after 2 steps, with 4 such failures in 1h50m.
            #
            # So: drop this ONE layer from judging (it is then excluded from the
            # penalty average L, exactly like a frozen prefix or terminal MR) and
            # keep the run alive. Counted, not silent - see
            # `direction_judge/unjudged_layers` in _metrics.
            #
            # Not just parse failures: a non-retryable HTTP 4xx surfaces from the judge
            # client as PermissionError, and a burst of OpenAI 403s killed role-ablation
            # job 2531364 the same way (2026-10-10). The correctness judge already turns
            # a 4xx into on_error_score; the direction judge only shapes reward, so the
            # right degradation for ANY failure here is the dropped layer.
            self._direction_judge_failures = getattr(self, "_direction_judge_failures", 0) + 1
            _log.warning(
                "direction judge failed on layer %s after bounded retries (%s); "
                "layer dropped from judging, run continues. total=%s",
                layer_index, exc, self._direction_judge_failures,
            )
            return
        record = {"layer_index": layer_index, "judgment": result["judgment"],
                  "parse_retries": result.get("parse_retries", 0)}
        if br.record:
            record.update(frontier=frontier, directions=list(directions), raw=result.get("content", ""))
        br.direction_judgments.append(record)

    # ----- per-branch seams (overridden by later scaffold versions) -----------

    def _judged_directions(self, dirs: list[str]) -> list[str]:
        """The proposals the direction judge is shown. Here: every one of them,
        including any beyond the execution cap (only the PAYOUT is capped, see
        ``_bonus_direction_cap``)."""
        return list(dirs)

    def _bonus_direction_cap(self) -> int:
        """How many leading directions per layer can earn the progress bonus
        (0 = no cap). Here: the executed set."""
        return int(getattr(self, "max_directions_per_layer", 0))

    def _read_fa(self, br: _BranchV3, fa_text: str) -> None:
        """Turn a decoded FA generation into ``br.terminal_answer`` (left ``None``
        when there is nothing to grade)."""
        _think, ans = split_think(fa_text)
        ans = (ans or "").strip()
        if ans:
            br.terminal_answer = ans

    async def _score_answer(self, br: _BranchV3, judge) -> dict:
        """Grade ``br.terminal_answer`` with the correctness judge."""
        return await judge.score(br.problem, br.rubric, br.reference, br.terminal_answer)

    async def _policy_turn(self, br: _BranchV3, role: str, prompt: str, max_tokens: int):
        """Generate one MR or FA turn. Returns ``(prompt_ids, response_ids, logprobs,
        version, text)``; the caller appends the row to ``br.steps`` at index
        ``len(br.steps)``. Here: the on-policy engine. A subclass may hand a role to
        another generator (meta_reason_rl/v5/role_ablation.py)."""
        ids = await self._tokenize(prompt)
        resp, lp, ver = await self._gen(ids, max_tokens, role=role)
        return ids, resp, lp, ver, self.tokenizer.decode(resp, skip_special_tokens=False)

    def _record_direction_count(self, br, layer_idx, count):
        pass

    def _record_execution_outcomes(self, br, layer_idx, directions, results):
        pass

    async def _frontier_context(self, br, layers):
        """Extension hook for stateful frontier subclasses (stateless by default)."""
        return self._P.render_frontier(layers)

    async def _run_branch(self, br: _BranchV3, judge):  # type: ignore[override]
        # ``br.layers`` is ALREADY seeded with the sampled prefix (frozen frontier
        # from the buffer; empty in the from-scratch path). Generation begins at the
        # layer after the prefix, so the prefix layers contribute NO trained rows —
        # gradients are over generated MR/E/FA only. ``render_frontier`` includes the
        # prefix as context, unchanged.
        layers: list[list[Exploration]] = br.layers
        start = br.prefix_len
        max_layers = self.max_layers
        width = self.max_directions_per_layer
        for layer_i in range(start, max_layers):
            frontier_text = await self._frontier_context(br, layers)
            e_frontier_text = (
                frontier_text if self._PE is self._P else self._PE.render_frontier(layers)
            )
            # --- MR step (always a trained row) ---
            mr_prompt = self._P.render_user_mr(br.problem, frontier_text, trigger=self.mr_trigger)
            _t0 = _time.monotonic()
            mr_ids, mr_resp, mr_lp, mr_ver, mr_text = await self._policy_turn(
                br, "mr", mr_prompt, self.mr_max_tokens)
            br.t_local_s += _time.monotonic() - _t0
            br.steps.append((mr_ids, mr_resp, mr_lp))
            br.step_versions.append(mr_ver)

            dirs = extract_directions(mr_text)
            rec = {"layer": layer_i, "mr_prompt": mr_prompt, "mr_response": mr_text} if br.record else None

            if self.require_closed_think and "</think>" not in mr_text:
                # OVERLONG MR: the turn ran off its token budget mid-reasoning, so
                # nothing in it is a committed output -- direction tags included.
                # Decide this BEFORE the format check, which would otherwise read
                # them as a malformed proposal. No E, no direction judge, no FA.
                br.terminal_mr_len = len(mr_resp)
                br.terminal_mr_text = mr_text
                br.termination = "mr_truncated"
                if rec is not None:
                    br.trace.append(rec)
                break

            if not directions_format_ok(mr_text):
                # FORMAT PENALTY: stray / unclosed / empty <direction> tags, or
                # text outside the blocks. Stop the walk here — no E fan-out, no
                # FA, no judge — and assign format_broken_reward as the absolute
                # branch reward. Whether that is a strict penalty or a tie against
                # judge-0 output is configured deliberately (this run uses 0 reward
                # and no short penalty). An all-broken group still yields advantage
                # 0: group-relative learning cannot punish what it cannot contrast.
                # This must run BEFORE the not-dirs
                # termination branch: broken text with no complete block (e.g.
                # "<direction><direction>") would otherwise pass as a voluntary
                # termination and get judged.
                br.termination = "format_broken"
                br.reward = self.format_broken_reward
                if rec is not None:
                    br.trace.append(rec)
                break

            if not dirs:
                # TERMINATION. v3: the terminal MR is a *rationale* for stopping,
                # NOT the answer. Distinguish a genuine stop (finished thinking →
                # emitted </think>) from a step truncated mid-reasoning by the token
                # cap (no </think>). Only a genuine stop proceeds to the FA step.
                br.terminal_mr_len = len(mr_resp)
                br.terminal_mr_text = mr_text
                br.termination = "terminated" if "</think>" in mr_text else "mr_truncated"
                if rec is not None:
                    br.trace.append(rec)
                break

            # Non-terminal MR (>=1 direction): length / direction diagnostics.
            br.mr_step_lens.append(len(mr_resp))
            br.num_directions.append(len(dirs))
            self._record_direction_count(br, layer_i, len(dirs))
            br.direction_lens.extend(self._ntok(d) for d in dirs)

            # The judge sees the COMPLETE proposed set (including anything beyond
            # the execution cap) against the pre-execution frontier, so its verdict
            # does not depend on E at all -- which is why it can run CONCURRENTLY
            # with the fan-out instead of gating it. Awaiting it in the same gather
            # keeps the ordering guarantee (the judgment is recorded before this
            # layer returns, hence before the reward is assembled) while removing a
            # serialized round-trip from every layer of every branch.
            judged_dirs = self._judged_directions(dirs)

            # --- E steps: FAN OUT over ALL proposed directions (optional cap) ---
            if width and width > 0:
                dirs = dirs[:width]
            _t0 = _time.monotonic()
            _e_tasks = [self._run_e(br, e_frontier_text, d, i) for i, d in enumerate(dirs)]
            if getattr(self, "_direction_judge", None) is not None and getattr(br, "shaping_judge", True):
                # Judge first in the gather so e_out keeps its positional mapping.
                _gathered = await gather_cancel_on_error(
                    self._judge_generated_directions(br, frontier_text, judged_dirs, layer_i),
                    *_e_tasks)
                e_out = _gathered[1:]
            else:
                e_out = await gather_cancel_on_error(*_e_tasks)
            # Now wall-clock for the layer's concurrent work (E + judge), not E alone.
            br.t_e_s += _time.monotonic() - _t0
            layer_exps: list[Exploration] = []
            if rec is not None:
                rec["explorations"] = []
            for e_ids, e_resp, e_lp, e_ver, exp, e_prompt, e_text in e_out:
                # mr_e never combines with external E (init forbids it), so e_resp is a
                # real token list here. _run_e already recorded e_step_lens for both
                # backends (local token count / external policy-tokenized text).
                if self.train_on == "mr_e":
                    br.e_steps.append((e_ids, e_resp, e_lp))
                    br.e_step_versions.append(e_ver)
                if exp is not None:
                    layer_exps.append(exp)
                    br.summary_lens.append(
                        self._ntok(
                            f"{exp.detailed}\n\nRationale: {exp.rationale}" f"\n\nCore result: {exp.core_result}"
                        )
                    )
                if rec is not None:
                    rec["explorations"].append(
                        {
                            "direction": exp.direction_text if exp else None,
                            "e_prompt": e_prompt,
                            "e_response": e_text,
                            "summary_ok": exp is not None,
                        }
                    )
            if rec is not None:
                br.trace.append(rec)

            self._record_execution_outcomes(br, layer_i, dirs, e_out)
            if not layer_exps:
                # Every E step in this layer failed to produce a clean <summary>.
                # mr: drop the whole branch (no rows, excluded from GRPO). mr_e: KEEP
                # it — its MR rows + failed E rows train at reward 0.
                br.termination = "no_summary"
                br.dropped = self.train_on == "mr"
                break
            layers.append(layer_exps)
            if layer_i == max_layers - 1:
                # A cap-completed branch keeps the final MR causally connected to its
                # reward: run its E fan-out, append the resulting full layer, and let
                # FA solve from all ``max_layers`` completed layers. This also matches
                # inference/lore/orchestrator.py.
                br.termination = "completed"
                break

        # Total depth (prefix + generated) and generated-only depth. The prefix
        # layers are frozen context; num_layers_generated is the v3 depth signal for
        # the too-short penalty + metrics (a deep-prefix branch that generates one
        # layer is "short" in generated terms, regardless of total depth).
        br.num_layers_completed = len(layers)
        br.num_layers_generated = len(layers) - br.prefix_len

        # --- SEPARATE final-answer step ---------------------------------------
        # Run FA (and thus grade the branch) when it voluntarily stopped
        # ("terminated") or hit the layer cap ("completed"). mr_truncated /
        # no_summary have no clean read-out → no FA, reward 0. A "terminated"
        # branch with an EMPTY frontier (terminated on layer 0) still has nothing
        # to solve from; treat it like no_directions (reward 0).
        if br.termination in ("terminated", "completed") and layers:
            fa_prompt = self._P.render_user_fa(br.problem, await self._frontier_context(br, layers),
                                               trigger=self.fa_trigger)
            _t0 = _time.monotonic()
            fa_ids, fa_resp, fa_lp, fa_ver, fa_text = await self._policy_turn(
                br, "fa", fa_prompt, self.fa_max_tokens)
            br.t_local_s += _time.monotonic() - _t0
            br.fa_len = len(fa_resp)
            self._read_fa(br, fa_text)
            if self.train_fa:
                # Append as a trained row; _assemble_rows treats br.steps rows as
                # MR-like (trained + advantaged). Record its index so _metrics can
                # relabel it "fa".
                br.fa_step_idx = len(br.steps)
                br.steps.append((fa_ids, fa_resp, fa_lp))
                br.step_versions.append(fa_ver)
            if br.record:
                br.trace.append({"fa_prompt": fa_prompt, "fa_response": fa_text, "final_answer": br.terminal_answer})
        elif br.termination == "terminated" and not layers:
            # Stopped immediately with nothing explored — no gradable answer.
            br.termination = "no_directions"

        # --- judge the terminal answer once (async; overlaps other branches) ---
        # Identical policy to the base manager: judge_reward is RAW correctness
        # (for val); reward starts equal and may get the too-short penalty (train).
        # Branches with no terminal answer keep judge_reward=reward=0.
        if br.terminal_answer is not None:
            if self._use_dummy:
                import random

                seed = f"{self._dummy_seed}:{br.uid}:{br.idx}:{br.terminal_answer[:64]}"
                br.judge_reward = random.Random(hash(seed) & 0xFFFFFFFF).random()
            else:
                res = await self._score_answer(br, judge)
                br.judge_reward = float(res.get("reward", 0.0))
                if br.record:
                    br.judge_content = res.get("content", "")
            br.reward = br.judge_reward
        from training.meta_reason_rl.direction_judge import (
            trajectory_penalties, trajectory_bonus, too_few_directions_fraction)

        _judgments = [record["judgment"] for record in br.direction_judgments]
        br.direction_penalty_components = trajectory_penalties(
            _judgments, getattr(self, "_direction_penalty_weights", (0.0, 0.0)),
        )
        br.direction_penalty_components["too_few_directions_penalty"] = (
            getattr(self, "_too_few_directions_weight", 0.0)
            * too_few_directions_fraction(br.num_directions, getattr(self, "_min_directions", 2))
        )
        br.direction_penalty = sum(br.direction_penalty_components.values())
        # Per-direction progress bonus: summed within a layer, averaged over layers,
        # so it shares the penalty's denominator and does not reward depth by itself.
        bonus = br.progress_bonus if br.progress_bonus is not None else self.active_progress_bonus()
        br.direction_bonus = trajectory_bonus(
            _judgments, bonus,
            max_directions=self._bonus_direction_cap())
        # format_broken_reward is ABSOLUTE and overrides every bonus the earlier
        # layers earned. Without this a branch could emit two good layers, break
        # <direction> syntax, and still score its full bonus -- and because
        # _trained_mr_steps trains ONLY the malformed emission on such a branch,
        # that positive reward landed squarely on the bad row. Measured before the
        # fix: 68% of format_broken branches carried nonzero reward, mean 0.091,
        # max 0.225, against valid judge-0 branches averaging 0.118. The bonus is
        # a MEAN over layers, so bailing out early cost nothing either.
        # br.direction_bonus / _penalty stay populated for the dumps and metrics
        # even when not applied, so the raw judge signal remains inspectable.
        br.direction_shaping_applied = br.termination in SHAPED_TERMINATIONS
        if br.direction_shaping_applied:
            br.reward += br.direction_bonus - br.direction_penalty
        return br

    def set_policy_step(self, step: int) -> None:
        """Training step the rollouts now finishing will be collected for."""
        self._policy_step = int(step)

    def active_progress_bonus(self) -> float:
        """Per-direction bonus in force now: the configured value until
        ``progress_bonus_until_step`` (exclusive), then 0. Directions are still judged
        and logged after the cutoff; only the payout stops."""
        bonus = getattr(self, "_direction_progress_bonus", 0.0)
        until = getattr(self, "_direction_bonus_until_step", None)
        if not bonus or until is None:
            return bonus
        if self._policy_step is None:
            raise RuntimeError("progress_bonus_until_step needs the backend to call set_policy_step")
        return bonus if self._policy_step < until else 0.0

    # ----- entry points: same as base, but build _BranchV3 instances ----------

    def _new_branch(self, *, idx, problem, rubric, reference, uid, record,
                    prefix_layers=None, prefix_len=0, problem_key=None) -> _BranchV3:
        # In a dry-run, RECORD every branch so the rollout dump + format check cover
        # all of them (not just the dump_k sampled ones).
        if getattr(self, "dummy_rollout", False):
            record = True
        # Seed the branch's frontier with the sampled buffer prefix (a fresh copy of
        # the layer list; empty in the from-scratch path). prefix_len marks how many
        # leading layers are frozen context — generation begins after them.
        br = self.branch_cls(idx=idx, problem=problem, rubric=rubric, reference=reference,
                             uid=uid, record=record)
        if prefix_layers:
            br.layers = list(prefix_layers)
        br.prefix_len = int(prefix_len)
        br.problem_key = problem_key
        return br

    def _branch_extra(self, ntb, b, problem, uid, validate, memo) -> dict:
        """Sample ONE buffer prefix per group (memoized by ``uid`` in ``memo``) and
        return it as ``_new_branch`` kwargs. Disabled during validation (val must be
        from-scratch + unbiased) and when the buffer is off. The problem_key is always
        computed so writeback has a key even when prefix_len==0."""
        if self._buffer is None or validate:
            return {}
        key = problem_key(problem)
        if uid not in memo:
            # Each group samples its prefix once; the n rows share it (GRPO contrasts
            # the n divergent continuations from the SAME frozen prefix).
            prefix_layers, sampled_step = self._buffer.sample_prefix(
                key, on_miss=getattr(self, "_buffer_uncovered", "error"))
            memo[uid] = (prefix_layers, sampled_step)
        prefix_layers, sampled_step = memo[uid]
        return {"prefix_layers": prefix_layers, "prefix_len": sampled_step,
                "problem_key": key}

    # ----- trajectory buffer writeback (refresh slots with fresh completions) ------

    def _writeback(self, branches, global_step: int) -> None:
        """Refresh the buffer with this group/batch's fresh completions (plan §4g).
        ALL n clean completions become entries (the slot evicts to max_per_problem).
        Only clean terminations (``terminated`` / ``completed`` — i.e. a branch that
        ran FA and has a usable full frontier) are written; ``dropped`` /
        ``mr_truncated`` / ``no_summary`` / ``no_directions`` / ``format_broken``
        are skipped so a slot is only ever refreshed by usable trajectories and its
        prefix pool stays valid.

        The buffer's key set is INVARIANT (the trainable problem set is fixed; resume +
        the dataset pre-filter rely on it), so writeback only ever REFRESHES an existing
        slot — it must never INSERT a new key. A branch with no ``problem_key``, or one
        whose key isn't already in the buffer, is a bug (every buffer-path branch is
        built with a key via ``_branch_extra``); we SKIP it loudly rather than silently
        grow the key set."""
        if self._buffer is None:
            return
        # Readonly (offline-prefix ablation): sample prefixes but never write back. We
        # still snapshot at save boundaries below so an async readonly run stays resumable
        # under the default save_with_checkpoint/require_on_resume guards — the snapshot is
        # just the (unchanged) warm-start buffer, which resume validates cleanly. Without
        # this, a readonly async run would write actor checkpoints but no buffer snapshot
        # and then hard-fail on resume.
        if self._buffer_readonly:
            self._maybe_checkpoint_buffer(global_step)
            return
        try:
            for br in branches:
                if getattr(br, "dropped", False):
                    continue
                if br.termination not in ("terminated", "completed"):
                    continue
                key = getattr(br, "problem_key", None)
                if not key:
                    print("[FLAT-ROLLOUT-V3] writeback skipped a branch with no "
                          "problem_key (buffer-path branches must carry one).", flush=True)
                    continue
                if not self._buffer.has(key) and \
                        getattr(self, "_buffer_uncovered", "error") != "empty_prefix":
                    # Would create a new slot → grow the trainable set. Refuse under the
                    # default contract. Under buffer.uncovered=empty_prefix the train set
                    # may legitimately carry problems the buffer never saw; their first
                    # clean completion is exactly what should cover them, so insert.
                    print(f"[FLAT-ROLLOUT-V3] writeback skipped key {key!r} absent from "
                          "the buffer (writeback must refresh, never insert a new "
                          "problem).", flush=True)
                    continue
                stored_layers = list(br.layers)
                max_depth = getattr(self, "_buffer_max_stored_depth", 0)
                if max_depth and max_depth > 0:
                    stored_layers = stored_layers[:max_depth]
                self._buffer.update(BufferedTrajectory(
                    key=key,
                    problem=br.problem,
                    layers=stored_layers,
                    termination=br.termination,
                    terminal_answer=br.terminal_answer,
                    reward=br.judge_reward,
                    origin=f"step_{global_step}",
                    version=int(global_step),
                ))
        except Exception as exc:  # noqa: BLE001 — writeback must never kill the rollout
            print(f"[FLAT-ROLLOUT-V3] buffer writeback failed: {exc}", flush=True)
        # Async (Mode 4): persist the just-updated buffer at save_freq boundaries (manager-
        # owned; the rollouter's save_checkpoint can't be hooked under Ray). No-op for
        # colocate / dummy / non-boundary steps. Readonly buffers snapshot via the early
        # return above (unchanged warm-start, but still resumable); only None skips entirely.
        self._maybe_checkpoint_buffer(global_step)

    def _maybe_checkpoint_buffer(self, global_step: int) -> None:
        """Async (Mode 4) ONLY: snapshot the live trajectory buffer into
        ``{default_local_dir}/global_step_{N}/trajectory_buffer.jsonl`` at each ``save_freq``
        boundary, so a resumed async run restores its on-policy drift instead of re-seeding
        from the stale offline warm-start. Colocate persistence stays in ``trainer.py``.

        Manager-owned because verl's ``FullyAsyncRollouter.save_checkpoint`` cannot be
        monkeypatched (Ray actor-method dispatch ignores it). Driven from ``_writeback`` (the
        rollout flow); de-duped per step via ``_last_buffer_dump_step``. Runs on the single
        rollout event loop and ``save_jsonl`` is awaitless, so the snapshot is a consistent
        point-in-time capture. Best-effort: never raises into the rollout."""
        if (not getattr(self, "_async_training", False)
                or getattr(self, "_buffer", None) is None
                or not getattr(self, "_buffer_save_with_ckpt", True)):
            return
        try:
            save_freq = int(self.config.trainer.get("save_freq", 0) or 0)
            if save_freq <= 0 or global_step <= 0 or (global_step % save_freq) != 0:
                return
            if global_step <= getattr(self, "_last_buffer_dump_step", -1):
                return
            self._last_buffer_dump_step = global_step
            import os

            from training.meta_reason_rl.buffer.buffer_checkpoint import buffer_jsonl_path, save_buffer_snapshot
            path = buffer_jsonl_path(self.config.trainer.default_local_dir, global_step)
            # The trainer writes the actor into this same global_step dir, but the manager may
            # reach the boundary first — make the dir so the snapshot never races a missing dir.
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Off the critical path: the synchronous save encoded ~1.4 GB of JSON on the one
            # rollout event loop, freezing it ~6 min per checkpoint (no E response consumed,
            # every aiohttp timer that expired meanwhile fired at once on resume and tripped
            # the fleet breaker on healthy engines -- job 2413941, 2026-09-23). The async
            # variant snapshots the store synchronously at task start (so a concurrent
            # _writeback still cannot interleave) and yields between write chunks.
            import asyncio
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is None:
                save_buffer_snapshot(self, path, log_prefix="[ASYNC-ROLLOUTER]")
            else:
                prev = getattr(self, "_buffer_save_task", None)
                if prev is not None and not prev.done():
                    print("[ASYNC-ROLLOUTER] previous buffer snapshot still writing; "
                          f"step {global_step} snapshot queued behind it", flush=True)
                self._buffer_save_task = loop.create_task(
                    self._save_buffer_async(path, global_step, prev))
        except Exception as exc:  # noqa: BLE001 — persistence must never kill the rollout
            print(f"[ASYNC-ROLLOUTER] buffer checkpoint dump failed at step "
                  f"{global_step}: {exc}", flush=True)

    async def _save_buffer_async(self, path: str, global_step: int, prev) -> None:
        """Task body for the cooperative buffer snapshot (see ``_maybe_checkpoint_buffer``).
        Waits for an earlier snapshot task so two writes never interleave on disk; the store
        copy happens inside ``save_jsonl_async`` before its first await."""
        if prev is not None and not prev.done():
            try:
                await prev
            except Exception:  # noqa: BLE001
                pass
        buf = getattr(self, "_buffer", None)
        if buf is None:
            return
        try:
            await buf.save_jsonl_async(path)
            print(f"[ASYNC-ROLLOUTER] saved trajectory buffer → {path} "
                  f"({buf.num_problems()} problems, {len(buf)} trajectories)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[ASYNC-ROLLOUTER] buffer checkpoint save failed at step "
                  f"{global_step}: {exc}", flush=True)

    def _resume_buffer_from_checkpoint(self) -> None:
        """Async (Mode 4) ONLY: on resume, replace the just-loaded offline warm-start with the
        CHECKPOINTED buffer (its accumulated drift). No-op on a fresh run (no checkpoint dir).
        Integrity gates (key_algo / coverage / ``require_on_resume``) are enforced by
        ``load_buffer_snapshot`` and propagate — a bad/missing snapshot HARD-FAILS the resume
        (the intended loud failure, not a silent re-seed)."""
        from training.meta_reason_rl.buffer.buffer_checkpoint import (
            load_buffer_snapshot,
            resolve_resume_buffer_path,
            train_problem_keys,
        )
        path = resolve_resume_buffer_path(self.config)
        if path is None:
            return  # fresh run → keep the warm-start loaded above
        load_buffer_snapshot(self, path, train_keys=train_problem_keys(self.config),
                             uncovered=getattr(self, "_buffer_uncovered", "error"),
                             log_prefix="[ASYNC-ROLLOUTER]")

    # ----- dry-run dump: readable .txt of all rollouts + automated format check ----

    def _dump(self, branches, global_step, append: bool = False, tag: str = "", extra=None):
        # Keep the base JSONL dump behaviour, then (dry-run only) also write a
        # human-readable .txt of every recorded branch and run the format check.
        super()._dump(branches, global_step, append=append, tag=tag, extra=extra)
        if tag or not getattr(self, "dummy_rollout", False):
            return
        try:
            import os

            recorded = [br for br in branches if getattr(br, "record", False)]
            if not recorded:
                return
            os.makedirs(self._dump_dir, exist_ok=True)
            txt_path = os.path.join(self._dump_dir, f"dummy_rollouts_step_{global_step:05d}.txt")
            # Run the automated format check over PARSED structures (not the text).
            # Pass the dry-run knobs so it also asserts the EXPECTED shape (fan-out
            # width + termination depth) — catching a corrupted layer-depth inference.
            # Effective fan-out = dummy_num_directions, capped by max_directions_per_layer.
            cap = self.max_directions_per_layer
            eff_dirs = self.dummy_num_directions if cap <= 0 else min(self.dummy_num_directions, cap)
            # Shape assertions only hold when the branch can actually terminate
            # voluntarily (cap >= terminate layer); otherwise it hits 'completed'.
            eff_term = self.dummy_terminate_layer if self.max_layers >= self.dummy_terminate_layer else None
            all_problems: list[str] = []
            for br in recorded:
                all_problems.extend(
                    check_dummy_branch_format(br, expect_directions=eff_dirs, expect_terminate_layer=eff_term)
                )
            with open(txt_path, "a" if append else "w") as f:
                f.write(render_dummy_header(recorded, all_problems))
                for br in recorded:
                    f.write(render_dummy_branch(br))
            verdict = "PASS" if not all_problems else f"FAIL ({len(all_problems)} issue(s))"
            print(
                f"[FLAT-ROLLOUT-V3] dry-run: {len(recorded)} rollout(s) → {txt_path} " f"| format check {verdict}",
                flush=True,
            )
            if all_problems:
                # Surface loudly: a dry-run that fails the format check is the whole
                # point of the feature. Print the first handful.
                for p in all_problems[:20]:
                    print(f"[FLAT-ROLLOUT-V3]   FORMAT ISSUE: {p}", flush=True)
        except Exception as exc:  # noqa: BLE001  -- diagnostics must never kill training
            print(f"[FLAT-ROLLOUT-V3] dry-run dump failed: {exc}", flush=True)

    # ----- metrics: relabel FA rows + report too-short on LAYER count ----------

    def _prepare_rows(self, branches) -> dict:
        """Inherited assembly, then relabel each branch's FA row ``row_role="fa"``.

        ``br.fa_step_idx`` marks the FA row's position within ``br.steps``; the base
        loop labels every ``br.steps`` row ``"mr"``. We post-process ``row_role`` so
        downstream metrics / logging can distinguish FA from MR rows. Per-branch
        advantages are unchanged; each backend serializes the resulting rows.
        """
        a = super()._prepare_rows(branches)
        # The base built rows in branch-major order: for each live branch, all
        # br.steps (role "mr") then, in mr_e, all br.e_steps (role "e"). Walk the
        # same order to find the absolute index of each branch's FA row.
        live = a["live"]
        role = a["row_role"]
        batching_role = list(role)
        cursor = 0
        for br in live:
            trained_mr = self._trained_mr_steps(br)
            trained_indices = [s for s, _row in trained_mr]
            fa_step_idx = getattr(br, "fa_step_idx", None)
            if fa_step_idx in trained_indices:
                role[cursor + trained_indices.index(fa_step_idx)] = "fa"
            for offset, s in enumerate(trained_indices):
                kind = "continue_mr"
                if s == fa_step_idx:
                    kind = "fa"
                elif br.termination == "format_broken" and s == len(br.steps) - 1:
                    kind = "malformed_mr"
                elif br.terminal_mr_len is not None and s == (fa_step_idx - 1 if fa_step_idx is not None else len(br.steps) - 1):
                    kind = self.terminal_mr_kinds.get(br.termination, "mr")
                batching_role[cursor + offset] = kind
            cursor += len(trained_mr)
            cursor += len(self._trained_e_steps(br))
        a["batching_role"] = batching_role
        return a

    def _trained_mr_steps(self, br):
        """Train only the malformed emission on a format-broken branch.

        A direction-format failure is local to the MR response that emitted the bad
        syntax. Earlier generated MR rows remain part of the saved trajectory and of
        the malformed row's prompt, but they must not inherit its format reward.
        """
        if br.termination == "format_broken":
            if not br.steps:
                return []
            s = len(br.steps) - 1
            return [(s, br.steps[s])]
        return super()._trained_mr_steps(br)

    def _trained_e_steps(self, br):
        """A format-broken branch trains no earlier E rows; only its bad MR row."""
        if br.termination == "format_broken":
            return []
        return super()._trained_e_steps(br)

    def _is_too_short(self, br) -> bool:
        """Whether v3 applies the dynamic short-trajectory penalty.

        Length keys off the total COMPLETED-layer depth (frozen prefix + generated),
        NOT the generated count. A frontier is exactly as deep whether its early layers
        came from a frozen buffer prefix or were freshly generated, so a deep terminate
        must not be penalized merely because most of its depth was prefixed.

        As in the base scaffold, shortness alone is insufficient: the RAW judge reward
        must also be strictly below ``short_penalty_judge_reward_threshold``. This lets
        a shallow full-credit answer remain efficient while encouraging longer
        exploration for shallow answers the judge finds imperfect.
        """
        completed = getattr(br, "num_layers_completed", 0)
        return (
            br.termination == "terminated"
            and completed <= self.short_penalty_max_steps
            and br.judge_reward < self.short_penalty_judge_reward_threshold
        )

    def _metrics(self, branches, live, rows_per_branch) -> dict[str, float]:
        """Base metrics + v3-specific termination fractions and FA-row accounting.

        The base ``_metrics`` reports the OLD termination labels (``natural_end`` etc.)
        and counts every ``br.steps`` row as MR — but v3 uses ``terminated`` /
        ``completed`` / ``mr_truncated`` and folds the FA row into ``br.steps``. We
        keep the base output (so nothing the trainer expects vanishes) and add v3 keys
        plus a corrected MR-vs-FA split.
        """
        import numpy as np
        from collections import Counter

        m = super()._metrics(branches, live, rows_per_branch)
        from training.meta_reason_rl.direction_judge import CATEGORIES, too_few_directions_fraction

        records = [r for br in branches for r in br.direction_judgments]
        judgments = [r["judgment"] for r in records]
        classifications = [d["category"] for j in judgments for d in j["directions"]]
        m["direction_judge/layers"] = float(len(judgments))
        m["direction_judge/directions"] = float(len(classifications))
        m["direction_judge/parse_retries"] = float(sum(r.get("parse_retries", 0) for r in records))
        if classifications:
            for category in CATEGORIES:
                m[f"direction_judge/{category}_frac"] = classifications.count(category) / len(classifications)
        # Per-direction progress drives the bonus, so track it at both grains: the
        # share of DIRECTIONS that progress, and the share of LAYERS where all of
        # them did. `progresses` now folds in within-layer overlap, so a falling
        # progress_frac at a rising directions-per-layer means the extra proposals
        # are duplicating earlier ones rather than adding anything.
        progresses = [d["progresses"] for j in judgments for d in j["directions"]]
        if progresses:
            m["direction_judge/progress_frac"] = sum(progresses) / len(progresses)
        if judgments:
            m["direction_judge/all_progress_layer_frac"] = sum(
                all(d["progresses"] for d in j["directions"]) for j in judgments) / len(judgments)
            m["direction_judge/progressing_directions_per_layer"] = sum(
                sum(d["progresses"] for d in j["directions"]) for j in judgments) / len(judgments)
        m["reward/direction_penalty_mean"] = sum(br.direction_penalty for br in live) / max(len(live), 1)
        # APPLIED bonus: a format_broken / mr_truncated branch has a computed bonus
        # that never reaches its reward, so averaging the raw value over `live` reads
        # ~15% high and makes the absolute-format-reward fix look like it did nothing.
        m["reward/direction_bonus_mean"] = sum(
            getattr(br, "direction_bonus", 0.0) for br in live
            if getattr(br, "direction_shaping_applied", False)) / max(len(live), 1)
        m["direction_judge/bonus_earned_mean"] = sum(
            getattr(br, "direction_bonus", 0.0) for br in live) / max(len(live), 1)
        m["direction_judge/shaping_applied_frac"] = sum(
            bool(getattr(br, "direction_shaping_applied", False)) for br in live) / max(len(live), 1)
        counts = [n for br in branches for n in br.num_directions]
        m["direction_judge/too_few_directions_frac"] = too_few_directions_fraction(
            counts, getattr(self, "_min_directions", 2))
        m["direction_judge/min_directions"] = float(getattr(self, "_min_directions", 2))
        # Layers dropped because the judge could not be parsed after bounded
        # retries. These are excluded from the penalty average L, so a rising
        # count means the shaping is measured over a shrinking sample.
        m["direction_judge/unjudged_layers"] = float(getattr(self, "_direction_judge_failures", 0))
        # Only the deterministic minimum-count component remains a penalty.
        for key in ("too_few_directions_penalty",):
            m[f"reward/{key}_mean"] = sum(br.direction_penalty_components.get(key, 0) for br in live) / max(len(live), 1)
        N = len(branches)
        term = Counter(br.termination for br in branches)
        # v3 never emits the base "natural_end" label (it uses terminated/completed/
        # mr_truncated), so drop that inherited-but-always-zero panel.
        m.pop("flat_rollout/term_natural_end_frac", None)
        m["flat_rollout/term_terminated_frac"] = term.get("terminated", 0) / max(N, 1)
        m["flat_rollout/term_completed_frac"] = term.get("completed", 0) / max(N, 1)
        m["flat_rollout/term_mr_truncated_frac"] = term.get("mr_truncated", 0) / max(N, 1)
        m["flat_rollout/term_no_summary_frac"] = term.get("no_summary", 0) / max(N, 1)
        m["flat_rollout/term_no_directions_frac"] = term.get("no_directions", 0) / max(N, 1)
        m["flat_rollout/term_format_broken_frac"] = term.get("format_broken", 0) / max(N, 1)
        # Correct the MR/FA split: br.steps includes the FA row when train_fa.
        n_fa = sum(
            1 for br in live
            if getattr(br, "fa_step_idx", None) in [s for s, _row in self._trained_mr_steps(br)]
        )
        n_mr_true = sum(len(self._trained_mr_steps(br)) for br in live) - n_fa
        m["flat_rollout/n_fa_rows"] = float(n_fa)
        m["flat_rollout/n_mr_rows"] = float(n_mr_true)
        # Completed-layer depth (v3's real depth signal; base avg_branch_len_steps now
        # counts MR+FA+E rows, which is noisier for v3).
        depths = [getattr(br, "num_layers_completed", 0) for br in live]
        if depths:
            m["flat_rollout/avg_layers_completed"] = float(np.mean(depths))
        # --- trajectory-buffer diagnostics (only when the buffer is active) ---
        if getattr(self, "_buffer", None) is not None:
            prefixes = [getattr(br, "prefix_len", 0) for br in live]
            gen = [getattr(br, "num_layers_generated", 0) for br in live]
            if prefixes:
                m["flat_rollout/avg_prefix_len"] = float(np.mean(prefixes))
                m["flat_rollout/avg_layers_generated"] = float(np.mean(gen))
                # fraction of branches that actually started from a non-empty prefix
                m["flat_rollout/prefixed_frac"] = (
                    sum(1 for p in prefixes if p > 0) / max(len(prefixes), 1))
            m.update(self._buffer.stats())
        # --- external-E fleet diagnostics (only when a multi-endpoint router is active) ---
        _ext_e = getattr(self, "_ext_e", None)
        if _ext_e is not None and hasattr(_ext_e, "stats"):
            try:
                m.update(_ext_e.stats())
            except Exception:  # noqa: BLE001 — telemetry must never break a step
                pass
        return m

    def _length_metrics(self, branches) -> dict[str, float]:
        """Base length diagnostics + FA response length."""
        m = super()._length_metrics(branches)
        fa = [br.fa_len for br in branches if getattr(br, "fa_len", None) is not None]
        m.update(self._stat("response_length/fa_step", fa))
        # The aggregate terminal-MR metric includes truncated/other endings.
        # Keep genuine stopping lengths separately for minibatching experiments.
        for reason in ("terminated", "mr_truncated", "no_directions"):
            lengths = [br.terminal_mr_len for br in branches
                       if br.termination == reason and br.terminal_mr_len is not None]
            m.update(self._stat(f"response_length/terminal_mr_{reason}", lengths))
        return m
