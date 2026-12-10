"""Judge-reward breakdowns for the v5 run. Pure functions over branch objects.

``judge_reward`` means exactly one thing here: the judge's own normalised score for
an answer it actually graded. A branch the judge never saw (format-broken, overlong,
no summary, ...) has no judge reward -- it is LEFT OUT of these means rather than
counted as 0, and no bonus or penalty is ever folded in. The shaped training signal
is reported separately as ``reward/reward_mean``, which does include those branches.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable

import numpy as np

_KEY_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def metric_key(name: Any) -> str:
    """A dataset value (``STOC_2026``, ``Novel Problem``) as a metric-path segment."""
    return _KEY_RE.sub("_", str(name or "").strip()).strip("_") or "unknown"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def judge_reward_metrics(branches: Iterable[Any]) -> dict[str, float]:
    """``reward/judge_reward_*`` over JUDGED branches: overall, per ``score_type``,
    per ``source``. A key is emitted only when it has at least one judged branch, so
    a group (one problem, hence one type and one source) reports only its own keys
    and the trainer's per-key mean across groups stays a mean over the right groups.

    That trainer-side mean weights GROUPS equally, not branches: a group with three
    judged branches counts as much as one with eight. Groups are the same size and
    lose only their faulted branches, so the two differ little; ``judged_frac`` shows
    by how much the denominators vary.
    """
    branches = list(branches)
    judged = [br for br in branches if getattr(br, "judged", False)]
    asked = [br for br in branches if getattr(br, "terminal_answer", None) is not None]
    out: dict[str, float] = {"reward/judged_frac": len(judged) / max(len(branches), 1)}
    if asked:
        # Judge asked, nothing gradable came back (unparseable reply / 4xx).
        out["reward/judge_error_frac"] = (len(asked) - len(judged)) / len(asked)
    if not judged:
        return out
    out["reward/judge_reward_mean"] = _mean([br.judge_reward for br in judged])
    # Saturated groups (every judged branch wrong / every one full marks), per uid.
    # Unjudged branches say nothing about the judge and do not break a streak.
    groups: dict[Any, list[float]] = defaultdict(list)
    for br in judged:
        groups[br.uid].append(br.judge_reward)
    out["reward/all_zero_judge_frac"] = sum(
        all(r <= 1e-9 for r in rs) for rs in groups.values()) / len(groups)
    out["reward/all_full_judge_frac"] = sum(
        all(r >= 0.999 for r in rs) for rs in groups.values()) / len(groups)
    by_type: dict[str, list[float]] = defaultdict(list)
    by_source: dict[str, list[float]] = defaultdict(list)
    for br in judged:
        by_type[metric_key(br.score_type)].append(br.judge_reward)
        by_source[metric_key(br.source)].append(br.judge_reward)
    for name, values in by_type.items():
        out[f"reward/judge_reward_{name}_mean"] = _mean(values)
    for name, values in by_source.items():
        out[f"reward/judge_reward_source/{name}_mean"] = _mean(values)
    return out


def entropy_estimates(branches: Iterable[Any]) -> dict[str, float]:
    """``flat_rollout/{mr,fa}_entropy_est``: per-role policy entropy, estimated from the
    rollout's own sampled-token log-probs as the token-mean of ``-log p(x_t)``.

    For tokens sampled from the policy itself that mean is an unbiased Monte Carlo
    estimate of the mean per-token entropy, ``E_{x~p}[-log p(x)] = H(p)``, and a batch
    holds millions of tokens. It needs nothing from the trainer, which only reports
    the entropy of all trained rows together (``actor/actor/entropy_loss``). Read it
    with two caveats: it is exact only while rollouts sample the raw distribution
    (temperature = top_p = 1, no top_k, as this recipe runs), and it measures the
    ROLLOUT engine's policy, up to a parameter version behind the trainer's.

    Every generated MR / FA turn counts, trained or not; frozen buffer-prefix layers
    have no generation. Nothing is emitted without log-probs (dry runs).
    """
    totals = {"mr": [0.0, 0], "fa": [0.0, 0]}
    for br in branches:
        fa_idx = getattr(br, "fa_step_idx", None)
        for idx, (_prompt, _response, logprobs) in enumerate(br.steps):
            if not logprobs:
                continue
            values = np.asarray(logprobs, dtype=np.float64)
            values = values[np.isfinite(values)]
            bucket = totals["fa" if idx == fa_idx else "mr"]
            bucket[0] -= float(values.sum())
            bucket[1] += int(values.size)
    return {f"flat_rollout/{role}_entropy_est": total / count
            for role, (total, count) in totals.items() if count}


def over_cap_fraction(direction_counts: list[int], cap: int) -> float | None:
    """Share of MR steps proposing MORE than ``cap`` directions. ``None`` when there
    is no cap (``cap <= 0``) or no MR step to count."""
    if cap <= 0 or not direction_counts:
        return None
    return sum(n > cap for n in direction_counts) / len(direction_counts)


__all__ = ["metric_key", "judge_reward_metrics", "entropy_estimates", "over_cap_fraction"]
