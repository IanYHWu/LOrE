"""Canonical v4 SFT assembler with selection and audit accounting."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .parsing import stable_hash
from .rendering import render_user_e, render_user_fa, render_user_mr, summary_block
from .schema import RECOVERABLE_INCOMPLETE_REASONS


@dataclass
class BuildPolicy:
    min_score: float = 0.75
    require_termination: bool = True
    allow_uncertain_f0: bool = False
    tokenizer: str = ""
    tokenizer_revision: str = ""
    max_tokens: int = 65536


@dataclass
class BuildStats:
    included_trajectories: int = 0
    rows_by_type: Counter[str] = field(default_factory=Counter)
    exclusions: Counter[str] = field(default_factory=Counter)
    rows_by_model: Counter[str] = field(default_factory=Counter)
    rows_by_source: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "included_trajectories": self.included_trajectories,
            "rows_by_type": dict(self.rows_by_type),
            "exclusions": dict(self.exclusions),
            "rows_by_model": dict(self.rows_by_model),
            "rows_by_source": dict(self.rows_by_source),
        }


def _read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def normalized_bundle_score(bundle: dict[str, Any]) -> float | None:
    judge = bundle.get("final_judge") or {}
    score = judge.get("score")
    if score is None:
        return None
    score = float(score)
    scale = str(judge.get("score_scale", "")).lower().strip()
    numbers = [float(value) for value in re.findall(r"\d+(?:\.\d+)?", scale)]
    if len(numbers) >= 2 and numbers[-1] > numbers[0]:
        normalized = (score - numbers[0]) / (numbers[-1] - numbers[0])
        return max(0.0, min(normalized, 1.0))
    return score if 0 <= score <= 1 else None


def trajectory_exclusion_reason(
    bundle: dict[str, Any], policy: BuildPolicy
) -> str | None:
    """Return the canonical reason a trajectory cannot enter the SFT corpus.

    Collection resume and audit tools use this same predicate so that
    "complete" means assemblable under the run's build policy, rather than
    merely having reached the end of the online loop.
    """

    outcome = bundle["outcome"]
    active_state_reason = bundle.get("_active_state_reason")
    if active_state_reason:
        return str(active_state_reason)
    validity = (bundle.get("f0") or {}).get("validity")
    score = normalized_bundle_score(bundle)
    allowed_validities = {"valid"}
    if policy.allow_uncertain_f0:
        allowed_validities.add("uncertain")
    if validity not in allowed_validities:
        return f"f0_{validity or 'missing'}"
    terminated = bool(outcome.get("terminated"))
    outcome_reason = str(outcome.get("excluded_reason") or "")
    if outcome_reason and outcome_reason not in RECOVERABLE_INCOMPLETE_REASONS:
        return f"outcome_{outcome_reason}"
    if policy.require_termination and not terminated:
        return "incomplete"
    if not terminated:
        if outcome_reason not in RECOVERABLE_INCOMPLETE_REASONS:
            return "invalid_incomplete_outcome"
        has_retained_frontier = any(
            review.get("retain") and review.get("summary")
            for layer in bundle.get("layers", [])
            for review in (layer.get("f4") or {}).get("reviews", [])
        )
        if not has_retained_frontier:
            return "incomplete_without_retained_frontier"
    final_answer = bundle.get("final_answer") or {}
    if (
        final_answer.get("parse_error")
        or not str(final_answer.get("answer") or "").strip()
    ):
        return "invalid_final_answer"
    final_judge = bundle.get("final_judge") or {}
    if final_judge.get("parse_error"):
        return "invalid_final_judge"
    if score is None:
        return "unscored"
    if score < policy.min_score:
        return "low_final_score"
    if terminated:
        termination = bundle.get("termination_target") or {}
        if termination.get("parse_error") or not termination.get("assistant_target"):
            return "invalid_termination_target"
    expected_mr_layers = {
        int(layer["layer_idx"])
        for layer in bundle.get("layers", [])
        if any(
            review.get("retain") and review.get("summary")
            for review in (layer.get("f4") or {}).get("reviews", [])
        )
    }
    valid_mr_layers = {
        int(row["key"]["layer_idx"])
        for row in bundle.get("mr_targets", [])
        if not row.get("parse_error") and row.get("assistant_target")
    }
    if not expected_mr_layers <= valid_mr_layers:
        return "invalid_mr_target"
    return None


def active_state_reason(
    bundle: dict[str, Any], state: dict[str, Any] | None
) -> str | None:
    """Bind a trajectory to the current collection corpus snapshot."""

    if state is None:
        return None
    problem = bundle.get("problem") or {}
    outcome = bundle.get("outcome") or {}
    problem_id = str(problem.get("problem_id", outcome.get("problem_id", "")))
    active = (state.get("problems") or {}).get(problem_id)
    if active is None:
        return "not_in_active_input"
    if not active.get("eligible"):
        return str(active.get("reason") or "f0_filtered")
    if active.get("problem_hash") != stable_hash(problem):
        return "stale_problem_input"
    if active.get("f0_record_hash") != stable_hash(bundle.get("f0") or {}):
        return "stale_f0_analysis"

    # Schema-v2 snapshots enumerate the exact trajectory corpus. This prevents
    # lowering trajectories_per_problem from leaving old sibling traces active.
    expected = active.get("expected_trajectories")
    if isinstance(expected, list):
        identity = (
            str(outcome.get("trajectory_id", "")),
            str(outcome.get("version_id", "main")),
        )
        allowed = {
            (str(row.get("trajectory_id", "")), str(row.get("version_id", "main")))
            for row in expected
            if isinstance(row, dict)
        }
        if identity not in allowed:
            return "not_in_active_trajectories"
    return None


def _model(record: dict[str, Any]) -> str:
    model = record.get("model") or {}
    if isinstance(model, dict):
        return str(model.get("model", "unknown"))
    return "unknown"


def _row(
    *,
    row_id: str,
    trace_type: str,
    problem_id: str,
    trajectory_id: str,
    version_id: str,
    layer_idx: int,
    messages: list[dict[str, str]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "row_id": row_id,
        "trace_type": trace_type,
        "problem_id": problem_id,
        "trajectory_id": trajectory_id,
        "version_id": version_id,
        "layer_idx": layer_idx,
        "messages": messages,
        "metadata": metadata,
    }


def rows_for_bundle(bundle: dict[str, Any]) -> Iterator[dict[str, Any]]:
    problem_record = bundle["problem"]
    problem = problem_record["problem"]
    problem_id = problem_record["problem_id"]
    outcome = bundle["outcome"]
    trajectory_id = outcome["trajectory_id"]
    version_id = outcome.get("version_id", "main")
    score = normalized_bundle_score(bundle)
    mr_by_layer = {
        int(row["key"]["layer_idx"]): row for row in bundle.get("mr_targets", [])
    }

    for layer in bundle.get("layers", []):
        layer_idx = int(layer["layer_idx"])
        frontier_before = layer["frontier_before"]
        mr = mr_by_layer.get(layer_idx)
        if mr and not mr.get("parse_error") and mr.get("assistant_target"):
            yield _row(
                row_id=f"{problem_id}:{trajectory_id}:{version_id}:mr:{layer_idx}",
                trace_type="mr",
                problem_id=problem_id,
                trajectory_id=trajectory_id,
                version_id=version_id,
                layer_idx=layer_idx,
                messages=[
                    {
                        "role": "user",
                        "content": render_user_mr(problem, frontier_before),
                    },
                    {"role": "assistant", "content": mr["assistant_target"]},
                ],
                metadata={
                    "guided": bool(layer.get("guided")),
                    "budgeted_exploration": bool(layer.get("search_context")),
                    "termination_deferred_after_layer": bool(
                        layer.get("termination_deferred")
                    ),
                    "selected_candidate_ids": mr.get("selected_candidate_ids", []),
                    "normalized_final_score": score,
                    "model": (mr.get("deliberation_model") or {}).get("model", ""),
                },
            )

        executions = {row["candidate_id"]: row for row in layer.get("executions", [])}
        for review in (layer.get("f4") or {}).get("reviews", []):
            if not review.get("retain") or not review.get("summary"):
                continue
            # Allow-list rather than deny-list: an unrecognised contribution
            # (normalised to `other`) must not fall through into training data
            # just because it is not on a list of known-bad values. Only a
            # result F4 positively classified as useful becomes an E row.
            if review.get("contribution") not in {
                "new_information",
                "closes_gap",
                "correction_or_stronger",
                "independent_verification",
                "useful_negative",
            }:
                continue
            execution = executions.get(review["candidate_id"])
            if not execution or execution.get("parse_error"):
                continue
            summary = review["summary"]
            representative_cot = (execution.get("report") or "").strip()
            if not representative_cot:
                continue
            # The backend's pre-</think> reasoning is private scratch.  Train
            # only on the deliberate durable execution report it emitted after
            # that boundary, wrapped as the representative execution CoT.
            assistant = f"<think>\n{representative_cot}\n</think>\n\n" + summary_block(
                layer_idx=layer_idx,
                detailed_summary=summary["detailed_summary"],
                rationale=summary["rationale"],
                core_result=summary["core_result"],
            )
            direction_idx = int(execution["key"].get("direction_idx", -1))
            yield _row(
                row_id=(
                    f"{problem_id}:{trajectory_id}:{version_id}:e:"
                    f"{layer_idx}:{direction_idx}"
                ),
                trace_type="e",
                problem_id=problem_id,
                trajectory_id=trajectory_id,
                version_id=version_id,
                layer_idx=layer_idx,
                messages=[
                    {
                        "role": "user",
                        "content": render_user_e(
                            problem,
                            frontier_before,
                            execution["direction"],
                        ),
                    },
                    {"role": "assistant", "content": assistant},
                ],
                metadata={
                    "guided": bool(execution.get("guided")),
                    "budgeted_exploration": bool(layer.get("search_context")),
                    "candidate_id": execution["candidate_id"],
                    "contribution": review.get("contribution"),
                    "normalized_final_score": score,
                    "model": (execution.get("model") or {}).get("model", ""),
                },
            )

    final_answer = bundle.get("final_answer") or {}
    if final_answer.get("answer") and not final_answer.get("parse_error"):
        # ``answer`` is the deliberately extracted post-</think> durable text.
        # Never train on the provider's raw response, which can contain private
        # DeepSeek reasoning reconstructed by the client.
        assistant = final_answer["answer"].strip()
        yield _row(
            row_id=f"{problem_id}:{trajectory_id}:{version_id}:fa",
            trace_type="fa",
            problem_id=problem_id,
            trajectory_id=trajectory_id,
            version_id=version_id,
            layer_idx=int(outcome["final_layer"]),
            messages=[
                {
                    "role": "user",
                    "content": render_user_fa(problem, final_answer["frontier"]),
                },
                {"role": "assistant", "content": assistant},
            ],
            metadata={
                "terminated": bool(outcome["terminated"]),
                "productive_layers": int(outcome.get("productive_layers", 0)),
                "minimum_layers": int(outcome.get("minimum_layers", 0)),
                "minimum_layers_waived": bool(outcome.get("minimum_layers_waived")),
                "minimum_waiver_reason": outcome.get("minimum_waiver_reason", ""),
                "normalized_final_score": score,
                "model": _model(final_answer),
            },
        )

    termination = bundle.get("termination_target")
    if (
        outcome.get("terminated")
        and termination
        and not termination.get("parse_error")
        and termination.get("assistant_target")
    ):
        target = termination["assistant_target"]
        if "<terminate" in target.lower() or "<direction" in target.lower():
            raise ValueError("termination target contains a forbidden v4 tag")
        yield _row(
            row_id=f"{problem_id}:{trajectory_id}:{version_id}:termination",
            trace_type="termination",
            problem_id=problem_id,
            trajectory_id=trajectory_id,
            version_id=version_id,
            layer_idx=int(outcome["final_layer"]),
            messages=[
                {
                    "role": "user",
                    "content": render_user_mr(problem, final_answer["frontier"]),
                },
                {"role": "assistant", "content": target},
            ],
            metadata={
                "productive_layers": int(outcome.get("productive_layers", 0)),
                "minimum_layers": int(outcome.get("minimum_layers", 0)),
                "minimum_layers_waived": bool(outcome.get("minimum_layers_waived")),
                "minimum_waiver_reason": outcome.get("minimum_waiver_reason", ""),
                "normalized_final_score": score,
                "model": _model(termination),
            },
        )


def _length_filter(
    rows: Iterable[dict[str, Any]],
    policy: BuildPolicy,
    stats: BuildStats,
) -> Iterator[dict[str, Any]]:
    if not policy.tokenizer:
        yield from rows
        return
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for tokenizer-aware assembly"
        ) from exc
    kwargs = (
        {"revision": policy.tokenizer_revision} if policy.tokenizer_revision else {}
    )
    tokenizer = AutoTokenizer.from_pretrained(policy.tokenizer, **kwargs)
    for row in rows:
        messages = row["messages"]
        if hasattr(tokenizer, "apply_chat_template"):
            ids = tokenizer.apply_chat_template(messages, tokenize=True)
        else:  # pragma: no cover - legacy tokenizer fallback
            ids = tokenizer("\n".join(x["content"] for x in messages))["input_ids"]
        row["metadata"]["training_tokens"] = len(ids)
        if len(ids) > policy.max_tokens:
            stats.exclusions["too_long"] += 1
            continue
        yield row


def build_dataset(
    run_dirs: Iterable[str | Path],
    output_path: str | Path,
    *,
    policy: BuildPolicy,
) -> tuple[BuildStats, Path]:
    stats = BuildStats()
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    filtered: dict[tuple[str, str], dict[str, Any]] = {}
    active_states: dict[str, dict[str, Any]] = {}
    source_files: list[Path] = []
    run_configs: dict[str, Any] = {}
    phase_fingerprints: dict[str, Any] = {}
    for run_dir in map(Path, run_dirs):
        source_name = str(run_dir.resolve())
        path = run_dir / "trajectories.jsonl"
        source_files.append(path)
        for bundle in _read_jsonl(path):
            outcome = bundle["outcome"]
            key = (
                source_name,
                outcome["problem_id"],
                outcome["trajectory_id"],
                outcome.get("version_id", "main"),
            )
            bundle["_source_run_dir"] = source_name
            latest[key] = bundle
        filtered_path = run_dir / "filtered_problems.jsonl"
        source_files.append(filtered_path)
        for row in _read_jsonl(filtered_path):
            problem = row.get("problem") or {}
            filtered[(source_name, str(problem.get("problem_id", "")))] = row
        state_path = run_dir / "collection_state.json"
        if state_path.exists():
            source_files.append(state_path)
            active_states[source_name] = json.loads(
                state_path.read_text(encoding="utf-8")
            )
        config_path = run_dir / "run_config.json"
        if config_path.exists():
            source_files.append(config_path)
            run_configs[source_name] = json.loads(
                config_path.read_text(encoding="utf-8")
            )
        fingerprints: dict[str, dict[str, list[str]]] = {}
        for records_path in sorted(run_dir.glob("*/records.jsonl")):
            source_files.append(records_path)
            prompt_hashes: set[str] = set()
            route_hashes: set[str] = set()
            config_hashes: set[str] = set()
            for envelope in _read_jsonl(records_path):
                prompt_hashes.add(str(envelope.get("prompt_hash", "")))
                route_hashes.add(str(envelope.get("route_hash", "")))
                config_hashes.add(str(envelope.get("config_hash", "")))
            fingerprints[records_path.parent.name] = {
                "prompt_hashes": sorted(prompt_hashes),
                "route_hashes": sorted(route_hashes),
                "config_hashes": sorted(config_hashes),
            }
        phase_fingerprints[source_name] = fingerprints

    for source_name, state in active_states.items():
        for item in (state.get("problems") or {}).values():
            if not item.get("eligible"):
                stats.exclusions[str(item.get("reason") or "f0_filtered")] += 1
    for (source_name, _problem_id), row in filtered.items():
        if source_name not in active_states:
            stats.exclusions[str(row.get("reason", "f0_filtered"))] += 1

    # Bind every candidate trajectory to the latest explicit collection input
    # and F0 decision.  This prevents append-only output directories from
    # resurrecting trajectories for removed or newly-invalid problems.
    for bundle in latest.values():
        source_name = bundle["_source_run_dir"]
        problem = bundle.get("problem") or {}
        problem_id = str(problem.get("problem_id", ""))
        state = active_states.get(source_name)
        if state is not None:
            reason = active_state_reason(bundle, state)
            if reason:
                bundle["_active_state_reason"] = reason
        elif (source_name, problem_id) in filtered:
            # Legacy/fallback behavior when no collection snapshot exists:
            # prefer false exclusion to training a problem known to have been
            # filtered by F0 in the same output directory.
            bundle["_active_state_reason"] = "f0_filtered_without_state"

    # Apply eligibility before score-based version selection.  A high-scoring
    # incomplete alternative must not mask a valid, terminated version.
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for bundle in latest.values():
        outcome = bundle["outcome"]
        key = (
            bundle["_source_run_dir"],
            outcome["problem_id"],
            outcome["trajectory_id"],
        )
        grouped.setdefault(key, []).append(bundle)
    selected: list[dict[str, Any]] = []
    for candidates in grouped.values():
        eligible = [
            row
            for row in candidates
            if trajectory_exclusion_reason(row, policy) is None
        ]
        if eligible:
            selected.append(
                max(
                    eligible,
                    key=lambda row: (
                        normalized_bundle_score(row)
                        if normalized_bundle_score(row) is not None
                        else -1
                    ),
                )
            )
            continue
        representative = max(
            candidates,
            key=lambda row: (
                normalized_bundle_score(row)
                if normalized_bundle_score(row) is not None
                else -1
            ),
        )
        stats.exclusions[
            trajectory_exclusion_reason(representative, policy) or "excluded"
        ] += 1

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with output.open("w", encoding="utf-8") as handle:
        for bundle in selected:
            stats.included_trajectories += 1
            for row in _length_filter(rows_for_bundle(bundle), policy, stats):
                line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                handle.write(line)
                digest.update(line.encode("utf-8"))
                stats.rows_by_type[row["trace_type"]] += 1
                stats.rows_by_model[row["metadata"].get("model", "unknown")] += 1
                stats.rows_by_source[bundle["_source_run_dir"]] += 1

    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    manifest = {
        "schema_version": 1,
        "sources": [str(path.resolve()) for path in source_files if path.exists()],
        "policy": policy.__dict__,
        "run_configs": run_configs,
        "phase_fingerprints": phase_fingerprints,
        "stats": stats.to_dict(),
        "output": str(output.resolve()),
        "output_sha256": digest.hexdigest(),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return stats, manifest_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-score", type=float, default=0.75)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--allow-uncertain-f0", action="store_true")
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--tokenizer-revision", default="")
    parser.add_argument("--max-tokens", type=int, default=65536)
    args = parser.parse_args(argv)
    stats, manifest = build_dataset(
        args.run_dirs,
        args.output,
        policy=BuildPolicy(
            min_score=args.min_score,
            require_termination=not args.allow_incomplete,
            allow_uncertain_f0=args.allow_uncertain_f0,
            tokenizer=args.tokenizer,
            tokenizer_revision=args.tokenizer_revision,
            max_tokens=args.max_tokens,
        ),
    )
    print(json.dumps({"stats": stats.to_dict(), "manifest": str(manifest)}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
